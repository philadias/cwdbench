"""Score per-tile JSON instance masks with the Table 3 protocol."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from configs import paths
from data_preparation.dataset import read_public_index
from evaluation.io import iter_gt, unique_keys
from models.segmentation import seg_protocol


def read_predictions(file):
    with file.open(encoding="utf-8") as stream:
        raw = json.load(stream, object_pairs_hook=unique_keys)
    if not isinstance(raw, dict):
        raise ValueError(f"{file.name} must map tile names to lists of instances")
    preds = {}
    for key, instances in raw.items():
        stem = key.removesuffix(".png")
        if stem in preds or not stem or not isinstance(instances, list):
            raise ValueError(f"Expected a single list for tile {key!r} in {file.name}")
        preds[stem] = instances
    return preds


def decode_instance(instance, shape):
    """Decode one scored instance, preserving separate fragments of the same log."""
    if not isinstance(instance, dict):
        raise ValueError("Each instance needs a score and segmentation")
    score = instance.get("score")
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("Expected a confidence score between 0 and 1")
    seg = instance.get("segmentation")
    height, width = shape
    if isinstance(seg, dict):
        counts = seg.get("counts")
        if seg.get("size") != [height, width]:
            raise ValueError(f"Expected mask size [{height}, {width}]")
        if (not isinstance(counts, list) or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) != height * width):
            raise ValueError("Use uncompressed mask counts that cover the entire tile")
        mask = np.repeat(np.arange(len(counts)) % 2 == 1, counts).reshape(shape, order="F")
    elif isinstance(seg, list) and seg:
        mask = np.zeros(shape, np.uint8)
        for coords in seg:
            if (not isinstance(coords, list) or len(coords) < 6 or len(coords) % 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in coords)):
                raise ValueError("Each polygon needs at least three finite x, y pairs in a flat list")
            points = np.asarray(coords, dtype=float).reshape(-1, 2)
            if (points < 0).any() or (points > [width, height]).any():
                raise ValueError("Polygon falls outside this tile. Use original pixel coordinates.")
            cv2.fillPoly(mask, [points.round().astype(np.int32)], 1)
        mask = mask.astype(bool)
    else:
        raise ValueError("Expected segmentation polygons or uncompressed run lengths")
    if not mask.any():
        raise ValueError("Empty instance mask. Use [] for a tile with no predictions.")
    return mask, float(score)


def tiles(file, site, folder=None):
    predictions = read_predictions(file)
    label = str(folder) if folder else site
    if folder is None:
        rows = [row for row in read_public_index().values() if row["internal_folder"] == site]
        allowed = {Path(row["image"]).stem for row in rows}
        expected = {Path(row["image"]).stem for row in rows if row["split"] != "train"}
        missing = expected - predictions.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} predictions for {site}, including {min(missing)}. "
                             "Include [] for empty tiles.")
        extra = predictions.keys() - allowed
        if extra:
            raise ValueError(f"Unexpected tile for {site}: {min(extra)}")
    else:
        expected = set(predictions)
    remaining = expected.copy()
    for stem, labels, shape in iter_gt(site, folder, want_cwd=True, stems=expected if not folder else None):
        if stem not in remaining:
            raise ValueError(f"Missing predictions for {stem}. Include [] for empty tiles.")
        remaining.remove(stem)
        try:
            instances = [decode_instance(item, shape) for item in predictions[stem]]
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{file.name}, tile {stem}: {exc}") from exc
        yield stem, labels, instances
    if remaining:
        raise ValueError(f"Missing usable labels in {label} for {len(remaining)} tiles, including {min(remaining)}")


def main():
    parser = argparse.ArgumentParser(prog='bench.py evaluate-masks', description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="JSON predictions for the evaluation site")
    parser.add_argument("--gt-flight", choices=("B", "ACC", "deadtree_all"), default="B",
                        help="test site (default Woodfin B)")
    parser.add_argument("--tiles-dir", type=Path, help="use your own folder of LabelMe JSON labels")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--validation", type=Path, help="JSON predictions for Woodfin A validation")
    group.add_argument("--conf", type=float, help="fixed confidence for mask recovery")
    parser.add_argument("--save", help="JSON filename under work/metrics")
    args = parser.parse_args()
    if args.conf is not None and not 0 <= args.conf <= 1:
        parser.error("Confidence must be between 0 and 1")
    if args.save and (Path(args.save).name != args.save or not args.save.endswith(".json")):
        parser.error("Use a filename such as results.json for --save")
    try:
        threshold = args.conf
        if args.validation:
            threshold = seg_protocol.validation_threshold(tiles(args.validation, "A"))
        result = seg_protocol.score_tiles(tiles(args.pred, args.gt_flight, args.tiles_dir), threshold)
        result.update(site="custom" if args.tiles_dir else args.gt_flight,
                      threshold_source="Woodfin A validation" if args.validation else "fixed")
        report = json.dumps(result, allow_nan=False, indent=2)
        print(report)
        if args.save:
            out = paths.WORK / "metrics" / args.save
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report + "\n")
            print(f"Saved {out}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
