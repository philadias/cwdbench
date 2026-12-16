"""Generate editable LabelMe box proposals directly from unlabeled RGB tiles."""
import argparse
import json
import math
import os
from pathlib import Path

from configs import paths
from configs.models import DETECTORS


def checkpoint_for(model, seed):
    name = "best.pt" if model == "yolo11n" else "epoch_72.pth"
    return paths.DETECTION_WEIGHTS / model / f"seed_{seed}" / name


def fresh_output(folder):
    folder = Path(folder).resolve()
    if folder.is_relative_to(paths.ASSETS.resolve()):
        raise ValueError("Keep annotation outputs outside assets/. Use a new folder in work/.")
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError(f"Use a new or empty output directory to preserve existing labels: {folder}")
    return folder


def box_document(filename, size, predictions, conf, source):
    width, height = size
    shapes = []
    for points, score in predictions:
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid detection score for {filename}")
        if score < conf:
            continue
        if len(points) != 4 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in points):
            raise ValueError(f"Expected four finite corners for {filename}")
        shapes.append(dict(label="obb_ref", shape_type="oriented_rectangle",
                           points=points, group_id=len(shapes), flags={},
                           description=f"{source} confidence={score:.6f}"))
    return dict(version="6.3.1", flags={}, shapes=shapes, imagePath=filename,
                imageWidth=width, imageHeight=height, imageData=None)


def prompt_boxes(document):
    """Use reviewed oriented boxes only. A four-vertex mask is not a prompt."""
    shapes = document["shapes"]
    if document.get("flags", {}).get("bad_image") or any(s["label"] == "bad_image" for s in shapes):
        return []
    boxes = [s for s in shapes if s.get("shape_type") == "oriented_rectangle"
             and s.get("label") in ("obb_ref", "cwd")]
    for shape in boxes:
        if len(shape.get("points", [])) != 4 or any(
                len(p) != 2 or not all(map(math.isfinite, p)) for p in shape["points"]):
            raise ValueError(f"Invalid oriented box in {document.get('imagePath')}")
    return boxes


def prepare_prompts(document):
    """Give each retained box and its future mask fragments one shared ID."""
    boxes = prompt_boxes(document)
    if any(s.get("shape_type") == "polygon" and s.get("label") == "cwd"
           for s in document["shapes"]):
        raise ValueError("This input already contains masks. Use the reviewed boxes folder.")
    for index, shape in enumerate(boxes):
        shape.update(label="obb_ref", group_id=index)
        shape.setdefault("flags", {}).pop("no_mask", None)
    return boxes


def mask_shapes(polygons, group, score, logness, low_quality):
    """All disconnected components of a prompt share its LabelMe instance ID."""
    return [dict(label="cwd", shape_type="polygon", points=points, group_id=group,
                 description=f"sam2 s={score:.2f} L={logness:.3f}",
                 flags={"low_quality": bool(low_quality)}) for points in polygons]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiles-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model", choices=DETECTORS, required=True)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--conf", type=float, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()
    folder = fresh_output(args.out)
    tiles = sorted(p.stem for p in args.tiles_dir.glob("*.png") if p.is_file())
    if args.limit:
        tiles = tiles[:args.limit]
    if not tiles:
        ap.error(f"No PNG tiles found under {args.tiles_dir}")

    import torch
    from PIL import Image
    from models.detection.predict import predict_tiles

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable. Use --device cpu with YOLO11n.")
    if device == "cpu" and args.model != "yolo11n":
        ap.error("Use CUDA for rotated detector operators or choose --model yolo11n for CPU.")
    folder.mkdir(parents=True, exist_ok=True)
    source = f"{args.model} {args.checkpoint.parent.name}/{args.checkpoint.name}"
    outputs = predict_tiles(args.model, args.checkpoint, args.tiles_dir, tiles, args.config,
                            "cuda:0" if device == "cuda" else "cpu", args.conf)
    count = 0
    for expected, (stem, predictions) in zip(tiles, outputs, strict=True):
        if expected != stem:
            raise ValueError(f"Detector returned {stem} instead of {expected}")
        image = args.tiles_dir / (stem + ".png")
        with Image.open(image) as rgb:
            doc = box_document(image.name, rgb.size, predictions, args.conf, source)
        # Keep the prompt stage lightweight. The final review folder has real RGB copies.
        (folder / image.name).symlink_to(os.path.relpath(image, folder))
        with (folder / (stem + ".json")).open("x") as stream:
            json.dump(doc, stream, allow_nan=False)
        count += len(doc["shapes"])
    print(f"{count} box proposals for {len(tiles)} tiles -> {folder}", flush=True)


if __name__ == "__main__":
    main()
