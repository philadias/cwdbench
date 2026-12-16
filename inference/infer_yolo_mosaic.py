"""Run inference over geospatial imagery. See --help for options."""
from configs import paths
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluation import io as EIO


STEM_RE = re.compile(r"_(?:r(?P<row>\d+)_c(?P<col>\d+))__y(?P<y>\d+)_x(?P<x>\d+)$")
ACC_STEM_RE = re.compile(r"^acc_(?P<flight>\d{6})_(?P<frame>\d{6})_y(?P<y>\d+)_x(?P<x>\d+)$")
ACC_FRAME_RE = re.compile(
    r"^(?P<date>\d{8})-(?P<flight>\d{6})-cam\d+-\d+-(?P<frame>\d{6})-\d+\.(?:jpg|jpeg)$"
)
DEFAULT_TILES = Path(f"{paths.TILES}/A/tiles")
DEFAULT_INDEX = paths.VERIFIED_DATA / "ortho_tiles_4096_labelled/tiles_index.csv"
DEFAULT_WEIGHTS = paths.SEGMENTATION_WEIGHTS / "yolo11n_seg/seed_1/best.pt"
DEFAULT_ACC_FRAME_GEOM = paths.input_path("acc_prep/acc_frame_geom.csv")
ACC_TARGET_GSD = 0.0335
ACC_CX = 2977.28
ACC_CY = 1879.45


def parse_stem(stem):
    match = STEM_RE.search(stem)
    if not match:
        raise ValueError(
            f"Cannot derive mosaic position from tile stem {stem!r}; "
            "expected ..._rNN_cNN__yNNN_xNNN"
        )
    position = {key: int(value) for key, value in match.groupdict().items()}
    position["parent"] = stem.split("__", 1)[0]
    return position


def load_tiles_index(path):
    """Load the tile_orthomosaic.py CSV keyed by parent PNG stem."""
    required = {"tile", "col_off", "row_off", "width", "height", "left", "top", "right", "bottom", "crs"}
    records = {}
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not required.issubset(rows[0]):
        missing = sorted(required - set(rows[0] if rows else ()))
        raise ValueError(f"Invalid tiles index {path}; missing columns: {missing}")
    for row in rows:
        parent = Path(row["tile"]).stem
        if parent in records:
            raise ValueError(f"Duplicate parent tile in index: {parent}")
        records[parent] = {
            "col_off": int(float(row["col_off"])),
            "row_off": int(float(row["row_off"])),
            "width": int(float(row["width"])),
            "height": int(float(row["height"])),
            "left": float(row["left"]),
            "top": float(row["top"]),
            "right": float(row["right"]),
            "bottom": float(row["bottom"]),
            "crs": row["crs"],
        }
    return records


def parse_acc_stem(stem):
    match = ACC_STEM_RE.fullmatch(stem)
    if not match:
        raise ValueError(
            f"Cannot derive ACC position from tile stem {stem!r}; "
            "expected acc_HHMMSS_FFFFFF_yNNN_xNNN"
        )
    return {key: int(value) if key in ("frame", "y", "x") else value
            for key, value in match.groupdict().items()}


def load_acc_frame_geom(path):
    """Load ACC frame center/GSD rows keyed by flight token and frame number."""
    required = {"filename", "lat", "lon", "gsd"}
    records = {}
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not required.issubset(rows[0]):
        missing = sorted(required - set(rows[0] if rows else ()))
        raise ValueError(f"Invalid ACC frame geometry {path}; missing columns: {missing}")
    for row in rows:
        match = ACC_FRAME_RE.match(Path(row["filename"]).name)
        if not match:
            raise ValueError(f"Cannot parse ACC source filename: {row['filename']}")
        key = (match["flight"], match["frame"])
        record = {
            "filename": row["filename"],
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "gsd": float(row["gsd"]),
        }
        if key in records:
            raise ValueError(
                f"ACC frame key {key[0]}_{key[1]} is duplicated; "
                "the current ACC tile names do not retain camera identity"
            )
        records[key] = record
    return records


def make_acc_positions(stems, frame_index):
    """Place raw ACC crops in a local WGS84 approximation at target GSD."""
    parsed = {stem: parse_acc_stem(stem) for stem in stems}
    records = {}
    for stem, tile in parsed.items():
        key = (tile["flight"], f"{tile['frame']:06d}")
        try:
            records[stem] = frame_index[key]
        except KeyError as exc:
            raise KeyError(
                f"ACC frame {key[0]}_{key[1]} from {stem!r} is absent from frame geometry"
            ) from exc
        if not np.isfinite(records[stem]["gsd"]) or records[stem]["gsd"] <= 0:
            raise ValueError(f"ACC frame has invalid GSD: {records[stem]}")

    origin_lat = max(record["lat"] for record in records.values())
    origin_lon = min(record["lon"] for record in records.values())
    latitude_radians = np.deg2rad(origin_lat)
    meters_per_degree_lat = (
        111132.92 - 559.82 * np.cos(2 * latitude_radians)
        + 1.175 * np.cos(4 * latitude_radians)
        - 0.0023 * np.cos(6 * latitude_radians)
    )
    meters_per_degree_lon = (
        111412.84 * np.cos(latitude_radians)
        - 93.5 * np.cos(3 * latitude_radians)
        + 0.118 * np.cos(5 * latitude_radians)
    )
    positions = {}
    for stem, tile in parsed.items():
        record = records[stem]
        scale = record["gsd"] / ACC_TARGET_GSD
        crop_center_x = tile["x"] + 512
        crop_center_y = tile["y"] + 512
        frame_east = (record["lon"] - origin_lon) * meters_per_degree_lon
        frame_south = (origin_lat - record["lat"]) * meters_per_degree_lat
        crop_east = frame_east + (crop_center_x - ACC_CX) * record["gsd"]
        crop_south = frame_south + (crop_center_y - ACC_CY) * record["gsd"]
        pixel_x0 = (crop_east - 512 * record["gsd"]) / ACC_TARGET_GSD
        pixel_y0 = (crop_south - 512 * record["gsd"]) / ACC_TARGET_GSD
        positions[stem] = {
            **tile,
            "parent": f"acc_{tile['flight']}_{tile['frame']:06d}",
            "row": None,
            "col": None,
            "left": origin_lon,
            "top": origin_lat,
            "col_off": 0,
            "row_off": 0,
            "pixel_x0": pixel_x0,
            "pixel_y0": pixel_y0,
            "pixel_x1": pixel_x0 + 1024 * scale,
            "pixel_y1": pixel_y0 + 1024 * scale,
            "pixel_size_x": ACC_TARGET_GSD / meters_per_degree_lon,
            "pixel_size_y": -ACC_TARGET_GSD / meters_per_degree_lat,
            "local_pixel_scale": scale,
            "crop_size": 1024,
            "crs": "EPSG:4326",
            "frame": record["filename"],
            "gsd": record["gsd"],
        }
    return positions


def make_position(stem, index):
    parsed = parse_stem(stem)
    try:
        parent = index[parsed["parent"]]
    except KeyError as exc:
        raise KeyError(
            f"Parent {parsed['parent']!r} from {stem!r} is absent from the tiles index"
        ) from exc
    crop_size = 1024
    if parsed["x"] + crop_size > parent["width"] or parsed["y"] + crop_size > parent["height"]:
        raise ValueError(f"Crop offset lies outside parent bounds: {stem}")
    position = dict(parsed)
    position.update(parent)
    position["pixel_x0"] = parent["col_off"] + parsed["x"]
    position["pixel_y0"] = parent["row_off"] + parsed["y"]
    position["pixel_x1"] = position["pixel_x0"] + crop_size
    position["pixel_y1"] = position["pixel_y0"] + crop_size
    position["pixel_size_x"] = (parent["right"] - parent["left"]) / parent["width"]
    position["pixel_size_y"] = (parent["bottom"] - parent["top"]) / parent["height"]
    return position


def transform_polygon(poly, position, affine=None):
    """Move crop-local polygon points into source map coordinates."""
    out = []
    local_pixel_scale = position.get("local_pixel_scale", 1.0)
    for x, y in np.asarray(poly, dtype=float).reshape(-1, 2):
        gx = position["pixel_x0"] + x * local_pixel_scale
        gy = position["pixel_y0"] + y * local_pixel_scale
        if affine is not None:
            a, b, c, d, e, f = affine
            out.append([float(a * gx + b * gy + c), float(d * gx + e * gy + f)])
            continue
        out.append([
            float(position["left"] + (gx - position["col_off"]) * position["pixel_size_x"]),
            float(position["top"] + (gy - position["row_off"]) * position["pixel_size_y"]),
        ])
    return out


def source_pixel_polygon(poly, position):
    return (
        np.asarray(poly, dtype=float).reshape(-1, 2) * position.get("local_pixel_scale", 1.0)
        + [position["pixel_x0"], position["pixel_y0"]]
    )


def prediction_polygon(instance):
    if instance.get("poly") is not None:
        poly = np.asarray(instance["poly"], dtype=np.float32)
        return poly if len(poly) >= 3 else None
    xywhr = instance.get("xywhr")
    if xywhr is None:
        return None
    cx, cy, width, height, angle = map(float, xywhr)
    return cv2.boxPoints(((cx, cy), (width, height), np.degrees(angle)))


def predict_oriented_rcnn(config, weights, tiles_dir, stems, conf, device):
    """Run mmrotate-0.x Oriented R-CNN and return the shared polygon contract."""
    import mmrotate  # noqa: F401  # register mmrotate-0.x models
    from mmdet.apis import init_detector, inference_detector

    model_device = device if str(device).startswith(("cuda", "cpu")) else f"cuda:{device}"
    model = init_detector(str(config), str(weights), device=model_device)
    out = {}
    for stem in stems:
        result = inference_detector(model, str(tiles_dir / f"{stem}.png"))
        raw = result[0] if isinstance(result, (list, tuple)) else result
        boxes = np.asarray(raw, dtype=np.float64)
        if boxes.size == 0:
            out[stem] = []
            continue
        boxes = boxes.reshape(-1, boxes.shape[-1])
        if boxes.shape[1] < 6:
            raise ValueError(
                f"Unexpected MMRotate result for {stem}: expected [cx,cy,w,h,angle,score], "
                f"got shape {boxes.shape}"
            )
        for box in boxes:
            score = float(box[5])
            if score < conf:
                continue
            out.setdefault(stem, []).append({
                "poly": cv2.boxPoints((
                    (float(box[0]), float(box[1])),
                    (float(box[2]), float(box[3])),
                    float(np.degrees(box[4])),
                )),
                "score": score,
            })
        out.setdefault(stem, [])
    return out


def bbox_iou(poly_a, poly_b):
    """Cheap, conservative duplicate test for predictions in overlapping tiles."""
    a = np.asarray(poly_a, dtype=float)
    b = np.asarray(poly_b, dtype=float)
    ax0, ay0 = a.min(axis=0); ax1, ay1 = a.max(axis=0)
    bx0, by0 = b.min(axis=0); bx1, by1 = b.max(axis=0)
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return inter / (area_a + area_b - inter + 1e-12)


def merge_overlaps(features, threshold):
    if threshold is None or threshold <= 0:
        return features
    kept = []
    for feature in sorted(features, key=lambda item: item["properties"]["score"], reverse=True):
        poly = feature["geometry"]["coordinates"][0]
        if all(bbox_iou(poly, prior["geometry"]["coordinates"][0]) < threshold for prior in kept):
            kept.append(feature)
    return kept


def feature_collection(features, metadata, crs=None):
    collection = {
        "type": "FeatureCollection",
        "name": metadata["name"],
        "features": features,
        "metadata": metadata,
    }
    if crs:
        collection["crs"] = {"type": "name", "properties": {"name": crs}}
    return collection


def make_feature(poly, instance, stem, position, affine):
    coords = transform_polygon(poly, position, affine)
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [coords]},
        "properties": {
            "tile": stem,
            "score": float(instance["score"]),
            "row": position.get("row"),
            "col": position.get("col"),
            "tile_x": position["x"],
            "tile_y": position["y"],
            "frame": position.get("frame"),
            "gsd": position.get("gsd"),
            "source": "mask_polygon" if instance.get("mask") is not None else "obb",
        },
    }


def make_coverage_feature(stem, position, affine):
    """Return the geospatial footprint of one crop processed by the model."""
    crop_size = position.get("crop_size", 1024)
    pixel_box = np.array([
        [0, 0], [crop_size, 0], [crop_size, crop_size], [0, crop_size]
    ], dtype=float)
    coords = transform_polygon(pixel_box, position, affine)
    coords.append(coords[0])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [coords]},
        "properties": {
            "tile": stem,
            "parent": position["parent"],
            "row": position.get("row"),
            "col": position.get("col"),
            "tile_x": position["x"],
            "tile_y": position["y"],
            "pixel_x0": position["pixel_x0"],
            "pixel_y0": position["pixel_y0"],
            "pixel_x1": position["pixel_x1"],
            "pixel_y1": position["pixel_y1"],
            "processed": True,
        },
    }


def build_mosaic(tiles_dir, stems, predictions, positions, scale, output_path, conf):
    """Blend crop PNGs in source-pixel coordinates, avoiding overwrite seams."""
    min_x = min(position["pixel_x0"] for position in positions.values())
    min_y = min(position["pixel_y0"] for position in positions.values())
    max_x = max(position["pixel_x1"] for position in positions.values())
    max_y = max(position["pixel_y1"] for position in positions.values())
    width = max(1, int(np.ceil((max_x - min_x) * scale)))
    height = max(1, int(np.ceil((max_y - min_y) * scale)))
    pixel_sum = np.zeros((height, width, 3), dtype=np.float32)
    pixel_count = np.zeros((height, width, 1), dtype=np.float32)

    for stem in stems:
        position = positions[stem]
        image = cv2.imread(str(tiles_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
        image_scale = scale * position.get("local_pixel_scale", 1.0)
        if image_scale != 1.0:
            interpolation = cv2.INTER_AREA if image_scale < 1 else cv2.INTER_CUBIC
            image = cv2.resize(image, None, fx=image_scale, fy=image_scale, interpolation=interpolation)
        x0 = int(round((position["pixel_x0"] - min_x) * scale))
        y0 = int(round((position["pixel_y0"] - min_y) * scale))
        y1, x1 = min(y0 + image.shape[0], height), min(x0 + image.shape[1], width)
        if x0 >= width or y0 >= height or x1 <= 0 or y1 <= 0:
            continue
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        patch = image[sy0:sy0 + y1 - dy0, sx0:sx0 + x1 - dx0].astype(np.float32)
        pixel_sum[dy0:y1, dx0:x1] += patch
        pixel_count[dy0:y1, dx0:x1] += 1

    mosaic = np.divide(pixel_sum, np.maximum(pixel_count, 1), dtype=np.float32).astype(np.uint8)

    for stem, instances in predictions.items():
        position = positions[stem]
        for instance in instances:
            poly = prediction_polygon(instance)
            if poly is None:
                continue
            global_poly = (source_pixel_polygon(poly, position) - [min_x, min_y]) * scale
            color = (40, 220, 40) if float(instance["score"]) >= conf else (40, 80, 230)
            cv2.polylines(mosaic, [np.round(global_poly).astype(np.int32)], True, color, max(1, int(round(2 * scale))))
    if not cv2.imwrite(str(output_path), mosaic):
        raise OSError(f"Could not write {output_path}")
    return width, height, int(np.count_nonzero(pixel_count))


def transform_features_to_wgs84(features, source_crs):
    try:
        from pyproj import Transformer
    except ImportError:
        return None
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    converted = []
    for feature in features:
        coords = feature["geometry"]["coordinates"][0]
        wgs = [[float(lon), float(lat)] for lon, lat in (transformer.transform(x, y) for x, y in coords)]
        converted.append({**feature, "geometry": {"type": "Polygon", "coordinates": [wgs]}})
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("woodfin", "acc"), default="woodfin",
                        help="Positioning scheme; ACC uses approximate frame-centered WGS84 coordinates")
    parser.add_argument("--engine", choices=("yolo", "oriented_rcnn"), default="yolo",
                        help="Inference backend; oriented_rcnn uses the mmrotate-0.x environment")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--config", type=Path,
                        help="MMRotate config; required when --engine oriented_rcnn")
    parser.add_argument("--tiles-dir", type=Path, default=DEFAULT_TILES)
    parser.add_argument("--task", choices=("seg", "obb"), default="seg")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--tiles-index", type=Path, default=DEFAULT_INDEX,
                        help="tiles_index.csv from the matching 4096-parent tiling")
    parser.add_argument("--acc-frame-geom", type=Path, default=DEFAULT_ACC_FRAME_GEOM,
                        help="ACC frame geometry CSV used with --dataset acc")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--mosaic-scale", type=float, default=0.25,
                        help="Downsampling for the PNG mosaic; use 1 for full resolution")
    parser.add_argument("--dedup-iou", type=float, default=0.5,
                        help="Global bbox-IoU threshold for overlap deduplication; 0 disables it")
    parser.add_argument("--affine", type=float, nargs=6, metavar=("A", "B", "C", "D", "E", "F"),
                        help="Optional advanced override: x'=A*x+B*y+C, y'=D*x+E*y+F")
    args = parser.parse_args()
    if not 0 < args.mosaic_scale <= 1:
        parser.error("--mosaic-scale must be > 0 and <= 1")

    stems = sorted(p.stem for p in args.tiles_dir.glob("*.png") if (args.tiles_dir / f"{p.stem}.json").exists())
    if not stems:
        parser.error(f"No paired PNG/JSON tiles found in {args.tiles_dir}")
    if args.dataset == "acc":
        frame_index = load_acc_frame_geom(args.acc_frame_geom)
        positions = make_acc_positions(stems, frame_index)
    else:
        index = load_tiles_index(args.tiles_index)
        positions = {stem: make_position(stem, index) for stem in stems}
    source_crs = sorted({position["crs"] for position in positions.values()})
    if len(source_crs) != 1:
        parser.error(f"Tiles index has multiple CRSs for these tiles: {source_crs}")
    source_crs = source_crs[0]
    coverage = [make_coverage_feature(stem, positions[stem], args.affine) for stem in stems]

    if args.engine == "oriented_rcnn":
        if args.config is None:
            parser.error("--config is required with --engine oriented_rcnn")
        if args.task != "obb":
            parser.error("--task obb is required with --engine oriented_rcnn")
        print(f"Predicting {len(stems)} tiles with {args.weights} ({args.engine}, conf>={args.conf})", flush=True)
        predictions = predict_oriented_rcnn(
            args.config, args.weights, args.tiles_dir, stems, args.conf, args.device,
        )
    else:
        print(f"Predicting {len(stems)} tiles with {args.weights} ({args.task}, conf>={args.conf})", flush=True)
        predictions = EIO.yolo_predict(
            str(args.weights), str(args.tiles_dir), stems, imgsz=args.imgsz,
            conf=args.conf, task=args.task, device=args.device,
        )
    features = []
    for stem in stems:
        for instance in predictions.get(stem, []):
            poly = prediction_polygon(instance)
            if poly is not None and len(poly) >= 3:
                features.append(make_feature(poly, instance, stem, positions[stem], args.affine))
    merged = merge_overlaps(features, args.dedup_iou)

    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "name": f"{args.task}_predictions",
        "dataset": args.dataset,
        "tiles_dir": str(args.tiles_dir),
        "tiles_index": str(args.tiles_index) if args.dataset == "woodfin" else None,
        "acc_frame_geom": str(args.acc_frame_geom) if args.dataset == "acc" else None,
        "weights": str(args.weights),
        "config": str(args.config) if args.config else None,
        "engine": args.engine,
        "task": args.task,
        "confidence": args.conf,
        "tile_count": len(stems),
        "raw_prediction_count": len(features),
        "merged_prediction_count": len(merged),
        "coordinate_system": "source_map_crs",
        "source_crs": source_crs,
        "georeferencing": "approximate_frame_centered" if args.dataset == "acc" else "orthomosaic_index",
        "affine_override": args.affine,
        "dedup_bbox_iou": args.dedup_iou,
    }
    (args.out / "predictions_raw.geojson").write_text(
        json.dumps(feature_collection(features, metadata, source_crs))
    )
    (args.out / "predictions_merged.geojson").write_text(
        json.dumps(feature_collection(merged, metadata, source_crs))
    )
    coverage_metadata = {
        "name": "processed_tile_coverage",
        "dataset": args.dataset,
        "tiles_dir": str(args.tiles_dir),
        "tiles_index": str(args.tiles_index) if args.dataset == "woodfin" else None,
        "acc_frame_geom": str(args.acc_frame_geom) if args.dataset == "acc" else None,
        "tile_count": len(stems),
        "coordinate_system": "source_map_crs",
        "source_crs": source_crs,
        "georeferencing": "approximate_frame_centered" if args.dataset == "acc" else "orthomosaic_index",
        "affine_override": args.affine,
        "definition": "union of crop footprints whose PNG/JSON pairs were sent to the model",
    }
    (args.out / "processed_coverage.geojson").write_text(
        json.dumps(feature_collection(coverage, coverage_metadata, source_crs))
    )
    wgs84 = transform_features_to_wgs84(merged, source_crs)
    if wgs84 is not None:
        (args.out / "predictions_merged_wgs84.geojson").write_text(
            json.dumps(feature_collection(wgs84, {**metadata, "coordinate_system": "EPSG:4326"}, "EPSG:4326"))
        )
        coverage_wgs84 = transform_features_to_wgs84(coverage, source_crs)
        (args.out / "processed_coverage_wgs84.geojson").write_text(
            json.dumps(feature_collection(
                coverage_wgs84,
                {**coverage_metadata, "coordinate_system": "EPSG:4326", "source_crs": "EPSG:4326"},
                "EPSG:4326",
            ))
        )
    mosaic_size = build_mosaic(
        args.tiles_dir, stems, predictions, positions, args.mosaic_scale,
        args.out / "mosaic_predictions.png", args.conf,
    )
    metadata["mosaic_size_px"] = mosaic_size[:2]
    metadata["mosaic_covered_pixels"] = mosaic_size[2]
    metadata["mosaic_scale"] = args.mosaic_scale
    (args.out / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Tiles: {len(stems)} | predictions: {len(features)} raw, {len(merged)} merged", flush=True)
    print(f"Mosaic: {args.out / 'mosaic_predictions.png'} ({mosaic_size[0]}x{mosaic_size[1]})", flush=True)
    print(f"GeoJSON: {args.out / 'predictions_merged.geojson'} ({source_crs})", flush=True)
    if wgs84 is not None:
        print(f"WGS84 GeoJSON: {args.out / 'predictions_merged_wgs84.geojson'}", flush=True)


if __name__ == "__main__":
    main()
