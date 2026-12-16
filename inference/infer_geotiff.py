"""Run inference over geospatial imagery. See --help for options."""
from configs import paths

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


DEFAULT_TILE_SIZE = 1024
DEFAULT_OVERLAP = 96


def starts_for_dimension(dimension, tile_size, overlap):
    """Return edge-snapped window starts for one raster dimension."""
    if dimension <= tile_size:
        return [0]
    step = tile_size - overlap
    starts = list(range(0, dimension - tile_size + 1, step))
    last = dimension - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def iter_windows(width, height, tile_size, overlap):
    """Yield ``(row_off, col_off)`` windows covering the raster extent."""
    rows = starts_for_dimension(height, tile_size, overlap)
    cols = starts_for_dimension(width, tile_size, overlap)
    for row_off in rows:
        for col_off in cols:
            yield row_off, col_off


def as_uint8(image):
    """Convert a Rasterio band-first array to a 3-channel uint8 HWC image."""
    if image.ndim != 3 or image.shape[0] == 0:
        raise ValueError(f"Expected band-first raster data, got shape {image.shape}")
    bands = image[:3]
    if bands.shape[0] == 1:
        bands = np.repeat(bands, 3, axis=0)
    elif bands.shape[0] == 2:
        bands = np.concatenate([bands, bands[1:2]], axis=0)

    if bands.dtype == np.uint8:
        converted = bands
    elif np.issubdtype(bands.dtype, np.integer):
        info = np.iinfo(bands.dtype)
        converted = np.clip(bands.astype(np.float32) * 255.0 / info.max, 0, 255).astype(np.uint8)
    else:
        finite = np.isfinite(bands)
        if not finite.any():
            converted = np.zeros(bands.shape, dtype=np.uint8)
        else:
            values = bands.astype(np.float32)
            low = np.nanpercentile(values[finite], 2)
            high = np.nanpercentile(values[finite], 98)
            if high <= low:
                high = low + 1.0
            converted = np.clip((values - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)

    return np.moveaxis(converted, 0, 2)[:, :, ::-1].copy()


def prediction_polygon(instance):
    """Convert one model instance to a tile-local polygon."""
    if instance.get("poly") is not None:
        polygon = np.asarray(instance["poly"], dtype=np.float64).reshape(-1, 2)
        return polygon if len(polygon) >= 3 else None
    xywhr = instance.get("xywhr")
    if xywhr is None:
        return None
    cx, cy, width, height, angle = map(float, xywhr)
    return cv2.boxPoints(((cx, cy), (width, height), np.degrees(angle))).astype(np.float64)


def predict_yolo(model, image, task, imgsz, conf, device):
    result = model.predict(
        image, imgsz=imgsz, conf=conf, task=task, verbose=False, device=device,
    )[0]
    instances = []
    if task == "obb":
        obb = getattr(result, "obb", None)
        if obb is not None and len(obb):
            xywhr = obb.xywhr.cpu().numpy()
            scores = obb.conf.cpu().numpy()
            for box, score in zip(xywhr, scores):
                instances.append({"xywhr": box.astype(np.float64), "score": float(score)})
    else:
        masks = getattr(result, "masks", None)
        if masks is not None:
            scores = result.boxes.conf.cpu().numpy()
            for polygon, score in zip(masks.xy, scores):
                polygon = np.asarray(polygon, dtype=np.float32)
                if len(polygon) < 3:
                    continue
                box = cv2.boxPoints(cv2.minAreaRect(polygon)).astype(np.float64)
                instances.append({"poly": box, "score": float(score)})
    return instances


def predict_oriented_rcnn(model, image, stem, conf):
    """Run the existing mmrotate-0.x single-class result contract."""
    from mmdet.apis import inference_detector

    result = inference_detector(model, image)
    raw = result[0] if isinstance(result, (list, tuple)) else result
    boxes = np.asarray(raw, dtype=np.float64)
    if boxes.size == 0:
        return []
    boxes = boxes.reshape(-1, boxes.shape[-1])
    if boxes.shape[1] < 6:
        raise ValueError(
            f"Unexpected MMRotate result for {stem}: expected [cx,cy,w,h,angle,score], "
            f"got shape {boxes.shape}"
        )
    instances = []
    for box in boxes:
        score = float(box[5])
        if score < conf:
            continue
        instances.append({
            "poly": cv2.boxPoints((
                (float(box[0]), float(box[1])),
                (float(box[2]), float(box[3])),
                float(np.degrees(box[4])),
            )).astype(np.float64),
            "score": score,
        })
    return instances


def pixel_polygon(polygon, row_off, col_off):
    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2).copy()
    polygon[:, 0] += col_off
    polygon[:, 1] += row_off
    return polygon


def map_polygon(polygon, transform):
    return [[float(x), float(y)] for x, y in (transform * (px, py) for px, py in polygon)]


def clip_polygon_to_extent(polygon, width, height):
    """Clip a convex prediction to the real raster extent."""
    polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if (
        polygon[:, 0].max() <= 0
        or polygon[:, 1].max() <= 0
        or polygon[:, 0].min() >= width
        or polygon[:, 1].min() >= height
    ):
        return None
    if (
        polygon[:, 0].min() >= 0
        and polygon[:, 1].min() >= 0
        and polygon[:, 0].max() <= width
        and polygon[:, 1].max() <= height
    ):
        return polygon.astype(np.float64)
    extent = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    try:
        area, clipped = cv2.intersectConvexConvex(polygon, extent)
    except cv2.error:
        return None
    if area <= 0 or clipped is None or len(clipped) < 3:
        return None
    return clipped.reshape(-1, 2).astype(np.float64)


def bbox_iou(poly_a, poly_b):
    """Cheap rejection test before exact polygon intersection."""
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    ax0, ay0 = a.min(axis=0)
    ax1, ay1 = a.max(axis=0)
    bx0, by0 = b.min(axis=0)
    bx1, by1 = b.max(axis=0)
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return inter / (area_a + area_b - inter + 1e-12)


def polygon_iou(poly_a, poly_b):
    """Calculate true IoU for two convex detection polygons."""
    a = np.asarray(poly_a, dtype=np.float32).reshape(-1, 2)
    b = np.asarray(poly_b, dtype=np.float32).reshape(-1, 2)
    if bbox_iou(a, b) == 0:
        return 0.0
    try:
        intersection, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error:
        return 0.0
    if intersection <= 0:
        return 0.0
    area_a = abs(cv2.contourArea(a))
    area_b = abs(cv2.contourArea(b))
    return float(intersection / (area_a + area_b - intersection + 1e-12))


def merge_overlaps(predictions, threshold):
    """Apply score-ordered polygon NMS in full-raster pixel coordinates."""
    if threshold <= 0:
        return predictions
    kept = []
    for prediction in sorted(predictions, key=lambda item: item["score"], reverse=True):
        if all(
            polygon_iou(prediction["pixel_polygon"], prior["pixel_polygon"]) < threshold
            for prior in kept
        ):
            kept.append(prediction)
    return kept


def feature_from_prediction(prediction, transform):
    coordinates = map_polygon(prediction["pixel_polygon"], transform)
    if coordinates[0] != coordinates[-1]:
        coordinates.append(coordinates[0])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [coordinates]},
        "properties": {
            "tile": prediction["tile"],
            "score": prediction["score"],
            "row_off": prediction["row_off"],
            "col_off": prediction["col_off"],
            "source": prediction["source"],
        },
    }


def coverage_feature(row_off, col_off, tile_size, width, height, transform):
    polygon = np.array([
        [col_off, row_off],
        [min(col_off + tile_size, width), row_off],
        [min(col_off + tile_size, width), min(row_off + tile_size, height)],
        [col_off, min(row_off + tile_size, height)],
    ], dtype=np.float64)
    coordinates = map_polygon(polygon, transform)
    coordinates.append(coordinates[0])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [coordinates]},
        "properties": {"row_off": row_off, "col_off": col_off, "processed": True},
    }


def collection(features, name, metadata, crs):
    return {
        "type": "FeatureCollection",
        "name": name,
        "features": features,
        "metadata": metadata,
        "crs": {"type": "name", "properties": {"name": crs}},
    }


def to_wgs84(features, source_crs):
    try:
        from pyproj import Transformer
    except ImportError:
        return None
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    converted = []
    for feature in features:
        coords = feature["geometry"]["coordinates"][0]
        wgs_coords = [list(transformer.transform(x, y)) for x, y in coords]
        converted.append({
            **feature,
            "geometry": {"type": "Polygon", "coordinates": [wgs_coords]},
        })
    return converted


def load_model(args):
    if args.engine == "yolo":
        from ultralytics import YOLO
        return YOLO(str(args.weights))
    if args.config is None:
        raise ValueError("--config is required with --engine oriented_rcnn")
    import mmrotate
    from mmdet.apis import init_detector
    device = args.device if str(args.device).startswith(("cuda", "cpu")) else f"cuda:{args.device}"
    return init_detector(str(args.config), str(args.weights), device=device)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True, help="Input georeferenced GeoTIFF")
    parser.add_argument("--weights", type=Path, required=True, help="Model checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--engine", choices=("yolo", "oriented_rcnn"), default="yolo")
    parser.add_argument("--task", choices=("obb", "seg"), default="obb")
    parser.add_argument("--config", type=Path, help="MMRotate config for oriented_rcnn")
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--dedup-iou", type=float, default=0.3,
                        help="Rotated polygon IoU threshold; <=0 disables merging")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_TILE_SIZE,
                        help="YOLO inference image size")
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.tile_size <= 0:
        raise ValueError("--tile-size must be positive")
    if args.overlap < 0 or args.overlap >= args.tile_size:
        raise ValueError("--overlap must be >= 0 and smaller than --tile-size")
    if args.task != "obb" and args.engine == "oriented_rcnn":
        raise ValueError("oriented_rcnn supports --task obb only")

    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError as exc:
        raise RuntimeError("Rasterio is required to read the input GeoTIFF") from exc

    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args)
    predictions = []
    coverage = []

    with rasterio.open(args.image) as source:
        if source.crs is None:
            raise ValueError(f"Input GeoTIFF has no CRS: {args.image}")
        width, height = source.width, source.height
        windows = list(iter_windows(width, height, args.tile_size, args.overlap))
        print(f"Input: {args.image} ({width}x{height}, {source.count} bands, {source.crs})", flush=True)
        print(f"Windows: {len(windows)} of {args.tile_size}px with {args.overlap}px overlap", flush=True)

        for index, (row_off, col_off) in enumerate(windows, start=1):
            window = Window(col_off, row_off, args.tile_size, args.tile_size)
            patch = as_uint8(source.read(window=window, boundless=True, fill_value=0))
            stem = f"r{row_off:06d}_c{col_off:06d}"
            if args.engine == "yolo":
                instances = predict_yolo(model, patch, args.task, args.imgsz, args.conf, args.device)
            else:
                instances = predict_oriented_rcnn(model, patch, stem, args.conf)

            coverage.append(coverage_feature(
                row_off, col_off, args.tile_size, width, height, source.transform,
            ))
            for instance in instances:
                polygon = prediction_polygon(instance)
                if polygon is None:
                    continue
                polygon = clip_polygon_to_extent(polygon, width, height)
                if polygon is None:
                    continue
                predictions.append({
                    "pixel_polygon": pixel_polygon(polygon, row_off, col_off),
                    "score": float(instance["score"]),
                    "tile": stem,
                    "row_off": row_off,
                    "col_off": col_off,
                    "source": "obb" if args.task == "obb" else "seg_min_area_box",
                })
            print(f"[{index}/{len(windows)}] {stem}: {len(instances)} predictions", flush=True)

        source_crs = source.crs.to_string()
        transform = source.transform

    merged = merge_overlaps(predictions, args.dedup_iou)
    metadata = {
        "name": "geotiff_predictions",
        "image": str(args.image),
        "weights": str(args.weights),
        "config": str(args.config) if args.config else None,
        "engine": args.engine,
        "task": args.task,
        "confidence": args.conf,
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "window_count": len(coverage),
        "raw_prediction_count": len(predictions),
        "merged_prediction_count": len(merged),
        "dedup_polygon_iou": args.dedup_iou,
        "coordinate_system": source_crs,
        "georeferencing": "input_geotiff_affine_transform",
    }
    raw_features = [feature_from_prediction(item, transform) for item in predictions]
    merged_features = [feature_from_prediction(item, transform) for item in merged]
    (args.out / "predictions_raw.geojson").write_text(
        json.dumps(collection(raw_features, "predictions_raw", metadata, source_crs))
    )
    (args.out / "predictions_merged.geojson").write_text(
        json.dumps(collection(merged_features, "predictions_merged", metadata, source_crs))
    )
    coverage_metadata = {**metadata, "name": "processed_tile_coverage"}
    (args.out / "processed_coverage.geojson").write_text(
        json.dumps(collection(coverage, "processed_tile_coverage", coverage_metadata, source_crs))
    )

    wgs84 = to_wgs84(merged_features, source_crs)
    if wgs84 is not None:
        wgs_metadata = {**metadata, "coordinate_system": "EPSG:4326"}
        (args.out / "predictions_merged_wgs84.geojson").write_text(
            json.dumps(collection(wgs84, "predictions_merged_wgs84", wgs_metadata, "EPSG:4326"))
        )

    (args.out / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(
        f"Predictions: {len(predictions)} raw, {len(merged)} merged\n"
        f"GeoJSON: {args.out / 'predictions_merged.geojson'} ({source_crs})",
        flush=True,
    )


if __name__ == "__main__":
    main()
