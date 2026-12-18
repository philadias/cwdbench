"""Score one segmentation checkpoint, with mask recovery tuned on the held-out row."""
import json
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from configs import paths
from data_preparation.dataset import split
from evaluation import io
from models.segmentation import seg_protocol as protocol


def predict(model, tiles, stems, variant):
    result = {}
    for stem in stems:
        item = model.predict(str(tiles / (stem + ".png")), imgsz=1024, conf=0.001,
                             task="segment", verbose=False, device="0")[0]
        rows = []
        if item.masks is not None:
            # The archived v11 adapter rasterizes polygon outlines. v8 uses the dense mask.
            masks = item.masks.xy if variant == "yolo" else item.masks.data.cpu().numpy()
            for poly, score, cls in zip(masks, item.boxes.conf.tolist(), item.boxes.cls.tolist()):
                if variant == "yolov8_deadwood_zero" and cls != 0:
                    continue
                if variant == "yolo":
                    mask = np.zeros(item.orig_shape, np.uint8)
                    if len(poly) >= 3:
                        cv2.fillPoly(mask, [poly.round().astype(np.int32)], 1)
                else:
                    mask = cv2.resize(poly.astype(np.uint8), item.orig_shape[::-1], interpolation=cv2.INTER_NEAREST)
                rows.append((mask.astype(bool), float(score)))
        result[stem] = rows
    return result


def main(variant, checkpoint, seed):
    model = YOLO(checkpoint)
    directory = paths.WORK / "metrics"
    directory.mkdir(exist_ok=True)
    val = {f.stem for f, _, _ in split()["val"]}
    for site in ("A", "B", "ACC", "deadtree_all"):
        gt = io.load_gt(site, want_cwd=True, stems=val if site == "A" else None)
        pred = predict(model, paths.site_dir(site) / "tiles", sorted(gt), variant)
        if site == "A":
            threshold, _ = protocol.pick_cstar(gt, pred, protocol.obbs_of(gt))
        else:
            result = protocol.six_metrics(gt, pred, threshold)
            out = directory / f"proto_{variant}_{site}_s{seed}.json"
            out.write_text(json.dumps(result, indent=2))
            print(out, result)
        del gt, pred


if __name__ == "__main__":
    main(*sys.argv[1:])
