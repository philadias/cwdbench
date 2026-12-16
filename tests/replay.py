"""Compare seed-0 Site B YOLO11n metrics against the archived DOTA export and current tiles."""
import json
import numpy as np
from configs import paths
from evaluation import io, metrics
from evaluation.run_eval import build_images

run = paths.RUNS / "yolo11n_cA_s0"
expected = json.loads((run / "metrics.json").read_text())
preds = io.load_pred_file(str(paths.PREDS / "yolo11n_A.pkl"))
old = {}
for label in (paths.ARCHIVE / "datasets/cwd_CtoA_dota/test/annfiles").glob("*.txt"):
    old[label.stem] = {"obb": [{"poly": np.asarray(line.split()[:8], float).reshape(4, 2)}
                               for line in label.read_text().splitlines() if line.strip()]}
if not old or old.keys() != preds.keys():
    raise ValueError("DOTA and cached prediction stems differ")
for tag, gt in [("DOTA", old), ("current", io.load_gt("A"))]:
    images = build_images(preds, gt, "obb")
    result = metrics.evaluate(images, conf_thres=expected["c_star"], legacy_best_f1=True)
    det = result["detection"]["iou"]
    corr = result["correspondence"]["obb"]
    print(tag, len(gt), "tiles", det["n_gt"], "boxes")
    for k in ("iou_AP25", "iou_AP50", "iou_P", "iou_R", "iou_F1", "corr_F_inst", "corr_F_line"):
        prefix, key = k.split("_", 1)
        value = (det if prefix == "iou" else corr)[key]
        print(f"{k:14} saved {expected[k]:.6f}  replay {value:.6f}  delta {value-expected[k]:+.6f}")
