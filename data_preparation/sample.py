"""Assemble a small SAMPLE supplementary dataset: 5 best tiles per flight with RGB, OBB boxes,
instance masks, a human-readable viz, and (where available) LiDAR + dsmdtm CHM overlays.
Run python3 bench.py prepare sample.
"""
from configs import paths
import sys, json, shutil
from pathlib import Path
import numpy as np, cv2
from evaluation import io as EIO
CW = str(paths.TILES)
OUT = paths.WORK / "sample_dataset"
OUT.mkdir(parents=True)

# (folder name [paper], internal key, lidar-CHM dir | None, dsmdtm dir | None, has_masks, target log count)
FLIGHTS = [
    ("Woodfin-A_train", "C", "chm_overlays_pc", "chm_overlays_dsmdtm", True, 15),
    ("Woodfin-B_test", "A", "chm_overlays", "chm_overlays_dsmdtm", True, 12),
    ("ACC_test", "ACC", "chm_overlays_pc", None, True, 8),
    ("deadtrees.earth_test", "deadtree_all", None, None, True, 12),
    ("NC_test", "NC", None, None, False, None),
]
CYAN = (0, 220, 255)


def pick(gt, target, n=5):
    if target is None:                                   # NC: take all (only 5)
        return sorted(gt)[:n]
    scored = sorted(gt, key=lambda st: abs(len(gt[st]["obb"]) - target))
    # keep those with a reasonable count, distinct
    return scored[:n]


def draw_viz(rgb, obbs, masks):
    im = rgb.astype(np.float32).copy()
    if masks:
        import matplotlib.pyplot as plt
        for i, m in enumerate(masks):
            col = np.array(plt.cm.tab20(i % 20)[:3]) * 255
            im[m] = 0.55 * im[m] + 0.45 * col
    for o in obbs:
        cv2.polylines(im, [np.asarray(o).astype(np.int32)], True, CYAN, 2)
    return im.clip(0, 255).astype(np.uint8)


summary = {}
for folder, fl, lidar, dsm, has_masks, target in FLIGHTS:
    gt = EIO.load_gt(fl, f"{CW}/{fl}/tiles", want_cwd=has_masks)
    tiles = pick(gt, target)
    d = OUT / folder
    (d / "images").mkdir(parents=True); (d / "obb").mkdir(); (d / "viz").mkdir(); (d / "annotations_labelme").mkdir()
    if has_masks: (d / "masks").mkdir()
    if lidar: (d / "chm_lidar").mkdir()
    if dsm: (d / "chm_dsmdtm").mkdir()
    rows = []
    for st in tiles:
        rgb = cv2.cvtColor(cv2.imread(f"{CW}/{fl}/tiles/{st}.png"), cv2.COLOR_BGR2RGB)
        cv2.imwrite(str(d / "images" / f"{st}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        # LabelMe source json
        js = Path(f"{CW}/{fl}/tiles/{st}.json")
        if js.exists(): shutil.copy(js, d / "annotations_labelme" / f"{st}.json")
        # OBB -> DOTA txt
        obbs = [o["poly"] for o in gt[st]["obb"]]
        with open(d / "obb" / f"{st}.txt", "w") as f:
            for p in obbs:
                f.write(" ".join(f"{v:.1f}" for v in np.asarray(p).ravel()) + " cwd 0\n")
        # masks -> instance-label PNG (0=bg, 1..N=logs)
        masks = [np.asarray(e["mask"]).astype(bool) for e in gt[st]["cwd"]] if has_masks else []
        if has_masks:
            lab = np.zeros(rgb.shape[:2], np.uint8)
            for i, m in enumerate(masks): lab[m] = i + 1
            cv2.imwrite(str(d / "masks" / f"{st}.png"), lab)
        # viz
        cv2.imwrite(str(d / "viz" / f"{st}.png"), cv2.cvtColor(draw_viz(rgb, obbs, masks), cv2.COLOR_RGB2BGR))
        # CHM overlays
        for tag, ov in [("chm_lidar", lidar), ("chm_dsmdtm", dsm)]:
            if ov:
                src = Path(f"{CW}/{fl}/{ov}/{st}.png")
                if src.exists(): shutil.copy(src, d / tag / f"{st}.png")
        rows.append((st, len(obbs), len(masks)))
    summary[folder] = (fl, rows, lidar, dsm, has_masks)
    print(f"[{folder}] ({fl}) {len(tiles)} tiles: " + ", ".join(f"{st}({nb}b/{nm}m)" for st, nb, nm in rows), flush=True)

import pickle
pickle.dump(summary, open(OUT / "summary.pkl", "wb"))
print("=== DONE ===", flush=True)
