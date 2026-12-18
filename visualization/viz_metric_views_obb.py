"""Show the SAME model predictions re-judged under three acceptance criteria:
  AP25 (rot-IoU>=0.25) | AP50 (rot-IoU>=0.5) | centerline (F_line>=eta).
green = accepted (counts as correct under that criterion), red = rejected.  One tile, rows = 4 detectors.
envs/cu121 python viz_metric_views_obb.py <FLIGHT> [tile_stem]
"""
from configs import paths
import sys, pickle
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from evaluation import io as EIO
from evaluation.metrics import _centerline, G
FL = sys.argv[1] if len(sys.argv) > 1 else "B"
MODELS = [("yolo11n", "YOLO11n-OBB"), ("o2_rtdetr", "O2-RT-DETR"),
          ("oriented_rcnn", "Oriented-RCNN"), ("strip_rcnn", "Strip-RCNN")]
        #   ("orientedformer", "OrientedFormer"), ("rtmdet_r", "RTMDet-R")]
CONF, ETA, TAU_MIN = 0.25, 0.5, 4.0
GREEN, RED, CYAN = (60, 220, 60), (235, 70, 70), (0, 220, 255)
P = {n: pickle.load(open(paths.PREDS / f"{n}_{paths.ARCHIVE_FLIGHTS.get(FL, FL)}.pkl", "rb")) for n, _ in MODELS}
gt = EIO.load_gt(FL, want_cwd=False)


def poly2xywhr(poly):
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.asarray(poly, np.float32))
    return np.array([cx, cy, w, h, np.deg2rad(ang)], float)


def iou(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    if a[:,0].max()<b[:,0].min() or b[:,0].max()<a[:,0].min() or a[:,1].max()<b[:,1].min() or b[:,1].max()<a[:,1].min(): return 0.0
    try: inter, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error: return 0.0
    return inter/(cv2.contourArea(a)+cv2.contourArea(b)-inter+1e-9) if inter > 0 else 0.0


def fline(pp, gp):   # max F_line of pred centerline vs a GT centerline
    pc = _centerline({"xywhr": poly2xywhr(pp), "mask": None}, "obb")
    gc = _centerline({"xywhr": poly2xywhr(gp), "mask": None}, "obb")
    return G.line_prf(pc, gc, TAU_MIN)[2]


# pick a dense, legibly-detected tile (unless given)
if len(sys.argv) > 2:
    TILE = sys.argv[2]
else:
    best = None
    for st in sorted(set(gt) & set(P["oriented_rcnn"])):
        Gp = [np.asarray(o["poly"], np.float32) for o in gt[st]["obb"]]
        if not (10 <= len(Gp) <= 22): continue
        preds = [np.asarray(p, np.float32) for p, s in P["oriented_rcnn"].get(st, []) if s >= CONF]
        rec = sum(1 for g in Gp if max((iou(g, p) for p in preds), default=0) >= 0.25)/len(Gp)
        if best is None or rec > best[0]: best = (rec, st)
    TILE = best[1]
print("tile:", TILE, flush=True)

rgb = cv2.cvtColor(cv2.imread(f"{paths.site_dir(FL)}/tiles/{TILE}.png"), cv2.COLOR_BGR2RGB)
Gpolys = [np.asarray(o["poly"], np.float32) for o in gt[TILE]["obb"]]
COLS = ["GT", "AP25  (IoU≥0.25)", "AP50  (IoU≥0.50)", "centerline  (F_line≥0.5)"]
fig, ax = plt.subplots(len(MODELS), 4, figsize=(4.4*4, 4.6*len(MODELS)))

def draw(items, thick=2, gt_ref=False):
    im = rgb.copy()
    if gt_ref:
        for g in Gpolys: cv2.polylines(im, [g.astype(np.int32)], True, CYAN, 1)
    for p, c in items: cv2.polylines(im, [np.asarray(p).astype(np.int32)], True, c, thick)
    return im

for r, (n, disp) in enumerate(MODELS):
    preds = [np.asarray(p, np.float32) for p, s in P[n].get(TILE, []) if s >= CONF]
    maxi = [max((iou(g, p) for g in Gpolys), default=0.0) for p in preds]
    maxf = [max((fline(p, g) for g in Gpolys), default=0.0) for p in preds]
    # GT column
    ax[r, 0].imshow(draw([(g, CYAN) for g in Gpolys])); ax[r, 0].axis("off")
    ax[r, 0].set_ylabel(disp, fontsize=13)
    ax[r, 0].set_title(f"{disp}\nGT ({len(Gpolys)} logs)" if r == 0 else disp, fontsize=12)
    for c, (crit, acc) in enumerate([("AP25", [i >= 0.25 for i in maxi]),
                                     ("AP50", [i >= 0.50 for i in maxi]),
                                     ("cl", [f >= ETA for f in maxf])]):
        items = [(p, GREEN if ok else RED) for p, ok in zip(preds, acc)]
        ax[r, c+1].imshow(draw(items, gt_ref=True)); ax[r, c+1].axis("off")
        head = (COLS[c+1] + "\n") if r == 0 else ""
        ax[r, c+1].set_title(f"{head}accept {sum(acc)} / {len(preds)}", fontsize=11)
FLAB = {"B": "Woodfin B", "ACC": "ACC (cross-site)", "deadtree_all": "deadtree (cross-domain)", "NC": "NC (cross-site)"}
fig.suptitle(f"Same detections re-judged under each metric — flight {FLAB.get(FL, FL)}, tile {TILE}\n"
             "green = accepted (correct under this criterion), red = rejected; thin cyan = GT.  conf≥0.25",
             fontsize=14, y=1.0)
plt.tight_layout()
OUT = paths.FIGURES / f"metricviews_obb_v2_{FL}_{TILE}.png"
fig.savefig(OUT, dpi=105, bbox_inches="tight")
print("->", OUT, flush=True)
