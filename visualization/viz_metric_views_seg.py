"""Segmentation metric-views: same predictions under three criteria.
  cols: GT | mask-AP25 (mask-IoU>=0.25) | mask-AP50 (mask-IoU>=0.5) | IoU_box (table metric).
mask-AP25/AP50 colour each predicted mask green=accepted / red=rejected (cached masks, conf>=0.25).
IoU_box is the TABLE metric: per GT log, UNION of scored masks (score>=c*) clipped to the log's GT OBB,
IoU vs GT mask; each log tinted on a red(0)->green(1) scale (no per-mask threshold) + union outlined.
rows = seg models.  envs/cu121 python viz_metric_views_seg.py <FLIGHT>
Needs figs/seg_examples/<flight>/{masks_*.pkl, scored_all.pkl, tiles.json}.
"""
from configs import paths
import sys, json, pickle
from pathlib import Path
import numpy as np, cv2
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from evaluation import io as EIO
from models.segmentation.mask_recovery import _best_obb, _oriented_box
FL = sys.argv[1] if len(sys.argv) > 1 else "B"
archive_id = paths.ARCHIVE_FLIGHTS.get(FL, FL)
D = paths.EXAMPLES / archive_id
MR = paths.PROTOCOL
TILE = json.load(open(D / "tiles.json"))[0]
# (display, cached-mask key, scored key, proto json for c* + table value)
MODELS = [("YOLO11n-seg", "masks_yolo", "yolo", f"proto_yolo_{archive_id}_s1"),
          ("Mask2Former-EffNet", "masks_m2f_effnet", "m2f_effnet", f"proto_m2f_effnet_{archive_id}"),
          ("Mask2Former-DINOv3", "masks_m2f_dinov3", "m2f_dinov3", f"proto_m2f_dinov3_{archive_id}"),
          ("SAM +logness †", "masks_sam", "sam_logness", f"proto_sam_logness_{archive_id}"),
          ("YOLOv8 dw zero-shot", "masks_yolov8_dw_zero", "yolov8_dw_zero", f"proto_yolov8_deadwood_zero_{archive_id}"),
          ("YOLOv8 dw fine-tuned", "masks_yolov8_dw_ft", "yolov8_dw_ft", f"proto_yolov8_deadwood_ft_{archive_id}")]
gt = EIO.load_gt(FL, want_cwd=True, stems={TILE})[TILE]
GTM = [np.asarray(e["mask"]).astype(bool) for e in gt["cwd"]]
OBB = [np.asarray(o["poly"], np.float64) for o in gt["obb"]]
CACHED = {k: [np.asarray(m).astype(bool) for m in pickle.load(open(D / f"{k}.pkl", "rb")).get(TILE, [])] for _, k, _, _ in MODELS}
scored = pickle.load(open(D / "scored_all.pkl", "rb"))
rgb = cv2.cvtColor(cv2.imread(f"{paths.site_dir(FL)}/tiles/{TILE}.png"), cv2.COLOR_BGR2RGB)
H, W = GTM[0].shape
obb_rasters = []
for p in OBB:
    r = np.zeros((H, W), np.uint8); cv2.fillPoly(r, [p.round().astype(np.int32)], 1); obb_rasters.append(r > 0)
GREEN, RED, CYAN = np.array([60, 220, 60.]), np.array([240, 60, 60.]), np.array([0, 200, 235.])
CMAP = mpl.colormaps["RdYlGn"]


def miou(a, b):
    i = np.logical_and(a, b).sum(); u = np.logical_or(a, b).sum(); return i/u if u else 0.0


def overlay(masks_cols, gt_ref=False):
    im = rgb.astype(np.float32).copy()
    for m, col in masks_cols:
        im[m] = 0.45*im[m] + 0.55*col
        cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cn, -1, col.tolist(), 2)
    if gt_ref:
        for g in GTM:
            cn, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cn, -1, CYAN.tolist(), 1)
    return im.clip(0, 255).astype(np.uint8)


def cstar_of(pf):
    return json.loads((MR / f"{pf}.json").read_text())["cstar"]


def recover(preds):   # table metric: union of scored masks clipped to each log's GT OBB, IoU vs GT
    ious, Us = [], []
    for G in GTM:
        box = _best_obb(G, obb_rasters, OBB)
        box = np.asarray(box, np.float64) if box is not None else _oriented_box(G)
        x0, y0 = np.floor(box.min(0)).astype(int); x1, y1 = np.ceil(box.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W), min(y1, H)
        Gc = G[y0:y1, x0:x1]
        bm = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(bm, [(box - [x0, y0]).round().astype(np.int32)], 1); bm = bm > 0
        U = np.zeros_like(bm); Uf = np.zeros((H, W), bool)
        for pm, _s in preds:
            clip = pm[y0:y1, x0:x1] & bm
            if clip.any(): U |= clip
        inter = int((U & Gc).sum()); gA = int(Gc.sum()); uA = int(U.sum())
        Uf[y0:y1, x0:x1] = U
        ious.append(inter / (uA + gA - inter) if (uA + gA - inter) else 0.0); Us.append(Uf)
    return ious, Us


COLS = ["GT", "mask-AP25 (IoU≥0.25)", "mask-AP50 (IoU≥0.50)", "IoU_box (union-in-OBB @ c*, ≥0.5)"]
fig, ax = plt.subplots(len(MODELS), 4, figsize=(4.6*4, 4.6*len(MODELS)))
for r, (disp, ck, sk, pf) in enumerate(MODELS):
    masks = CACHED[ck]
    maxi = [max((miou(m, g) for g in GTM), default=0.0) for m in masks]
    # GT
    ax[r, 0].imshow(overlay([(m, CYAN) for m in GTM])); ax[r, 0].axis("off")
    ax[r, 0].set_title(f"{disp}\nGT ({len(GTM)})" if r == 0 else disp, fontsize=12)
    # mask-AP25 / AP50 (per-mask green/red)
    for c, acc in enumerate([[i >= 0.25 for i in maxi], [i >= 0.50 for i in maxi]]):
        mc = [(m, GREEN if ok else RED) for m, ok in zip(masks, acc)]
        ax[r, c+1].imshow(overlay(mc, gt_ref=True)); ax[r, c+1].axis("off")
        ax[r, c+1].set_title(((COLS[c+1] + "\n") if r == 0 else "") + f"accept {sum(acc)} / {len(masks)}", fontsize=11)
    # IoU_box (table metric, per-log union recovery, RdYlGn)
    cs = cstar_of(pf)
    preds = scored.get(sk, []) if cs < 0 else [(m, s) for m, s in scored.get(sk, []) if s >= cs]
    ious, Us = recover(preds)
    im = rgb.astype(np.float32).copy()
    rec = 0
    for iv, U in zip(ious, Us):
        if iv >= 0.3:                                             # recovered -> paint the PREDICTED union green
            rec += 1
            im[U] = 0.45*im[U] + 0.55*GREEN
            cn, _ = cv2.findContours(U.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cn, -1, GREEN.tolist(), 2)
    ax[r, 3].imshow(im.clip(0, 255).astype(np.uint8)); ax[r, 3].axis("off")
    ax[r, 3].set_title(("IoU_box\n" if r == 0 else "") + f"accept {rec} / {len(GTM)}", fontsize=11)
FLAB = {"B": "Woodfin B", "ACC": "ACC (cross-site)", "deadtree_all": "deadtree (cross-domain)"}
fig.suptitle(f"Seg predictions re-judged under each metric — flight {FLAB.get(FL, FL)}, tile {TILE}\n"
             "AP25/AP50: each predicted mask green=accepted, red=rejected (conf≥0.25).  "
             "IoU_box: for logs recovered (union-in-OBB IoU_box ≥ 0.3), the predicted union mask is shown in green; accept = #recovered logs.",
             fontsize=13, y=1.0)
plt.tight_layout(rect=[0, 0, 0.96, 1])
OUT = paths.FIGURES / f"metricviews_seg_{FL}.png"
fig.savefig(OUT, dpi=100, bbox_inches="tight")
print("->", OUT, flush=True)
