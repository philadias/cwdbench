"""F1 over (log length x aspect ratio), one heatmap per detector, flights B and ACC.

Unlike the recall/detectability heatmap, F1 needs an operating point: predictions are thresholded at
each model's val-selected c* (from metrics.json / acc_metrics.json), matched to GT greedily at rotated
IoU >= 0.5. Per (length x aspect) bin:
  recall(b)    = matched GT in bin b / all GT in bin b          (GT binned by GT geometry)
  precision(b) = TP preds in bin b / all kept preds in bin b    (preds binned by their own geometry)
  F1(b)        = 2PR/(P+R)
Cells with GT n < 15 drawn hollow. Renders figs/f1_size_aspect_{B,ACC}.png.  Run: envs/cu121 python.
"""
from configs import paths
import json, pickle
from pathlib import Path
import numpy as np, cv2, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from evaluation import io as EIO
from evaluation.probiou import rotated_iou_matrix

PRED = paths.PREDS; FIG = paths.FIGURES; FIG.mkdir(exist_ok=True)
GSD, MIN_N, IOU_THR = 0.0335, 15, 0.5
LB = [0, 6, 9, 12, 16, 1e9]; AB = [0, 4, 6, 8, 11, 1e9]
LL = ["<6", "6-9", "9-12", "12-16", "16+"]; AL = ["<4", "4-6", "6-8", "8-11", "11+"]
# display name, pred-pkl base, run-dir base (for c*)
# panel order = tab:main_results model order
MODELS = [("YOLO11n", "yolo11n", "yolo11n_cA"), ("RTMDet-R", "rtmdet_r", "rtmdet_r_cwd_cA"),
          ("O2-RT-DETR", "o2_rtdetr", "o2_rtdetr_cwd_cA"), ("OrientedFormer", "orientedformer", "orientedformer_cwd_cA"),
          ("ReDet", "redet", "redet_cwd_cA"), ("Oriented R-CNN", "oriented_rcnn", "oriented_rcnn_cwd_cA"),
          ("Strip R-CNN", "strip_rcnn", "strip_rcnn_cwd_cA"), ("LSKNet-S", "lsknet", "lsknet_cwd_cA")]
# optional CLI filter: comma-separated pkl basenames (e.g. "yolo11n,o2_rtdetr,rtmdet_r,orientedformer")
if len(sys.argv) > 1:
    _sel = sys.argv[1].split(","); MODELS = [m for m in MODELS if m[1] in _sel]
TILES = {"B": paths.site_dir("B") / "tiles",
         "ACC": paths.site_dir("ACC") / "tiles"}
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
GREEN = ["#e6f2df", "#cfe8c2", "#b3d99f", "#93c877", "#72b451", "#549f36", "#3d8a28", "#2c751f",
         "#1f6018", "#164c12", "#0e3a0d"]
CMAP = LinearSegmentedColormap.from_list("seqgreen", GREEN)


def geom(poly):
    (cx, cy), (w, h), a = cv2.minAreaRect(np.asarray(poly, np.float32))
    return max(w, h), max(min(w, h), 1e-3)


def bin_of(poly):
    L, W = geom(poly); Lm = L * GSD; asp = L / W
    li = min(np.searchsorted(LB, Lm, "right") - 1, len(LL) - 1)
    ai = min(np.searchsorted(AB, asp, "right") - 1, len(AL) - 1)
    return int(ai), int(li)


def cstar(rundir, flight):
    j = f"{paths.RUNS}/{rundir}_s0/{'metrics' if flight == 'B' else 'acc_metrics'}.json"
    return json.load(open(j))["c_star"]


def grids(gt, preds, cs):
    tp_gt = np.zeros((len(AL), len(LL))); n_gt = np.zeros_like(tp_gt)
    tp_pr = np.zeros_like(tp_gt); n_pr = np.zeros_like(tp_gt)
    for st, d in gt.items():
        gp = [inst["poly"] for inst in d["obb"]]
        rows = sorted([r for r in preds.get(st, []) if r[1] >= cs], key=lambda r: -r[1])
        pp = [np.asarray(r[0], float) for r in rows]
        used = set(); tp_flag = [False] * len(pp)
        if pp and gp:
            iou = np.asarray(rotated_iou_matrix(pp, gp))
            for pi in range(len(pp)):
                order = np.argsort(-iou[pi])
                for gi in order:
                    if iou[pi, gi] < IOU_THR:
                        break
                    if gi not in used:
                        used.add(int(gi)); tp_flag[pi] = True; break
        for gi, g in enumerate(gp):
            ai, li = bin_of(g); n_gt[ai, li] += 1
            if gi in used: tp_gt[ai, li] += 1
        for pi, p in enumerate(pp):
            ai, li = bin_of(p); n_pr[ai, li] += 1
            if tp_flag[pi]: tp_pr[ai, li] += 1
    R = tp_gt / np.maximum(n_gt, 1); P = tp_pr / np.maximum(n_pr, 1)
    F1 = np.where((P + R) > 0, 2 * P * R / np.maximum(P + R, 1e-9), 0.0)
    return F1, R, P, n_gt


def render(flight, panels, N):
    ncol = 2 if len(panels) <= 4 else 4; nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 5.9 * nrow), facecolor=SURFACE, squeeze=False)
    fig.suptitle(f"F1 by log length x aspect ratio  -  flight {flight}  (IoU>={IOU_THR}, "
                 f"GSD {GSD} m/px, cells n<{MIN_N} hollow)", fontsize=16, color=INK, y=0.995)
    axes = axes.ravel()
    for ax in axes[len(panels):]:
        ax.axis("off")
    for ax, (name, F1) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        Fm = np.ma.masked_where(N < MIN_N, F1)
        ax.imshow(Fm, cmap=CMAP, vmin=0, vmax=1, origin="lower", aspect="auto")
        for i in range(F1.shape[0]):
            for j in range(F1.shape[1]):
                if N[i, j] < MIN_N:
                    ax.text(j, i, f"n={int(N[i,j])}", ha="center", va="center", fontsize=13, color=INK2, style="italic")
                else:
                    hot = F1[i, j] > 0.55
                    ax.text(j, i, f"{F1[i,j]:.2f}", ha="center", va="center", fontsize=19,
                            color="#ffffff" if hot else INK, fontweight="medium")
                    ax.text(j, i - 0.30, f"n={int(N[i,j])}", ha="center", va="center",
                            fontsize=12, color="#ffffff" if hot else INK2)
        ax.set_xticks(range(len(LL)), LL, fontsize=15, color=INK)
        ax.set_yticks(range(len(AL)), AL, fontsize=15, color=INK)
        ax.set_xlabel("log length (m)", fontsize=15, color=INK)
        ax.set_ylabel("aspect ratio (L/W)", fontsize=15, color=INK)
        ax.set_title(name, fontsize=18, fontweight="bold", color=INK, pad=8)
    fig.subplots_adjust(top=0.90, bottom=0.06, left=0.05, right=0.985, hspace=0.32, wspace=0.22)
    tag = "main" if len(MODELS) == 4 else "full"
    out = FIG / f"f1_size_aspect_{tag}_{flight}.png"; fig.savefig(out, dpi=130, facecolor=SURFACE, bbox_inches="tight"); plt.close(fig)
    print(f"[fig] {out}")


for flight in ("B", "ACC"):
    gt = EIO.load_gt(flight, TILES[flight], want_cwd=False)
    panels = []
    for name, base, rundir in MODELS:
        pk = PRED / f"{base}_{paths.ARCHIVE_FLIGHTS.get(flight, flight)}.pkl"
        if not pk.exists(): raise FileNotFoundError(pk)
        preds = pickle.load(open(pk, "rb"))
        cs = cstar(rundir, flight)
        F1, R, P, N = grids(gt, preds, cs)
        panels.append((name, F1))
        print(f"[{flight}] {name:<16} c*={cs:.3f}  overall F1 {np.average(F1, weights=N):.3f}", flush=True)
    render(flight, panels, N)
