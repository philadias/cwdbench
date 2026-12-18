"""Metric-capability figure (3-panel) for ONE detector, matched detections POOLED across test flights.
Default: OrientedFormer over B + ACC + deadtree_all (final_codebase preds pkls + centerline evaluator).
  (a) overlaid rotated-IoU vs F_line histogram of the same matched-correct detections (AP25/AP50 rejects %)
  (b) rotated-IoU vs GT aspect ratio, coloured by F_line, + median-IoU/bin
  (c) 4 AP50-rejected crops (IoU<0.5) with GT/pred boxes + centerlines
envs/cu121 python viz_metric_capability_pooled.py [model] [flightlist]
"""
from configs import paths
import sys, pickle
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D
from scipy.optimize import linear_sum_assignment
from evaluation import io as EIO
from evaluation.geometry import centerline_from_obb, line_prf
MODEL = sys.argv[1] if len(sys.argv) > 1 else "orientedformer"
FLIGHTS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["B", "ACC", "deadtree_all"]
DET = {"orientedformer": "OrientedFormer", "yolo11n": "YOLO11n-OBB", "o2_rtdetr": "O2-RT-DETR"}.get(MODEL, MODEL)
CONF, ETA, TAU = 0.30, 0.5, 4.0
OUT = paths.FIGURES; OUT.mkdir(exist_ok=True)


def poly2xywhr(p):
    (x, y), (w, h), a = cv2.minAreaRect(np.asarray(p, np.float32))
    return np.array([x, y, w, h, np.deg2rad(a)], float)


def cl(poly):
    return centerline_from_obb(poly2xywhr(poly))


def riou(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    if a[:,0].max()<b[:,0].min() or b[:,0].max()<a[:,0].min() or a[:,1].max()<b[:,1].min() or b[:,1].max()<a[:,1].min(): return 0.0
    try: inter, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error: return 0.0
    return inter/(cv2.contourArea(a)+cv2.contourArea(b)-inter+1e-9) if inter > 0 else 0.0


rows = []
for fl in FLIGHTS:
    P = pickle.load(open(paths.PREDS / f"{MODEL}_{paths.ARCHIVE_FLIGHTS.get(fl, fl)}.pkl", "rb"))
    gt = EIO.load_gt(fl, want_cwd=False)
    for st, d in gt.items():
        G = [o["poly"] for o in d["obb"]]
        if not G: continue
        key = st if st in P else st + ".png"
        preds = [(np.asarray(p, float), c) for p, c in P.get(key, []) if c >= CONF]
        if not preds: continue
        pcl = [cl(p) for p, _ in preds]; gcl = [cl(g) for g in G]
        F = np.zeros((len(preds), len(G)))
        for i in range(len(preds)):
            for j in range(len(G)):
                F[i, j] = line_prf(pcl[i], gcl[j], TAU)[2]
        cost = np.where(F >= ETA, 1 - F, 1e6)
        ri, cj = linear_sum_assignment(cost)
        for i, j in zip(ri, cj):
            if cost[i, j] >= 1e6: continue
            rows.append(dict(iou=riou(preds[i][0], G[j]), F=float(F[i, j]),
                             asp=gcl[j]["L"] / max(gcl[j]["W"], 1e-3),
                             pp=preds[i][0], gp=np.asarray(G[j], float),
                             pcen=pcl[i]["pts"], gcen=gcl[j]["pts"],
                             Wp=pcl[i]["W"], Wg=gcl[j]["W"], Lp=pcl[i]["L"], Lg=gcl[j]["L"],
                             dthd=abs(np.degrees(((pcl[i]["theta"] - gcl[j]["theta"] + np.pi/2) % np.pi) - np.pi/2)),
                             fl=fl, s=st))

iou = np.array([r["iou"] for r in rows]); flv = np.array([r["F"] for r in rows]); asp = np.array([r["asp"] for r in rows])
n = len(rows); p50 = 100*(iou < 0.5).mean(); p25 = 100*(iou < 0.25).mean(); med = np.median(iou)
print(f"[{DET}] pooled {FLIGHTS}: {n} matched detections | median IoU {med:.3f} | AP25 rejects {p25:.0f}% | AP50 rejects {p50:.0f}%", flush=True)

# ---------------- figure ----------------
IOU_C, FL_C, AP25_C, AP50_C = "#5B8FF9", "#3CB44B", "#E8684A", "#8B0000"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "savefig.facecolor": "white"})
fig = plt.figure(figsize=(13.5, 8.2))
gs = gridspec.GridSpec(2, 4, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.32, left=0.055, right=0.985, top=0.93, bottom=0.11)
axa = fig.add_subplot(gs[0, :2]); b = np.linspace(0, 1, 33)
axa.hist(iou, bins=b, color=IOU_C, alpha=0.75, edgecolor="white", linewidth=0.4, label="rotated IoU")
axa.hist(flv, bins=b, color=FL_C, alpha=0.75, edgecolor="white", linewidth=0.4, label="$F_{line}$")
yl = axa.get_ylim()[1]
axa.axvline(0.25, color=AP25_C, ls="--", lw=2); axa.axvline(0.5, color=AP50_C, ls="--", lw=2)
axa.text(0.235, yl*0.60, f"AP25 rejects {p25:.0f}%", color=AP25_C, ha="right", va="top", fontsize=14, fontweight="bold")
axa.text(0.515, yl*0.60, f"AP50 rejects {p50:.0f}%", color=AP50_C, ha="left", va="top", fontsize=14, fontweight="bold")
axa.set_xlabel("score"); axa.set_ylabel("# matched detections"); axa.set_xlim(0, 1)
axa.set_title(f"(a) Same {n} correct detections under both scores"); axa.legend(loc="upper left", fontsize=14, framealpha=0.9)
axb = fig.add_subplot(gs[0, 2:])
sc = axb.scatter(asp, iou, c=flv, cmap="viridis", vmin=0.5, vmax=1.0, s=16, alpha=0.8, edgecolor="none")
axb.axhline(0.5, color=AP50_C, ls="--", lw=1.4); axb.axhline(0.25, color=AP25_C, ls="--", lw=1.4)
axb.set_xscale("log"); axb.set_ylim(0, 1)
from matplotlib.ticker import NullFormatter
axb.xaxis.set_minor_formatter(NullFormatter())     # keep 10^0 / 10^1 only; drop overlapping minor labels
axb.set_xlabel("GT aspect ratio (length / width)"); axb.set_ylabel("rotated IoU")
axb.set_title("(b) IoU degrades with elongation; $F_{line}$ does not")
cb = fig.colorbar(sc, ax=axb, pad=0.01); cb.set_label("$F_{line}$", fontsize=14)
be = np.geomspace(max(asp.min(), 2), asp.max(), 8); bc = np.sqrt(be[:-1]*be[1:])
bm = [np.median(iou[(asp >= be[k]) & (asp < be[k+1])]) if ((asp >= be[k]) & (asp < be[k+1])).any() else np.nan for k in range(len(be)-1)]
axb.plot(bc, bm, "-o", color="#C0392B", lw=2, ms=4, label="median IoU / bin"); axb.legend(loc="lower left", fontsize=13)


def tight(r):
    wr = min(r["Wp"], r["Wg"])/max(r["Wp"], r["Wg"]); lr = min(r["Lp"], r["Lg"])/max(r["Lp"], r["Lg"])
    return wr >= 0.4 and lr >= 0.55 and r["dthd"] < 22
resc = [r for r in rows if r["iou"] < 0.5 and r["F"] >= 0.7 and tight(r)]
seen, picks = set(), []
for r in sorted(resc, key=lambda r: r["iou"]):
    if (r["fl"], r["s"]) in seen: continue
    seen.add((r["fl"], r["s"])); picks.append(r)
    if len(picks) >= 4: break
picks = sorted(picks, key=lambda r: -r["iou"])
for k, r in enumerate(picks[:4]):
    ax = fig.add_subplot(gs[1, k]); ax.axis("off")
    img = cv2.cvtColor(cv2.imread(f"{paths.site_dir(r['fl'])}/tiles/{r['s']}.png"), cv2.COLOR_BGR2RGB)
    allp = np.vstack([r["pp"], r["gp"]]).astype(int); PAD = 45
    x0, x1 = allp[:,0].min()-PAD, allp[:,0].max()+PAD; y0, y1 = allp[:,1].min()-PAD, allp[:,1].max()+PAD
    cx, cy = (x0+x1)/2, (y0+y1)/2; half = max(x1-x0, y1-y0)/2
    x0 = int(max(0, cx-half)); x1 = int(min(img.shape[1], cx+half)); y0 = int(max(0, cy-half)); y1 = int(min(img.shape[0], cy+half))
    off = np.array([x0, y0]); ax.imshow(img[y0:y1, x0:x1])
    def poly(p, c, ls="-"):
        q = np.asarray(p)-off; q = np.vstack([q, q[0]]); ax.plot(q[:,0], q[:,1], color=c, lw=1.8, ls=ls)
    def seg(pts, c, ls="-"):
        a, b2 = np.asarray(pts[0])-off, np.asarray(pts[1])-off; ax.plot([a[0], b2[0]], [a[1], b2[1]], color=c, lw=1.8, ls=ls)
    poly(r["gp"], "#17BECF"); poly(r["pp"], "#2ECC40"); seg(r["gcen"], "#FF8C1A", "--"); seg(r["pcen"], "#2E7D32", "-")
    ax.set_xlim(0, x1-x0); ax.set_ylim(y1-y0, 0)
    ax.set_title(f"IoU {r['iou']:.2f} · $F_{{line}}$ {r['F']:.2f}", fontsize=14, fontweight="normal")
fig.text(0.5, 0.47, "(c) AP50-rejected detections (IoU < 0.5): the log is correctly traced despite low box overlap",
         ha="center", fontsize=16, fontweight="bold")
leg = [Line2D([0],[0], color="#17BECF", lw=2, label="GT box"), Line2D([0],[0], color="#2ECC40", lw=2, label="predicted box"),
       Line2D([0],[0], color="#FF8C1A", lw=2, ls="--", label="GT centerline"), Line2D([0],[0], color="#2E7D32", lw=2, label="pred. centerline")]
fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 0.01))
fig.suptitle(f"{DET} — matched detections pooled over {', '.join(FLIGHTS)}", fontsize=13, y=0.995, x=0.5)
out = OUT / f"metric_capability_pooled_{MODEL}.png"
fig.savefig(out, dpi=150, bbox_inches="tight"); fig.savefig(str(out).replace(".png", ".pdf"), bbox_inches="tight")
print(f"-> {out}", flush=True)
