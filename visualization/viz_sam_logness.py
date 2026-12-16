"""Paper figure: where SAM-logness beats SAM-argmax, and why.
SAM returns several candidate masks per box; argmax keeps the highest SAM-IoU-score candidate,
logness keeps the most tubular one. For thin fallen logs SAM's top-scored candidate is often a
compact blob (covers the wide end / a bright patch), while a lower-scored but tubular candidate
traces the whole log. We find GT logs where logness recovery >> argmax recovery and show both masks.

Rows = examples; cols = [argmax mask, logness mask] over the same crop.
cyan = GT log outline.  red = SAM-argmax mask.  green = SAM-logness mask.
envs/cu121 python viz_sam_logness.py
"""
from configs import paths
import sys, pickle
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from evaluation import io as EIO

CW = str(paths.TILES)
SAM = paths.SAM
FIGS = paths.FIGURES; FIGS.mkdir(parents=True, exist_ok=True)
FL = "A"


def tub(m):                                  # tubularity = elongation of the mask's minAreaRect
    ys, xs = np.where(m)
    if len(xs) < 3:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    return max(w, h) / max(min(w, h), 1e-3)


def obb_rasters(polys, shape):
    out = []
    for p in polys:
        r = np.zeros(shape, np.uint8); cv2.fillPoly(r, [np.asarray(p).round().astype(np.int32)], 1); out.append(r > 0)
    return out


gt = EIO.load_gt(FL, f"{CW}/{FL}/tiles", want_cwd=True)
amax = pickle.load(open(SAM / f"sam_{FL}_argmax.pkl", "rb"))
logn = pickle.load(open(SAM / f"sam_{FL}_logness.pkl", "rb"))

cand = []
for st, d in gt.items():
    if not d["cwd"]:
        continue
    shape = d["cwd"][0]["mask"].shape
    polys = [o["poly"] for o in d["obb"]]
    rasters = obb_rasters(polys, shape)
    am = [m for m, _ in amax.get(st, [])]; lm = [m for m, _ in logn.get(st, [])]
    for inst in d["cwd"]:
        G = inst["mask"]
        # pair GT mask -> its GT OBB (max overlap)
        bi, best = -1, 0
        for i, r in enumerate(rasters):
            inter = int((G & r).sum())
            if inter > best:
                best, bi = inter, i
        if bi < 0:
            continue
        B = rasters[bi]; gA = int(G.sum())
        if gA < 200:
            continue
        Ua = np.zeros_like(B); Ul = np.zeros_like(B)
        for m in am:
            c = m & B
            if c.any(): Ua |= c
        for m in lm:
            c = m & B
            if c.any(): Ul |= c
        Ra = (Ua & G).sum() / gA; Rl = (Ul & G).sum() / gA
        ta, tl, tg = tub(Ua), tub(Ul), tub(G)
        # clean "argmax blob -> logness tubular" story: logness recovers much more, its mask is
        # elongated and more tubular than argmax's, and the GT log is genuinely thin.
        if (Rl - Ra > 0.35 and Rl > 0.7 and Ua.sum() > 50 and tl >= 2.3 and tl > ta and tg > 3.0):
            cand.append(dict(st=st, G=G, B=B, Ua=Ua, Ul=Ul, Ra=Ra, Rl=Rl, ta=ta, tl=tl, tg=tg, bi=bi, poly=polys[bi]))
cand.sort(key=lambda c: (c["Rl"] - c["Ra"]) + 0.1 * (c["tl"] - c["ta"]), reverse=True)
# de-dup by tile, keep variety
seen, picks = set(), []
for c in cand:
    if c["st"] in seen:
        continue
    seen.add(c["st"]); picks.append(c)
    if len(picks) >= 5:
        break
print(f"candidates {len(cand)}  rendered {len(picks)}", flush=True)

plt.rcParams.update({"font.size": 11, "figure.facecolor": "white", "savefig.facecolor": "white"})
n = len(picks)
fig = plt.figure(figsize=(8.6, 2.75 * n + 0.6))
gs = gridspec.GridSpec(n, 2, hspace=0.5, wspace=0.06, left=0.02, right=0.99, top=1 - 0.55 / (2.75 * n + 0.6), bottom=0.04)
fig.suptitle("SAM mask selection for thin logs:  argmax (max SAM-IoU)  vs  logness (max tubularity)",
             fontsize=13, fontweight="bold", y=1 - 0.16 / (2.55 * n + 0.5))
img_cache = {}
for row, c in enumerate(picks):
    if c["st"] not in img_cache:
        img_cache[c["st"]] = cv2.cvtColor(cv2.imread(f"{CW}/{FL}/tiles/{c['st']}.png"), cv2.COLOR_BGR2RGB)
    img = img_cache[c["st"]]
    ys, xs = np.where(c["B"]); PAD = 40
    x0, x1 = max(xs.min() - PAD, 0), min(xs.max() + PAD, img.shape[1])
    y0, y1 = max(ys.min() - PAD, 0), min(ys.max() + PAD, img.shape[0])
    base = img[y0:y1, x0:x1]
    left_ax = None
    for col, (U, colr, name, R, t) in enumerate([
            (c["Ua"], (235, 70, 70), "SAM-argmax", c["Ra"], c["ta"]),
            (c["Ul"], (60, 200, 80), "SAM-logness", c["Rl"], c["tl"])]):
        ax = fig.add_subplot(gs[row, col]); ax.axis("off")
        if col == 0:
            left_ax = ax
        canvas = base.copy().astype(np.float32)
        um = U[y0:y1, x0:x1]
        ov = np.zeros_like(canvas); ov[um] = colr
        canvas[um] = 0.5 * canvas[um] + 0.5 * ov[um]
        canvas = canvas.astype(np.uint8)
        Gc = c["G"][y0:y1, x0:x1].astype(np.uint8)
        cnts, _ = cv2.findContours(Gc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (0, 220, 255), 2)              # GT cyan outline
        ax.imshow(canvas)
        ax.set_title(f"{name}   R {R:.2f}   tubularity {t:.1f}", fontsize=10,
                     color=("#B03A2E" if col == 0 else "#1E8449"), fontweight="bold", pad=2)
    pos = left_ax.get_position()                                          # caption just under this row
    fig.text(0.5, pos.y0 - 0.012,
             f"argmax keeps a compact blob (tubularity {c['ta']:.1f}) → recovers only {c['Ra']*100:.0f}%;   "
             f"logness keeps the tubular candidate (tubularity {c['tl']:.1f}) → recovers {c['Rl']*100:.0f}%   ·   GT log tubularity {c['tg']:.1f}",
             ha="center", fontsize=8.7, color="#444")
fig.text(0.5, 0.004, "cyan = GT log outline   ·   red = selected SAM-argmax mask   ·   green = selected SAM-logness mask   ·   flight A",
         ha="center", fontsize=9, color="#333")
fig.savefig(FIGS / "sam_logness_vs_argmax.png", dpi=200, bbox_inches="tight")
fig.savefig(FIGS / "sam_logness_vs_argmax.pdf", bbox_inches="tight")
print(f"-> {FIGS}/sam_logness_vs_argmax.png", flush=True)
