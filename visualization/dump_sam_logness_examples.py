"""Per example where SAM-logness beats SAM-argmax, dump separate clearly-filled crops into a folder:
  raw.png       clean RGB crop
  gt.png        GT log mask filled (cyan)
  argmax.png    SAM-argmax selected mask filled (red)   + R in filename
  logness.png   SAM-logness selected mask filled (green) + R in filename
Folder: figs/sam_logness_examples/ex##_<stem>/ .   envs/cu121 python dump_sam_logness_examples.py
"""
from configs import paths
import sys, pickle
from pathlib import Path
import numpy as np, cv2
from evaluation import io as EIO

CW = str(paths.TILES)
SAM = paths.SAM
OUT = paths.FIGURES / "sam_logness_examples"
OUT.mkdir(parents=True, exist_ok=True)
FL = "A"; NMAX = 10


def tub(m):
    ys, xs = np.where(m)
    if len(xs) < 3:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    return max(w, h) / max(min(w, h), 1e-3)


def rasters(polys, shape):
    out = []
    for p in polys:
        r = np.zeros(shape, np.uint8); cv2.fillPoly(r, [np.asarray(p).round().astype(np.int32)], 1); out.append(r > 0)
    return out


def overlay(base, m, color):
    c = base.copy().astype(np.float32)
    c[m] = 0.45 * c[m] + 0.55 * np.array(color, np.float32)
    c = c.astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(c, cnts, -1, color, 2)
    return c


gt = EIO.load_gt(FL, f"{CW}/{FL}/tiles", want_cwd=True)
amax = pickle.load(open(SAM / f"sam_{FL}_argmax.pkl", "rb"))
logn = pickle.load(open(SAM / f"sam_{FL}_logness.pkl", "rb"))

cand = []
for st, d in gt.items():
    if not d["cwd"]:
        continue
    shape = d["cwd"][0]["mask"].shape
    rs = rasters([o["poly"] for o in d["obb"]], shape)
    am = [m for m, _ in amax.get(st, [])]; lm = [m for m, _ in logn.get(st, [])]
    for inst in d["cwd"]:
        G = inst["mask"]; gA = int(G.sum())
        if gA < 200:
            continue
        bi, best = -1, 0
        for i, r in enumerate(rs):
            it = int((G & r).sum())
            if it > best:
                best, bi = it, i
        if bi < 0:
            continue
        B = rs[bi]
        Ua = np.zeros_like(B); Ul = np.zeros_like(B)
        for m in am:
            cl = m & B
            if cl.any(): Ua |= cl
        for m in lm:
            cl = m & B
            if cl.any(): Ul |= cl
        Ra = (Ua & G).sum() / gA; Rl = (Ul & G).sum() / gA
        ta, tl, tg = tub(Ua), tub(Ul), tub(G)
        if Rl - Ra > 0.35 and Rl > 0.7 and Ua.sum() > 50 and tl >= 2.3 and tl > ta and tg > 3.0:
            cand.append(dict(st=st, G=G, B=B, Ua=Ua, Ul=Ul, Ra=Ra, Rl=Rl, ta=ta, tl=tl, tg=tg))
cand.sort(key=lambda c: (c["Rl"] - c["Ra"]) + 0.1 * (c["tl"] - c["ta"]), reverse=True)

seen, picks = set(), []
for c in cand:
    if c["st"] in seen:
        continue
    seen.add(c["st"]); picks.append(c)
    if len(picks) >= NMAX:
        break

for idx, c in enumerate(picks):
    img = cv2.cvtColor(cv2.imread(f"{CW}/{FL}/tiles/{c['st']}.png"), cv2.COLOR_BGR2RGB)
    ys, xs = np.where(c["B"]); PAD = 45
    x0, x1 = max(xs.min() - PAD, 0), min(xs.max() + PAD, img.shape[1])
    y0, y1 = max(ys.min() - PAD, 0), min(ys.max() + PAD, img.shape[0])
    base = img[y0:y1, x0:x1]; crop = lambda m: m[y0:y1, x0:x1]
    d = OUT / f"ex{idx:02d}_{c['st']}"; d.mkdir(exist_ok=True)
    cv2.imwrite(str(d / "raw.png"), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(d / "gt.png"), cv2.cvtColor(overlay(base, crop(c["G"]), (0, 200, 255)), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(d / f"argmax_R{c['Ra']:.2f}_tub{c['ta']:.1f}.png"),
                cv2.cvtColor(overlay(base, crop(c["Ua"]), (235, 70, 70)), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(d / f"logness_R{c['Rl']:.2f}_tub{c['tl']:.1f}.png"),
                cv2.cvtColor(overlay(base, crop(c["Ul"]), (60, 200, 80)), cv2.COLOR_RGB2BGR))
    print(f"ex{idx:02d} {c['st']}: argmax R {c['Ra']:.2f} -> logness R {c['Rl']:.2f}  (GT tub {c['tg']:.1f})", flush=True)
print(f"=== {len(picks)} examples -> {OUT} ===", flush=True)
