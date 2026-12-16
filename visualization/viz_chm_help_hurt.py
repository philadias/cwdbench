"""Examples of CHM helping (ACC) and misguiding (A). One gated fusion model, predicted CHM-on vs
CHM-off (chm_off toggle) on each tile. Per GT box compare best rotated-IoU with/without CHM:
  HELP  (ACC): recovered only with CHM   (iou_on>=T_hit, iou_off<T_miss)
  HURT  (A):   lost with CHM              (iou_off>=T_hit, iou_on<T_miss)  OR CHM-only false positive
Renders crops: RGB + GT(cyan) + CHM-off preds(red) + CHM-on preds(green), beside the CHM overlay crop.
envs/cu121 python viz_chm_help_hurt.py
"""
from configs import paths
import sys, glob, json
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
import native_overlay
import __main__ as _m; _m.GatedOverlayOBBModel = native_overlay.GatedOverlayOBBModel
import torch
from ultralytics.utils.nms import non_max_suppression
from evaluation import io as EIO

CW = str(paths.TILES)
CKPT = str(paths.FUSION_WEIGHTS / "figure_8/seed_0/best.pt")
OV = {"A": "chm_overlays", "ACC": "chm_overlays_pc"}
OUT = paths.FIGURES; OUT.mkdir(parents=True, exist_ok=True)
CONF, T_HIT, T_MISS = 0.25, 0.40, 0.15
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = torch.load(CKPT, map_location="cpu", weights_only=False)["model"].float().to(dev).eval()


def six(rgb_png, ov_png):
    rgb = cv2.cvtColor(cv2.imread(rgb_png), cv2.COLOR_BGR2RGB)
    ov = cv2.cvtColor(cv2.imread(ov_png), cv2.COLOR_BGR2RGB) if Path(ov_png).exists() else np.full_like(rgb, 114)
    if ov.shape[:2] != rgb.shape[:2]:
        ov = cv2.resize(ov, (rgb.shape[1], rgb.shape[0]))
    return np.dstack([rgb, ov]).astype(np.float32) / 255.0, rgb, ov


def xywhr2poly(b):
    x, y, w, h, r = [float(v) for v in b]; c, s = np.cos(r), np.sin(r)
    p = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]])
    return p @ np.array([[c, -s], [s, c]]).T + [x, y]


@torch.no_grad()
def predict(t, use_ov):
    model.chm_off = not use_ov
    raw = model(t)
    det = non_max_suppression(raw[0] if isinstance(raw, (tuple, list)) else raw, CONF, 0.7, nc=1, rotated=True)[0].cpu().numpy()
    return [(xywhr2poly(np.concatenate([b[:4], b[-1:]])), float(b[4])) for b in det] if len(det) else []


def iou(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    if a[:, 0].max() < b[:, 0].min() or b[:, 0].max() < a[:, 0].min() or a[:, 1].max() < b[:, 1].min() or b[:, 1].max() < a[:, 1].min():
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error:
        return 0.0
    if inter <= 0:
        return 0.0
    aa = cv2.contourArea(a); ab = cv2.contourArea(b)
    return inter / (aa + ab - inter + 1e-9)


def best_iou(g, preds):
    return max([iou(g, p) for p, _ in preds], default=0.0)


def scan(fl, want):     # want='help' or 'hurt'
    gt = EIO.load_gt(fl, f"{CW}/{fl}/tiles", want_cwd=False)
    stems = sorted(gt)
    if fl == "A":
        stems = stems[:120]
    hits = []
    for st in stems:
        t, rgb, ov = six(f"{CW}/{fl}/tiles/{st}.png", f"{CW}/{fl}/{OV[fl]}/{st}.png")
        tt = torch.from_numpy(t.transpose(2, 0, 1)).unsqueeze(0).to(dev)
        pon = predict(tt, True); poff = predict(tt, False)
        for g in [o["poly"] for o in gt[st]["obb"]]:
            i_on = best_iou(g, pon); i_off = best_iou(g, poff)
            if want == "help" and i_on >= T_HIT and i_off < T_MISS:
                hits.append((i_on - i_off, st, g, pon, poff, rgb, ov, i_on, i_off))
            if want == "hurt" and i_off >= T_HIT and i_on < T_MISS:
                hits.append((i_off - i_on, st, g, pon, poff, rgb, ov, i_on, i_off))
    hits.sort(key=lambda x: -x[0])
    seen, picks = set(), []
    for h in hits:
        if h[1] in seen:
            continue
        seen.add(h[1]); picks.append(h)
        if len(picks) >= 4:
            break
    return picks


def render(picks, title, fname, oncolor_label):
    n = len(picks)
    if n == 0:
        print(f"[{title}] no cases"); return
    fig = plt.figure(figsize=(8.4, 3.0 * n + 0.5))
    gs = gridspec.GridSpec(n, 2, hspace=0.32, wspace=0.05, left=0.02, right=0.99,
                           top=1 - 0.4 / (3.0 * n + 0.5), bottom=0.03)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1 - 0.13 / (3.0 * n + 0.5))
    for row, (_, st, g, pon, poff, rgb, ov, i_on, i_off) in enumerate(picks):
        allp = g.astype(int); PAD = 90
        x0 = max(allp[:, 0].min() - PAD, 0); x1 = min(allp[:, 0].max() + PAD, rgb.shape[1])
        y0 = max(allp[:, 1].min() - PAD, 0); y1 = min(allp[:, 1].max() + PAD, rgb.shape[0])
        def crop(im):
            c = im[y0:y1, x0:x1].copy(); off = np.array([x0, y0])
            cv2.polylines(c, [(g - off).astype(int)], True, (0, 220, 255), 2)                 # GT cyan
            for p, _ in poff:
                cv2.polylines(c, [(p - off).astype(int)], True, (235, 70, 70), 2)             # CHM-off red
            for p, _ in pon:
                cv2.polylines(c, [(p - off).astype(int)], True, (60, 220, 60), 2)             # CHM-on green
            return c
        axl = fig.add_subplot(gs[row, 0]); axl.axis("off"); axl.imshow(crop(rgb))
        axl.set_title(f"RGB   IoU: CHM-off {i_off:.2f}  →  CHM-on {i_on:.2f}", fontsize=10, pad=2)
        axr = fig.add_subplot(gs[row, 1]); axr.axis("off"); axr.imshow(ov[y0:y1, x0:x1])
        axr.set_title("CHM overlay (same crop)", fontsize=10, pad=2)
    fig.text(0.5, 0.008, "cyan = GT log   ·   red = RGB-only (CHM off) prediction   ·   green = RGB+CHM (CHM on) prediction",
             ha="center", fontsize=9, color="#333")
    fig.savefig(OUT / f"{fname}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{fname}.pdf", bbox_inches="tight")
    print(f"[{title}] rendered {n} -> {OUT}/{fname}.png", flush=True)


if __name__ == "__main__":
    render(scan("ACC", "help"), "CHM helps on ACC: log recovered only with CHM", "chm_helps_acc", "CHM-on")
    render(scan("A", "hurt"), "CHM misguides on A: log lost when CHM is added", "chm_hurts_a", "CHM-on")
    print("=== CHM HELP/HURT DONE ===", flush=True)
