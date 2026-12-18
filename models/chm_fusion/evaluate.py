"""Evaluate both CHM and RGB-only modes on all usable Site B and ACC tiles."""
from configs import paths
import sys, glob, json
from pathlib import Path
import numpy as np, cv2, torch

import native_overlay  # noqa
import __main__ as _m; _m.GatedOverlayOBBModel = native_overlay.GatedOverlayOBBModel
from ultralytics.utils.nms import non_max_suppression
from evaluation import io as EIO, metrics as M

import os
CKPT, SEED = sys.argv[1], sys.argv[2]
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
from data_preparation.dataset import split
gt_test = EIO.load_gt("B", want_cwd=False)
CLEAN = sorted(gt_test)
gt_acc = EIO.load_gt("ACC", want_cwd=False); acc_stems = sorted(gt_acc)
gt_val = EIO.load_gt("A", want_cwd=False)
val_stems = [f.stem for f, _, _ in split()["val"]]

model = torch.load(CKPT, map_location="cpu", weights_only=False)["model"].float().to(dev).eval()


def six(rgb_png, ov_png):
    rgb = cv2.cvtColor(cv2.imread(rgb_png), cv2.COLOR_BGR2RGB)
    ov = cv2.cvtColor(cv2.imread(ov_png), cv2.COLOR_BGR2RGB) if Path(ov_png).exists() else np.full_like(rgb, 114)
    if ov.shape[:2] != rgb.shape[:2]:
        ov = cv2.resize(ov, (rgb.shape[1], rgb.shape[0]))
    return np.dstack([rgb, ov]).astype(np.float32) / 255.0


def xywhr2poly(b):
    x, y, w, h, r = [float(v) for v in b]; c, s = np.cos(r), np.sin(r)
    p = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]])
    return p @ np.array([[c, -s], [s, c]]).T + [x, y]


@torch.no_grad()
def predict(stems, tiles, ovdir, use_ov, conf=0.001):
    model.chm_off = not use_ov
    # early fusion has no chm_off branch; RGB-only = feed a BLANK overlay (six fills 114 for a missing path)
    blank = (not use_ov) and os.environ.get("BLANK_RGBONLY")
    out = {}
    for st in stems:
        ovp = "/__blank_overlay__.png" if blank else f"{ovdir}/{st}.png"
        t = torch.from_numpy(six(f"{tiles}/{st}.png", ovp).transpose(2, 0, 1)).unsqueeze(0).to(dev)
        raw = model(t)
        det = non_max_suppression(raw[0] if isinstance(raw, (tuple, list)) else raw, conf, 0.7, nc=1, rotated=True)[0].cpu().numpy()
        out[st] = ([{"poly": xywhr2poly(b), "score": float(s)}
                    for b, s in zip(np.concatenate([det[:, :4], det[:, -1:]], 1), det[:, 4])] if len(det) else [])
    return out


B_OV = os.environ.get("B_OV", paths.site_dir("B") / "chm_overlays")            # overlay dir overrides (dsmdtm eval)
ACC_OV = os.environ.get("ACC_OV", paths.site_dir("ACC") / "chm_overlays_pc")
A_OV = os.environ.get("A_OV", paths.site_dir("A") / "chm_overlays_pc")


def cstar(use_ov):
    vp = predict(val_stems, paths.site_dir("A") / "tiles", A_OV, use_ov)
    return M.select_conf({st: {"preds": vp.get(st, []), "gts": gt_val[st]["obb"]} for st in val_stems}, iou_kind="iou", thr=0.5)


def ap(preds, stems, gt, cs):
    res = M.evaluate({st: {"preds": preds.get(st, []), "gts": gt[st]["obb"]} for st in stems},
                     centerline_source="obb", conf_thres=cs)
    d = res["detection"]["iou"]; c = res["correspondence"]["obb"]
    return d["AP25"], d["AP50"], d["AP50_95"], c["F_inst"], c.get("P_inst", 0.0), c.get("R_inst", 0.0)


for use_ov in (True, False):
    cs = cstar(use_ov); tag = "RGB+overlay" if use_ov else "RGB-only   "
    pa = predict(CLEAN, paths.site_dir("B") / "tiles", B_OV, use_ov)
    a25, a50, a5095, fi, pi, ri = ap(pa, CLEAN, gt_test, cs)
    print(f"RESULT seed={SEED} {tag} B     AP25 {a25:.4f} AP50 {a50:.4f} AP50:95 {a5095:.4f} F_inst {fi:.4f} P_inst {pi:.4f} R_inst {ri:.4f}", flush=True)
    pc = predict(acc_stems, paths.site_dir("ACC") / "tiles", ACC_OV, use_ov)
    a25, a50, a5095, fi, pi, ri = ap(pc, acc_stems, gt_acc, cs)
    print(f"RESULT seed={SEED} {tag} ACC   AP25 {a25:.4f} AP50 {a50:.4f} AP50:95 {a5095:.4f} F_inst {fi:.4f} P_inst {pi:.4f} R_inst {ri:.4f}", flush=True)
