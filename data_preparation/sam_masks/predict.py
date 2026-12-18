"""Generate SAM2-from-obb_ref masks on the test sites' 1024-pixel tiles, two variants:
  argmax  = keep SAM's argmax-IoU candidate
  logness = pick the most tubular candidate (tie-break SAM score), the log-ness rule
Saves {stem: [(mask_bool(1024,1024), score)...]} pkl per (flight, variant) for the recovery metric.
    python3 bench.py sam-predict B,ACC,deadtree_all
"""
from configs import paths
import sys, json, glob, pickle
from pathlib import Path
import numpy as np, cv2, torch
from data_preparation.sam_masks.annotations import (logness, PAD, CLOSE_K, MIN_PIX, L_MIN, CLIP_ALONG, CLIP_ACROSS)
from data_preparation.sam_masks.predictor import load_predictor

OUT = paths.WORK / "sam_preds"; OUT.mkdir(exist_ok=True)
FLIGHTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["B", "ACC", "deadtree_all"]
if not set(FLIGHTS) <= {"A", "B", "ACC", "deadtree_all"}:
    raise SystemExit("Use A for Woodfin training and validation, or B, ACC and deadtree_all for testing.")
predictor = load_predictor("cuda")


def masks_from_obb(image, obb, use_logness):
    H, W = image.shape[:2]
    xs, ys = obb[:, 0], obb[:, 1]
    w = max(xs.max() - xs.min(), 1); h = max(ys.max() - ys.min(), 1)
    pad = int(PAD * max(w, h)) + 20
    x0 = max(int(xs.min()) - pad, 0); y0 = max(int(ys.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad, W); y1 = min(int(ys.max()) + pad, H)
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return [], 0.0
    pts = (obb - np.array([x0, y0], np.float32)).astype(np.float32)
    center, (rw, rh), angle = cv2.minAreaRect(pts)
    if rw < rh:
        angle -= 90
    ch, cw = crop.shape[:2]
    Mrot = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot = cv2.warpAffine(crop, Mrot, (cw, ch))
    pr = (Mrot @ np.c_[pts, np.ones(4)].T).T
    box = np.array([pr[:, 0].min(), pr[:, 1].min(), pr[:, 0].max(), pr[:, 1].max()], np.float32)
    predictor.set_image(rot)
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    masks = np.asarray(masks).astype(np.uint8)
    if use_logness:
        Ls = [logness(m, box) for m in masks]
        k = int(np.argmax(scores)) if max(Ls) < L_MIN else int(max(range(len(Ls)), key=lambda i: (Ls[i], scores[i])))
    else:
        k = int(np.argmax(scores))
    best = masks[k]; sam_s = float(scores[k])
    best = cv2.morphologyEx(best, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, CLOSE_K))
    xa0 = max(int(box[0]) - CLIP_ALONG, 0); xa1 = min(int(box[2]) + CLIP_ALONG, cw)
    ya0 = max(int(box[1]) - CLIP_ACROSS, 0); ya1 = min(int(box[3]) + CLIP_ACROSS, ch)
    clipm = np.zeros_like(best); clipm[ya0:ya1, xa0:xa1] = 1
    best = (best & clipm).astype(np.uint8)
    mb = cv2.warpAffine(best, cv2.getRotationMatrix2D(center, -angle, 1.0), (cw, ch), flags=cv2.INTER_NEAREST)
    if mb.sum() < MIN_PIX:
        return [], sam_s
    full = np.zeros((H, W), np.uint8); full[y0:y1, x0:x1] = mb
    return [full.astype(bool)], sam_s


def read_obbs(jp):
    d = json.load(open(jp))
    return [np.array(s["points"], np.float32) for s in d.get("shapes", [])
            if s.get("label") == "obb_ref" and len(s.get("points", [])) == 4]


for fl in FLIGHTS:
    tiles = paths.site_dir(fl) / "tiles"
    for use_logness in (False, True):
        var = "logness" if use_logness else "argmax"
        out = {}
        for jp in sorted(glob.glob(f"{tiles}/*.json")):
            stem = Path(jp).stem
            img = cv2.cvtColor(cv2.imread(f"{tiles}/{stem}.png"), cv2.COLOR_BGR2RGB)
            insts = []
            for obb in read_obbs(jp):
                ms, sc = masks_from_obb(img, obb, use_logness)
                for m in ms:
                    insts.append((m, sc))
            out[stem] = insts
        pickle.dump(out, open(OUT / f"sam_{fl}_{var}.pkl", "wb"))
        n = sum(len(v) for v in out.values())
        print(f"[sam {fl} {var}] {len(out)} tiles, {n} masks -> sam_{fl}_{var}.pkl", flush=True)
print("=== SAM GEN DONE ===", flush=True)
