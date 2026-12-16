"""Create LabelMe masks from OBB prompts using SAM2 and the logness rule."""
from configs import paths
from data_preparation.annotation.prelabel import fresh_output, mask_shapes, prepare_prompts, prompt_boxes
from data_preparation.sam_masks.predictor import DEFAULT_MODEL, load_predictor
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# --- protocol constants (unchanged from the validated logness run) ---
PAD = 0.30
CLOSE_K = (25, 3)
MIN_PIX = 40
W_MAX = 55.0        # ~1.8 m at 3.35 cm/px: max plausible trunk width
L_MIN = 0.25        # below this for ALL candidates -> low_quality flag
CLIP_ALONG = 25     # px clip slack ALONG the log axis
CLIP_ACROSS = 4     # px clip slack ACROSS the log
N_VIZ = 8
DISP = 1100


def gpu_free_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        return max(int(x) for x in out.split())
    except Exception:
        return 0


def wait_for_gpu(min_free=5000, timeout=1800, poll=30, sustain=3):
    if not torch.cuda.is_available():
        print("[gpu] CUDA not available -> CPU"); return "cpu"
    t0 = time.time(); ok = 0
    while True:
        free = gpu_free_mb()
        if free >= min_free:
            ok += 1
            if ok >= sustain:
                print(f"[gpu] {free} MiB free -> cuda"); return "cuda"
        else:
            ok = 0
        if time.time() - t0 > timeout:
            print(f"[gpu] timeout; {free} MiB free -> CPU"); return "cpu"
        print(f"[gpu] {free} MiB free (streak {ok}) ...", flush=True); time.sleep(poll)


def logness(mask, box):
    """Tubularity of a candidate mask inside the prompt box (rotated frame)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0 - 12)
    x1, y1 = min(mask.shape[1] - 1, x1), min(mask.shape[0] - 1, y1 + 12)
    sub = (mask[y0:y1 + 1, x0:x1 + 1] > 0).astype(np.int8)
    sub = np.pad(sub, ((1, 1), (0, 0)))          # count edge-touching runs too
    w = sub.sum(0); pres = w > 0
    if pres.sum() < 5:
        return 0.0
    cov = float(pres.mean())
    wm, ws = float(w[pres].mean()), float(w[pres].std())
    cv_ = ws / (wm + 1e-6)
    runs = float((np.diff(sub, axis=0) == 1).sum(0)[pres].mean())
    plaus = min(1.0, W_MAX / wm)
    return float(np.sqrt(cov) * (1 - min(cv_, 1)) * (1 / max(runs, 1)) * plaus)


def masks_from_obb(predictor, image, obb, use_logness=True):
    """Rotation-normalized SAM2 + candidate selection. -> (polys, sam_score, L, low_quality).
    use_logness=True: pick the most log-shaped candidate; False: pick SAM's argmax-IoU candidate."""
    H, W = image.shape[:2]
    xs, ys = obb[:, 0], obb[:, 1]
    w = max(xs.max() - xs.min(), 1); h = max(ys.max() - ys.min(), 1)
    pad = int(PAD * max(w, h)) + 20
    x0 = max(int(xs.min()) - pad, 0); y0 = max(int(ys.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad, W); y1 = min(int(ys.max()) + pad, H)
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return [], 0, 0, True
    pts = (obb - np.array([x0, y0], np.float32)).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    center, (rw, rh), angle = rect
    if rw < rh:                      # force LONG side horizontal (logness + closing assume it)
        angle -= 90
    ch, cw = crop.shape[:2]
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot = cv2.warpAffine(crop, M, (cw, ch))
    pr = (M @ np.c_[pts, np.ones(4)].T).T
    box = np.array([pr[:, 0].min(), pr[:, 1].min(), pr[:, 0].max(), pr[:, 1].max()], np.float32)
    predictor.set_image(rot)
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    masks = np.asarray(masks).astype(np.uint8)

    Ls = [logness(m, box) for m in masks]
    if not use_logness:                                     # argmax(SAM-IoU) candidate, no log-ness
        k = int(np.argmax(scores)); low_q = False
    elif max(Ls) < L_MIN:
        k = int(np.argmax(scores)); low_q = True
    else:
        k = int(max(range(len(Ls)), key=lambda i: (Ls[i], scores[i]))); low_q = False
    best = masks[k]; sam_s, L_s = float(scores[k]), float(Ls[k])

    best = cv2.morphologyEx(best, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, CLOSE_K))
    xa0 = max(int(box[0]) - CLIP_ALONG, 0); xa1 = min(int(box[2]) + CLIP_ALONG, cw)
    ya0 = max(int(box[1]) - CLIP_ACROSS, 0); ya1 = min(int(box[3]) + CLIP_ACROSS, ch)
    clipm = np.zeros_like(best); clipm[ya0:ya1, xa0:xa1] = 1
    best = (best & clipm).astype(np.uint8)
    Minv = cv2.getRotationMatrix2D(center, -angle, 1.0)
    mb = cv2.warpAffine(best, Minv, (cw, ch), flags=cv2.INTER_NEAREST)

    obb_mask = np.zeros((ch, cw), np.uint8)
    cv2.fillPoly(obb_mask, [pts.astype(np.int32)], 1)
    if mb.sum() < MIN_PIX:
        return [], sam_s, L_s, True

    n_lab, lab = cv2.connectedComponents(mb)
    polys = []
    for kk in range(1, n_lab):
        comp = (lab == kk)
        if comp.sum() < MIN_PIX:
            continue
        if not (comp & (obb_mask > 0)).any():
            continue
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < MIN_PIX:
                continue
            ap = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True).reshape(-1, 2)
            if len(ap) >= 3:
                polys.append((ap + [x0, y0]).astype(float))
    return polys, sam_s, L_s, low_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-dir", default=f"{paths.TILES}/ACC/tiles")
    ap.add_argument("--out", default=str(paths.WORK / "sam_annotations"))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--include-boxes", action="store_true",
                    help="copy RGBs and keep reviewed boxes with grouped masks in a new LabelMe folder")
    ap.add_argument("--no-logness", action="store_true",
                    help="pick SAM's argmax-IoU candidate instead of the log-ness (tubular) candidate")
    args = ap.parse_args()

    out = Path(args.out)
    if args.include_boxes:
        try:
            out = fresh_output(out)
        except ValueError as exc:
            ap.error(str(exc))
    pngs = sorted(Path(args.tiles_dir).glob("*.png"))
    if args.limit:
        pngs = pngs[:args.limit]
    if not pngs:
        ap.error(f"No PNG tiles found under {args.tiles_dir}")
    if args.include_boxes:
        for png in pngs:
            if not png.with_suffix(".json").is_file():
                ap.error(f"Missing prompt JSON for {png.name}. Run prelabel first.")
    out.mkdir(parents=True, exist_ok=True)
    viz = out / "viz"
    if not args.include_boxes:
        viz.mkdir(exist_ok=True)
    predictor = None
    t0 = time.time(); total = 0; n_lowq = 0; rng = np.random.default_rng(0)
    for i, png in enumerate(pngs, 1):
        jp = png.with_suffix(".json")
        if not jp.exists():
            continue
        doc = json.loads(jp.read_text())
        prompts = prepare_prompts(doc) if args.include_boxes else prompt_boxes(doc)
        obbs = [np.asarray(s["points"], np.float32) for s in prompts]
        if obbs and predictor is None:
            device = wait_for_gpu() if args.device == "auto" else args.device
            predictor = load_predictor(device, args.model)
            print("[sam] ready on", device, flush=True)
        with Image.open(png) as rgb:
            img = np.array(rgb.convert("RGB"))
        H, W = img.shape[:2]
        stem = png.stem
        if args.include_boxes and (doc.get("imageWidth"), doc.get("imageHeight")) != (W, H):
            ap.error(f"Image dimensions do not match the prompts in {jp}")
        shapes = []; viz_polys = []
        for oi, o in enumerate(obbs):
            polys, s, L, lowq = masks_from_obb(predictor, img, o, use_logness=not args.no_logness)
            n_lowq += lowq
            if not polys and args.include_boxes:
                prompts[oi].setdefault("flags", {})["no_mask"] = True
            shapes.extend(mask_shapes((p.tolist() for p in polys), oi, s, L, lowq))
            if i <= N_VIZ and not args.include_boxes:
                viz_polys.extend(np.asarray(p, np.int32) for p in polys)
        if args.include_boxes:
            shutil.copyfile(png, out / png.name)
            doc["shapes"].extend(shapes)
        else:
            link = out / png.name
            if not link.exists():
                os.symlink(os.path.abspath(png), link)
            doc = {"version": "6.3.1", "flags": {}, "shapes": shapes}
        doc.update(imagePath=png.name, imageData=None, imageHeight=H, imageWidth=W)
        with (out / jp.name).open("x" if args.include_boxes else "w") as stream:
            json.dump(doc, stream, allow_nan=False)
        if i <= N_VIZ and viz_polys:
            ov = img.copy()
            for p in viz_polys:
                cv2.fillPoly(ov, [p], rng.integers(60, 255, 3).tolist())
            blend = cv2.addWeighted(ov, 0.5, img, 0.5, 0)
            for o in obbs:
                cv2.polylines(blend, [o.astype(np.int32)], True, (0, 255, 255), 2)
            s_ = DISP / max(H, W)
            cv2.imwrite(str(viz / (stem + ".jpg")),
                        cv2.resize(blend, (int(W * s_), int(H * s_)))[:, :, ::-1])
        total += len(shapes)
        print(f"[{i}/{len(pngs)}] {stem}: {len(obbs)} OBB -> {len(shapes)} polys "
              f"({total} total, {n_lowq} low-quality, {time.time()-t0:.0f}s)", flush=True)
    print(f"DONE {total} polygons ({n_lowq} low-quality OBBs) -> {out}", flush=True)


if __name__ == "__main__":
    main()
