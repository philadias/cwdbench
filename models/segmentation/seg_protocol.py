"""Shared unified segmentation protocol (same evaluator for every seg model).
Inputs per flight: preds {stem:[(mask_bool, score)]} (predicted at conf 0.001), GT masks + GT OBBs.

Group 1 - Mask AP25 / AP50 / AP50:95   (mask-IoU AP, greedy by score; mask_recovery.mask_ap)
Group 2 - OBB-conditioned recovery      (mask_recovery.score_logs with B_i = GT OBB):
          c* = argmax_c F_box(c) on Woodfin A validation, frozen, then P_box/R_box/F_box at c* per flight.
Reports the six numbers: AP25, AP50, AP50:95, P_box, R_box, F_box  (F_box IS Dice).
"""
import numpy as np
from models.segmentation.mask_recovery import MaskAP, score_logs

IOUS = [0.25] + [round(0.5 + 0.05 * i, 2) for i in range(10)]
GRID = [round(c, 3) for c in np.arange(0.05, 0.701, 0.025)]


def obbs_of(gt):
    return {st: [o["poly"] for o in d["obb"]] for st, d in gt.items()}


def _precompute_logs(gt, preds_full, obbs):
    """Per GT log, cache (Gc, box-mask bm, [(clip_in_crop, score)], gA) ONCE so the c* sweep is just
    cheap unions per threshold (mirrors mask_recovery.score_logs box selection exactly)."""
    import cv2
    from models.segmentation.mask_recovery import _best_obb, _oriented_box
    cache = []
    for stem, d in gt.items():
        preds = preds_full.get(stem, [])
        polys = obbs.get(stem, []) if obbs else []
        shape = d["cwd"][0]["mask"].shape if d["cwd"] else (1024, 1024)
        rasters = []
        for p in polys:
            r = np.zeros(shape, np.uint8); cv2.fillPoly(r, [np.asarray(p).round().astype(np.int32)], 1); rasters.append(r > 0)
        for inst in d["cwd"]:
            G = inst["mask"]
            box = _best_obb(G, rasters, polys) if rasters else None
            box = np.asarray(box, np.float64) if box is not None else _oriented_box(G)
            if box is None:
                continue
            x0, y0 = np.floor(box.min(0)).astype(int); x1, y1 = np.ceil(box.max(0)).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, G.shape[1]), min(y1, G.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            Gc = G[y0:y1, x0:x1]
            bm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(bm, [(box - [x0, y0]).round().astype(np.int32)], 1); bm = bm > 0
            clips = []
            for pm, sc in preds:
                cl = pm[y0:y1, x0:x1] & bm
                if cl.any():
                    clips.append((cl, sc))
            cache.append((Gc.copy(), int(Gc.sum()), clips))
    return cache


def pick_cstar(gt_val, preds_val, obbs_val, grid=GRID):
    return _select_threshold(_precompute_logs(gt_val, preds_val, obbs_val), grid)


def validation_threshold(tiles):
    """Select the same threshold as pick_cstar while decoding one tile at a time."""
    cache = []
    for stem, labels, predictions in tiles:
        gt = {stem: labels}
        cache.extend(_precompute_logs(gt, {stem: predictions}, obbs_of(gt)))
    return _select_threshold(cache, GRID)[0]


def _select_threshold(cache, grid):
    fs = []
    for c in grid:
        Fs = []
        for Gc, gA, clips in cache:
            U = None
            for cl, sc in clips:
                if sc >= c:
                    U = cl if U is None else (U | cl)
            if U is None:
                Fs.append(0.0); continue
            inter = int((U & Gc).sum()); uA = int(U.sum())
            Fs.append(2 * inter / (uA + gA) if (uA + gA) else 0.0)
        fs.append((c, float(np.mean(Fs)) if Fs else 0.0))
    return max(fs, key=lambda x: x[1])[0], fs


def six_metrics(gt, preds_full, cstar):
    return score_tiles(((st, labels, preds_full.get(st, [])) for st, labels in gt.items()), cstar)


def score_tiles(tiles, cstar):
    """Use the same protocol for model outputs and saved instance masks."""
    ap = MaskAP(IOUS)
    recs = []
    for stem, labels, predictions in tiles:
        ranked = sorted(predictions, key=lambda pair: -pair[1])[:150]
        ap.add(ranked, [item["mask"] for item in labels["cwd"]])
        keep = [(mask, score) for mask, score in predictions if score >= cstar]
        gt = {stem: labels}
        recs.extend(score_logs(gt, {stem: keep}, obbs_of(gt)))
    if not recs:
        raise ValueError("No usable labeled masks found. Check the site and annotations.")
    aps = ap.compute()
    P = np.mean([r["P"] for r in recs]); R = np.mean([r["R"] for r in recs]); F = np.mean([r["F"] for r in recs])
    I = np.mean([r["IoU"] for r in recs])
    return dict(mAP25=float(aps[0.25]), mAP50=float(aps[0.5]), mAP50_95=float(np.mean([aps[t] for t in IOUS[1:]])),
                P_box=float(P), R_box=float(R), F_box=float(F), IoU_box=float(I), cstar=float(cstar), n=len(recs))
