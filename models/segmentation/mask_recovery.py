"""Mask AP and OBB-conditioned mask recovery."""
import numpy as np
import cv2


def _oriented_box(G):
    """oriented min-area box (4x2, float) of the GT mask's pixels, or None."""
    ys, xs = np.where(G)
    if len(xs) < 3:
        return None
    return cv2.boxPoints(cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32)))


def _mbox(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max(), ys.max(), int(m.sum())


def mask_ap(preds_by_stem, gt_by_stem, iou_thrs):
    """COCO-style all-point mask AP (mask-IoU, greedy by score) at each IoU in iou_thrs.
    preds: {stem:[(mask_bool,score)]}; gt: {stem:[mask_bool]}. Bbox pre-filter for speed."""
    n_gt = sum(len(v) for v in gt_by_stem.values())
    # per tile: pred (mask,score,bbox), gt (mask,bbox)
    prep = {}
    for st in preds_by_stem:
        gts = [(g, _mbox(g)) for g in gt_by_stem.get(st, [])]
        gts = [(g, b) for g, b in gts if b is not None]
        prs = sorted([(m, s, _mbox(m)) for m, s in preds_by_stem[st]], key=lambda x: -x[1])
        prs = [(m, s, b) for m, s, b in prs if b is not None]
        prep[st] = (prs, gts)
    aps = {}
    for t in iou_thrs:
        rec_rows = []
        for st, (prs, gts) in prep.items():
            used = set()
            gm = [g for g, _ in gts]; gb = [b for _, b in gts]
            for m, s, (px0, py0, px1, py1, pa) in prs:
                best, bi = 0.0, -1
                for gi in range(len(gm)):
                    if gi in used:
                        continue
                    gx0, gy0, gx1, gy1, ga = gb[gi]
                    if px1 < gx0 or gx1 < px0 or py1 < gy0 or gy1 < py0:
                        continue                                  # bbox disjoint -> IoU 0
                    inter = (m & gm[gi]).sum()
                    iou = inter / (pa + ga - inter) if (pa + ga - inter) else 0.0
                    if iou > best:
                        best, bi = iou, gi
                tp = best >= t
                if tp:
                    used.add(bi)
                rec_rows.append((s, 1 if tp else 0))
        rec_rows.sort(key=lambda x: -x[0])
        tp = np.array([r[1] for r in rec_rows]); fp = 1 - tp
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        recall = tpc / max(n_gt, 1); prec = tpc / np.maximum(tpc + fpc, 1e-9)
        mrec = np.concatenate([[0], recall, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps[t] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return aps


def _best_obb(G, obb_rasters, obb_polys):
    """Pair a GT mask G to its GT OBB: the obb_ref poly whose raster overlaps G most (IoU)."""
    best, bp = 0.0, None
    for r, poly in zip(obb_rasters, obb_polys):
        inter = int((G & r).sum())
        if inter == 0:
            continue
        iou = inter / (int(G.sum()) + int(r.sum()) - inter)
        if iou > best:
            best, bp = iou, poly
    return bp


def score_logs(gt, preds_by_stem, obbs_by_stem=None):
    """gt: {stem:{'cwd':[{'mask'}...]}}; preds_by_stem: {stem:[(mask_bool, score)...]}.
    B_i (the evaluation region for log i) = the paired GT OBB from obbs_by_stem[stem] (list of 4x2
    polys) when given, else the GT mask's own oriented min-area box. Returns one dict per GT log."""
    recs = []
    for stem, d in gt.items():
        preds = preds_by_stem.get(stem, [])
        obb_polys = obbs_by_stem.get(stem, []) if obbs_by_stem else []
        obb_rasters = []
        for p in obb_polys:                                # pre-rasterize this tile's OBBs once
            H, W = d["cwd"][0]["mask"].shape if d["cwd"] else (1024, 1024)
            r = np.zeros((H, W), np.uint8); cv2.fillPoly(r, [np.asarray(p).round().astype(np.int32)], 1)
            obb_rasters.append(r > 0)
        for inst in d["cwd"]:
            G = inst["mask"]
            box = _best_obb(G, obb_rasters, obb_polys) if obb_rasters else None
            if box is None:
                box = _oriented_box(G)
            else:
                box = np.asarray(box, np.float64)
            if box is None:
                continue
            x0, y0 = np.floor(box.min(0)).astype(int); x1, y1 = np.ceil(box.max(0)).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, G.shape[1]), min(y1, G.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            Gc = G[y0:y1, x0:x1]
            bm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(bm, [(box - [x0, y0]).round().astype(np.int32)], 1)
            bm = bm > 0                                   # B_i restricted to the crop
            U = np.zeros_like(bm); nf = 0
            for pm, _sc in preds:
                clip = pm[y0:y1, x0:x1] & bm
                if clip.any():
                    U |= clip; nf += 1
            inter = int((U & Gc).sum()); gA = int(Gc.sum()); uA = int(U.sum())
            union = uA + gA - inter
            R = inter / gA if gA else 0.0
            P = inter / uA if uA else 0.0
            F = 2 * inter / (uA + gA) if (uA + gA) else 0.0   # Dice
            IoU = inter / union if union else 0.0             # Jaccard
            L, W = cv2.minAreaRect(box.astype(np.float32))[1]
            recs.append(dict(stem=stem, P=P, R=R, F=F, Dice=F, IoU=IoU, n_frags=nf,
                             gt_area=gA, len_px=max(L, W), asp=(max(L, W) / max(min(L, W), 1e-3))))
    return recs
