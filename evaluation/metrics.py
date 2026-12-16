"""Top-level CWD log-detection evaluation -- the converged metric spec, model-agnostic.

Report blocks (all independent):
  * Detection  : AP50, AP50:95, P, R, F1  -- computed with BOTH true rotated-IoU ("normal")
                 and ProbIoU (the YOLO Gaussian IoU), greedy confidence-ranked matching.
  * Instance   : P_inst, R_inst, F_inst    -- Hungarian correspondence on cost 1 - F_line.
  * Centerline : mean P_line, R_line, F_line over Hungarian-matched pairs (tolerance-based,
                 centerline source = "obb" or "mask").
  * Orientation: mean S_theta = cos^2(dtheta) over the same matched pairs (reported separately,
                 never folded into F_line).
  * Mask       : mean mask IoU / Dice over matched pairs (only if masks are supplied).

Interchange format -- `images` is {stem: {"preds": [inst,...], "gts": [inst,...]}}, where each
instance is a dict with any of {"xywhr":(5,), "poly":(4,2), "mask":(H,W)bool} and preds also
carry "score". Missing poly/xywhr are derived. See eval/io.py for loaders/adapters.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import geometry as G
from .probiou import batch_probiou, rotated_iou_matrix

IOUV = np.round(np.arange(0.25, 0.96, 0.05), 2)     # 0.25, 0.30, ..., 0.95 (15 thresholds)
I50 = 5                                              # index of IoU 0.50 (indices 0..5 = 0.25..0.50)


# --------------------------------------------------------------------------- normalization
def normalize(inst):
    """Fill poly<->xywhr so downstream code can assume both exist."""
    if inst.get("xywhr") is None and inst.get("poly") is not None:
        inst["xywhr"] = G.poly_to_xywhr(np.asarray(inst["poly"], np.float64))
    if inst.get("poly") is None and inst.get("xywhr") is not None:
        inst["poly"] = G.xywhr_to_poly(np.asarray(inst["xywhr"], np.float64))
    return inst


def _centerline(inst, source):
    """Centerline for an instance. source='mask' uses the mask (fallback to OBB if absent)."""
    if source == "mask" and inst.get("mask") is not None:
        cl = G.centerline_from_mask(inst["mask"])
        if cl is not None:
            return cl
    return G.centerline_from_obb(inst["xywhr"])


# --------------------------------------------------------------------------- detection (AP/P/R/F1)
def _voc_ap(rec, prec):
    """101-point interpolated AP."""
    if len(rec) == 0:
        return 0.0
    return float(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0.0
                          for t in np.linspace(0, 1, 101)]))


def _greedy_tp(iou, scores, thr):
    """VOC/DOTA/MMRotate rotated-IoU matching -> bool TP per prediction.

    Each prediction, in descending confidence, is assigned to its GLOBAL maximum-IoU GT
    (computed ignoring match state). It is a true positive iff that GT is >= thr AND not already
    claimed by a higher-scoring prediction; otherwise it is a false positive -- it does NOT fall
    back to a second-best GT. This matches ai4rs/mmrotate `eval_map` (ious_argmax + gt_covered)
    and the DOTA devkit, so our standard AP is directly comparable to the rotated-detection
    baselines. (COCO would fall back to the next unmatched GT; we deliberately do not, for
    ecosystem consistency. The centerline block's Hungarian correspondence is separate and
    unaffected.)
    """
    tp = np.zeros(len(scores), bool)
    if iou.shape[1] == 0:
        return tp
    taken = np.zeros(iou.shape[1], bool)
    for pi in np.argsort(-scores):
        j = int(np.argmax(iou[pi]))            # global argmax, independent of match state
        if iou[pi, j] >= thr and not taken[j]:
            taken[j] = True
            tp[pi] = True
    return tp


def detection_block(images, iou_kind, operating_point=None):
    """AP50, AP50:95, P, R, F1 over all images for iou_kind in {'iou','probiou'}."""
    all_scores, tp_thr, n_gt_total = [], [], 0
    for rec in images.values():
        preds, gts = rec["preds"], rec["gts"]
        n_gt_total += len(gts)
        if not preds:
            continue
        scores = np.array([p["score"] for p in preds], float)
        if gts:
            if iou_kind == "probiou":
                iou = batch_probiou(np.stack([p["xywhr"] for p in preds]),
                                    np.stack([g["xywhr"] for g in gts]))
            else:
                iou = rotated_iou_matrix([p["poly"] for p in preds], [g["poly"] for g in gts])
        else:
            iou = np.zeros((len(preds), 0))
        all_scores.append(scores)
        tp_thr.append(np.stack([_greedy_tp(iou, scores, t) for t in IOUV], 1))  # (Npred, nThr)

    if not all_scores or n_gt_total == 0:
        # no GT anywhere (or no preds): AP/P/R/F1 undefined -> 0, but report the true pred count
        n_pred_total = int(sum(len(s) for s in all_scores))
        return dict(AP25=0.0, AP25_50=0.0, AP50=0.0, AP50_95=0.0, P=0.0, R=0.0, F1=0.0,
                    n_pred=n_pred_total, n_gt=n_gt_total)
    scores = np.concatenate(all_scores)
    tp_thr = np.concatenate(tp_thr, 0)                     # (Ntot, nThr)
    order = np.argsort(-scores)
    tp_thr = tp_thr[order]

    ap = []
    for k in range(len(IOUV)):
        tp = np.cumsum(tp_thr[:, k]); fp = np.cumsum(~tp_thr[:, k])
        rec = tp / max(n_gt_total, 1); prec = tp / np.maximum(tp + fp, 1e-9)
        ap.append(_voc_ap(rec, prec))
    ap = np.array(ap)                                      # ap[0]=@0.25 ... ap[I50]=@0.50 ...

    # P/R/F1 at IoU 0.5, a fixed threshold for new scores, or best F1 for archived evaluations
    tp = np.cumsum(tp_thr[:, I50]); fp = np.cumsum(~tp_thr[:, I50])
    rec = tp / max(n_gt_total, 1); prec = tp / np.maximum(tp + fp, 1e-9)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    bi = (int(f1.argmax()) if operating_point is None else
          int(np.count_nonzero(scores >= operating_point)) - 1)
    return dict(AP25=float(ap[0]), AP25_50=float(ap[:I50 + 1].mean()),
                AP50=float(ap[I50]), AP50_95=float(ap[I50:].mean()),
                P=float(prec[bi]) if bi >= 0 else 0.0,
                R=float(rec[bi]) if bi >= 0 else 0.0,
                F1=float(f1[bi]) if bi >= 0 else 0.0,
                n_pred=int(len(scores)), n_gt=int(n_gt_total))


def select_conf(images, iou_kind="iou", thr=0.5):
    """Confidence that maximizes F1 at IoU=thr on `images` (e.g. a validation set).

    Used to pick each model's operating point on VALIDATION and freeze it for the test-set
    instance/centerline block, so P_inst/R_inst/F_inst are not read at an arbitrary threshold
    and are not tuned on test. Returns the confidence value at the best-F1 point (keep preds
    with score >= this). Falls back to 0.25 if there is nothing to select on.
    """
    for rec in images.values():
        rec["preds"] = [normalize(p) for p in rec["preds"]]
        rec["gts"] = [normalize(g) for g in rec["gts"]]
    all_scores, tps, n_gt = [], [], 0
    for rec in images.values():
        preds, gts = rec["preds"], rec["gts"]
        n_gt += len(gts)
        if not preds:
            continue
        scores = np.array([p["score"] for p in preds], float)
        if gts:
            if iou_kind == "probiou":
                iou = batch_probiou(np.stack([p["xywhr"] for p in preds]),
                                    np.stack([g["xywhr"] for g in gts]))
            else:
                iou = rotated_iou_matrix([p["poly"] for p in preds], [g["poly"] for g in gts])
        else:
            iou = np.zeros((len(preds), 0))
        all_scores.append(scores)
        tps.append(_greedy_tp(iou, scores, thr))
    if not all_scores or n_gt == 0:
        return 0.25
    scores = np.concatenate(all_scores); tp = np.concatenate(tps)
    order = np.argsort(-scores); scores = scores[order]; tp = tp[order]
    ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
    rec = ctp / max(n_gt, 1); prec = ctp / np.maximum(ctp + cfp, 1e-9)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    # A threshold retains every prediction tied at the cutoff.
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    return float(scores[ends[np.argmax(f1[ends])]])


# --------------------------------------------------------------------------- instance / centerline / orientation
def correspondence_block(images, source, tau_min, eta_match, conf_thres, gamma, want_mask):
    """Per-image Hungarian correspondence on cost 1 - F_line, then aggregate.

    Aggregation:
      * instance P_inst/R_inst/F_inst are MICRO-averaged (pooled N_match/N_pred/N_gt over images);
      * centerline P/R/F_line and S_theta are MACRO-averaged over matched instances (each matched
        log contributes equally).

    The eta_match threshold is enforced *inside* the assignment (sub-threshold pairs are made
    prohibitively expensive) so the optimizer maximizes the NUMBER of valid (>=eta) matches and
    only then the total F -- rejecting pairs after a plain Hungarian run would discard valid
    matches that a different one-to-one assignment could have kept.
    """
    BIG = 1e6
    N_pred = N_gt = N_match = 0
    Ps, Rs, Fs, Sth, Miou, Mdice = [], [], [], [], [], []
    for rec in images.values():
        preds = [p for p in rec["preds"] if p.get("score", 1.0) >= conf_thres]
        gts = rec["gts"]
        N_pred += len(preds); N_gt += len(gts)
        if not preds or not gts:
            continue
        pcl = [_centerline(p, source) for p in preds]
        gcl = [_centerline(g, source) for g in gts]
        F = np.zeros((len(preds), len(gts)))
        PR = {}
        for i in range(len(preds)):
            for j in range(len(gts)):
                p, r, f = G.line_prf(pcl[i], gcl[j], tau_min)
                F[i, j] = f; PR[(i, j)] = (p, r, f)
        cost = np.where(F >= eta_match, 1.0 - F, BIG)      # forbid sub-threshold pairs in-matching
        ri, cj = linear_sum_assignment(cost)               # max # valid matches, then max total F
        for i, j in zip(ri, cj):
            if cost[i, j] >= BIG:                            # a forced sub-threshold assignment -> not a match
                continue
            N_match += 1
            p, r, f = PR[(i, j)]
            Ps.append(p); Rs.append(r); Fs.append(f)
            Sth.append(G.orientation_score(pcl[i]["theta"], gcl[j]["theta"], gamma))
            if want_mask and preds[i].get("mask") is not None and gts[j].get("mask") is not None:
                a = np.asarray(preds[i]["mask"], bool); b = np.asarray(gts[j]["mask"], bool)
                inter = np.logical_and(a, b).sum(); uni = np.logical_or(a, b).sum()
                Miou.append(inter / uni if uni else 0.0)
                Mdice.append(2 * inter / (a.sum() + b.sum()) if (a.sum() + b.sum()) else 0.0)

    P_inst = N_match / N_pred if N_pred else 0.0
    R_inst = N_match / N_gt if N_gt else 0.0
    F_inst = 2 * P_inst * R_inst / (P_inst + R_inst) if (P_inst + R_inst) else 0.0
    out = dict(
        source=source, n_pred=N_pred, n_gt=N_gt, n_match=N_match,
        P_inst=P_inst, R_inst=R_inst, F_inst=F_inst,
        P_line=float(np.mean(Ps)) if Ps else 0.0,
        R_line=float(np.mean(Rs)) if Rs else 0.0,
        F_line=float(np.mean(Fs)) if Fs else 0.0,
        S_theta=float(np.mean(Sth)) if Sth else 0.0,
    )
    if want_mask:
        out["mask_IoU"] = float(np.mean(Miou)) if Miou else None
        out["mask_Dice"] = float(np.mean(Mdice)) if Mdice else None
    return out


# --------------------------------------------------------------------------- driver
def evaluate(images, centerline_source="obb", tau_min=4.0, eta_match=0.5,
             conf_thres=0.25, gamma=2, mask_metrics=False, legacy_best_f1=False):
    """Full evaluation. centerline_source in {'obb','mask','both'}. Returns a nested dict."""
    for rec in images.values():
        rec["preds"] = [normalize(p) for p in rec["preds"]]
        rec["gts"] = [normalize(g) for g in rec["gts"]]

    threshold = None if legacy_best_f1 else conf_thres
    res = {"detection": {"iou": detection_block(images, "iou", threshold),
                         "probiou": detection_block(images, "probiou", threshold)},
           "params": dict(legacy_best_f1=legacy_best_f1, tau_min=tau_min, eta_match=eta_match, conf_thres=conf_thres, gamma=gamma)}
    sources = ["obb", "mask"] if centerline_source == "both" else [centerline_source]
    res["correspondence"] = {
        s: correspondence_block(images, s, tau_min, eta_match, conf_thres, gamma,
                                want_mask=(mask_metrics and s == "mask"))
        for s in sources
    }
    return res


# --------------------------------------------------------------------------- reporting
def format_report(res):
    L = []
    L.append("── Detection ────────────────────────────────────────────────────")
    L.append(f"{'IoU type':22}{'AP25':>9}{'AP25:50':>9}{'AP50':>9}{'AP50:95':>9}{'P':>8}{'R':>8}{'F1':>8}")
    for k, lbl in (("iou", "true-IoU (headline)"), ("probiou", "ProbIoU (supplementary)")):
        d = res["detection"][k]
        L.append(f"{lbl:22}{d['AP25']:9.4f}{d['AP25_50']:9.4f}{d['AP50']:9.4f}{d['AP50_95']:9.4f}"
                 f"{d['P']:8.3f}{d['R']:8.3f}{d['F1']:8.3f}")
    d = res["detection"]["iou"]
    L.append(f"(n_pred(AP curve, all conf)={d['n_pred']}  n_gt={d['n_gt']})")
    p = res["params"]
    L.append("")
    L.append(f"── Instance + centerline geometry  (Hungarian on 1-F_line; "
             f"conf>={p['conf_thres']}, eta_match={p['eta_match']}, tau_min={p['tau_min']}) ──")
    L.append(f"{'source':8}{'P_inst':>8}{'R_inst':>8}{'F_inst':>8}{'P_line':>8}{'R_line':>8}"
             f"{'F_line':>8}{'S_theta':>9}{'nMatch':>8}")
    for s, c in res["correspondence"].items():
        L.append(f"{c['source']:8}{c['P_inst']:8.3f}{c['R_inst']:8.3f}{c['F_inst']:8.3f}"
                 f"{c['P_line']:8.3f}{c['R_line']:8.3f}{c['F_line']:8.3f}{c['S_theta']:9.3f}{c['n_match']:8d}")
        if c.get("mask_IoU") is not None:
            L.append(f"         mask IoU {c['mask_IoU']:.3f}   mask Dice {c['mask_Dice']:.3f}")
    return "\n".join(L)
