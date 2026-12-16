"""Centerline geometry for the log-detection metrics.

A centerline is stored as a dict:
    {"pts": (K,2) float ordered polyline, "W": width px, "theta": orientation rad in [0,pi), "L": length px}
For an OBB the polyline is just the two long-axis endpoints (K=2); for a mask it is the
skeleton pixels ordered along their principal (PCA) axis and resampled (K>=2). This is a good
approximation for straight-to-gently-curved logs; it is NOT a true geodesic skeleton path, so a
strongly curved or branched skeleton can be collapsed or reordered. A proper longest-geodesic
extraction (skeleton graph -> spur pruning -> endpoint-to-endpoint path) is left as future work;
it would only affect the mask-centerline variant, not the OBB one.

Distances are point-to-*polyline* (shortest distance to the whole opposite centerline, not to
a particular sample) -- exactly the spec. Width is used ONLY to set the matching tolerance tau,
never multiplied into the centerline score.
"""
import cv2
import numpy as np

STEP = 3.0        # arc-length sample spacing (px)
MAXN = 512        # safety cap; a full-diagonal ~1448 px log needs ~483 samples at 3-px spacing


# --------------------------------------------------------------------------- OBB <-> poly
def poly_to_xywhr(poly):
    """(4,2) corner polygon -> (5,) xywhr, angle radians (cv2.minAreaRect convention)."""
    (cx, cy), (w, h), deg = cv2.minAreaRect(np.asarray(poly, np.float32))
    return np.array([cx, cy, w, h, np.radians(deg)], np.float64)


def xywhr_to_poly(b):
    """(5,) xywhr -> (4,2) corner polygon (exact inverse of poly_to_xywhr)."""
    cx, cy, w, h, r = [float(v) for v in b]
    return cv2.boxPoints(((cx, cy), (w, h), np.degrees(r))).astype(np.float64)


# --------------------------------------------------------------------------- centerlines
def centerline_from_obb(xywhr):
    """Long-axis centerline of an OBB: two endpoints, width = short side."""
    x, y, w, h, a = [float(v) for v in xywhr]
    L = max(w, h)
    W = max(min(w, h), 1e-3)
    ang = a if w >= h else a + np.pi / 2
    u = np.array([np.cos(ang), np.sin(ang)])
    c = np.array([x, y])
    pts = np.stack([c - (L / 2) * u, c + (L / 2) * u])
    return {"pts": pts, "W": W, "theta": ang % np.pi, "L": L}


def centerline_from_mask(mask, step=STEP):
    """Medial-axis centerline of a binary mask via skeleton + PCA ordering + arc-length resample.

    Handles gently-curved logs (the skeleton follows the bend). Width = mean local thickness
    (2 x mean EDT along the skeleton). Falls back to the mask's minAreaRect if the skeleton is
    degenerate. Requires scikit-image (skeletonize) + scipy (distance transform).
    """
    from skimage.morphology import skeletonize
    from scipy.ndimage import distance_transform_edt

    m = np.asarray(mask).astype(bool)
    if m.sum() < 3:
        return None
    # crop to the mask's bounding box first -- skeletonizing a full 1024^2 frame per instance
    # is ~100x slower than skeletonizing the tight crop.
    rows = np.any(m, 1); cols = np.any(m, 0)
    r0, r1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
    c0, c1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    mc = m[r0:r1, c0:c1]
    off = np.array([c0, r0])                          # (x,y) offset to add back
    skel = skeletonize(mc)
    ys, xs = np.nonzero(skel)
    if len(xs) < 2:                                   # degenerate skeleton -> OBB fallback
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        poly = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
        return centerline_from_obb(poly_to_xywhr(poly))

    pts = np.stack([xs, ys], 1).astype(np.float64)    # (n,2) as (x,y)
    c = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)  # principal axis = first right-singular vec
    axis = Vt[0]
    t = (pts - c) @ axis                              # projection onto main axis
    order = np.argsort(t)
    pts_ord = pts[order]
    # bin along the axis to denoise the skeleton into a smooth polyline
    tt = t[order]
    nb = int(np.clip((tt[-1] - tt[0]) / step, 2, MAXN))
    edges = np.linspace(tt[0], tt[-1], nb + 1)
    idx = np.clip(np.digitize(tt, edges) - 1, 0, nb - 1)
    poly = []
    for b in range(nb):
        sel = pts_ord[idx == b]
        if len(sel):
            poly.append(sel.mean(0))
    poly = np.asarray(poly)
    if len(poly) < 2:
        poly = pts_ord[[0, -1]]
    edt = distance_transform_edt(mc)                 # crop-relative, same frame as xs/ys
    W = float(2.0 * edt[ys, xs].mean())
    L = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
    theta = float(np.arctan2(axis[1], axis[0]) % np.pi)
    return {"pts": poly + off, "W": max(W, 1e-3), "theta": theta, "L": max(L, 1e-3)}


# --------------------------------------------------------------------------- sampling / distance
def _resample(poly, step=STEP):
    """Resample an ordered polyline at ~step spacing along arc length."""
    poly = np.asarray(poly, np.float64)
    if len(poly) < 2:
        return poly
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-9:
        return poly[[0]]
    n = min(MAXN, max(2, int(np.ceil(total / step)) + 1))   # ~step-px spacing, endpoints included
    q = np.linspace(0, total, n)
    x = np.interp(q, s, poly[:, 0])
    y = np.interp(q, s, poly[:, 1])
    return np.stack([x, y], 1)


def _pts_to_polyline_dist(samples, poly):
    """Shortest distance from each sample point (S,2) to the whole polyline (K,2) -> (S,)."""
    poly = np.asarray(poly, np.float64)
    if len(poly) == 1:
        return np.linalg.norm(samples - poly[0], axis=1)
    best = np.full(len(samples), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        d2 = float(ab @ ab) + 1e-9
        tt = np.clip(((samples - a) @ ab) / d2, 0, 1)
        proj = a[None] + tt[:, None] * ab[None]
        best = np.minimum(best, np.linalg.norm(samples - proj, axis=1))
    return best


# --------------------------------------------------------------------------- metrics on a pair
def line_prf(cl_pred, cl_gt, tau_min=4.0):
    """P_line, R_line, F_line for a predicted vs GT centerline (GT-width-adaptive tolerance).

    tau = max(tau_min, W_gt / 2): the tolerance is set by the GROUND-TRUTH width only, not the
    predicted width. Using (W_pred + W_gt)/4 would let a detector inflate its allowed centerline
    error by predicting a very wide box; a GT-only tolerance closes that loophole and coincides
    with (W_p+W_g)/4 when W_pred ~= W_gt.
    """
    tau = max(tau_min, cl_gt["W"] / 2.0)
    Sp = _resample(cl_pred["pts"])
    Sg = _resample(cl_gt["pts"])
    P = float((_pts_to_polyline_dist(Sp, cl_gt["pts"]) <= tau).mean())   # pred samples near GT
    R = float((_pts_to_polyline_dist(Sg, cl_pred["pts"]) <= tau).mean())  # GT samples recovered
    F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
    return P, R, F


def orientation_score(theta_p, theta_g, gamma=2):
    """S_theta = cos^gamma(dtheta), dtheta = min(|dp-dg|, pi-|dp-dg|).  gamma=2 -> cos^2, 180-invariant."""
    d = abs(theta_p - theta_g)
    d = min(d, np.pi - d)
    return float(max(np.cos(d), 0.0) ** gamma)
