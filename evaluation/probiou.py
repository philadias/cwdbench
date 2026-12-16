"""ProbIoU (Gaussian / Bhattacharyya IoU) and true rotated-polygon IoU.

ProbIoU represents each OBB (x, y, w, h, angle) as a 2-D Gaussian and scores a pair
by 1 - Hellinger(N1, N2), where the Hellinger distance comes from the Bhattacharyya
distance between the Gaussians. It matches Ultralytics' `batch_probiou` bit-for-bit
(ref: https://arxiv.org/pdf/2106.06072v1.pdf) but is dependency-free (NumPy only), so
every model can import it without pulling in ultralytics internals.

`rotated_iou_matrix` is the *true* rotated-polygon IoU (via cv2.intersectConvexConvex);
use it for the "normal" detection AP, and ProbIoU as the reported-alongside variant.

Angle convention: radians; consistent with cv2.minAreaRect/boxPoints (see geometry.py).
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------- ProbIoU
def _cov(b):
    """OBB (...,5) xywhr -> covariance components (a, b, c) of Sigma = [[a, c], [c, b]]."""
    w2 = b[..., 2] ** 2 / 12.0
    h2 = b[..., 3] ** 2 / 12.0
    r = b[..., 4]
    cos2, sin2, cs = np.cos(r) ** 2, np.sin(r) ** 2, np.cos(r) * np.sin(r)
    return w2 * cos2 + h2 * sin2, w2 * sin2 + h2 * cos2, (w2 - h2) * cs


def batch_probiou(obb1, obb2, eps=1e-7):
    """ProbIoU between every obb1 (N,5) and obb2 (M,5) -> (N,M). xywhr, angle in radians."""
    obb1 = np.asarray(obb1, dtype=np.float64)
    obb2 = np.asarray(obb2, dtype=np.float64)
    if obb1.size == 0 or obb2.size == 0:
        return np.zeros((obb1.shape[0], obb2.shape[0]), dtype=np.float64)
    x1, y1 = obb1[:, 0:1], obb1[:, 1:2]                 # (N,1)
    x2, y2 = obb2[:, 0][None], obb2[:, 1][None]          # (1,M)
    a1, b1, c1 = (v[:, None] for v in _cov(obb1))        # (N,1)
    a2, b2, c2 = (v[None] for v in _cov(obb2))           # (1,M)
    denom = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2 + eps
    t1 = (((a1 + a2) * (y1 - y2) ** 2 + (b1 + b2) * (x1 - x2) ** 2) / denom) * 0.25
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / denom) * 0.5
    t3 = np.log(
        ((a1 + a2) * (b1 + b2) - (c1 + c2) ** 2)
        / (4.0 * np.sqrt(np.clip(a1 * b1 - c1 ** 2, 0, None) * np.clip(a2 * b2 - c2 ** 2, 0, None)) + eps)
        + eps
    ) * 0.5
    bd = np.clip(t1 + t2 + t3, eps, 100.0)
    hd = np.sqrt(1.0 - np.exp(-bd) + eps)
    return 1.0 - hd


# --------------------------------------------------------------------------- true rotated IoU
def rotated_iou_matrix(polys_a, polys_b):
    """True rotated-polygon IoU between polys_a [Nx(4,2)] and polys_b [Mx(4,2)] -> (N,M)."""
    N, M = len(polys_a), len(polys_b)
    out = np.zeros((N, M), dtype=np.float64)
    if N == 0 or M == 0:
        return out
    A = [np.asarray(p, np.float32) for p in polys_a]
    B = [np.asarray(p, np.float32) for p in polys_b]
    areaA = [max(cv2.contourArea(p), 0.0) for p in A]
    areaB = [max(cv2.contourArea(p), 0.0) for p in B]
    for i, pa in enumerate(A):
        for j, pb in enumerate(B):
            inter, _ = cv2.intersectConvexConvex(pa, pb)
            if inter <= 0:
                continue
            union = areaA[i] + areaB[j] - inter
            if union > 0:
                out[i, j] = inter / union
    return out
