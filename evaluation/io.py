"""Loaders that turn LabelMe GT and various model outputs into the metric interchange format.

GT   (from assets/inputs/tiles/<flight>/tiles LabelMe json), bad_image tiles dropped:
       obb_ref oriented_rectangles  -> detection / OBB-centerline GT  (key "obb")
       cwd polygons (rasterized)    -> mask-centerline GT             (key "cwd", carries "mask")
Predictions:
       * a YOLO .pt checkpoint  -> run inference (obb or seg) on the tiles
       * a .json / .pkl dict {stem: [ [x,y,w,h,angle_rad,score], ... ]}  (xywhr, px)
         or the polygon form  {stem: [ [x1,y1,...,x4,y4,score], ... ]}
This is the contract any other model (O2-RT-DETR, StripRCNN, OrientedFormer, ...) dumps to.
"""
import glob
import json
import os
import pickle

import cv2
import numpy as np

from configs import paths


# --------------------------------------------------------------------------- GT
def load_gt(flight, tiles_dir=None, want_cwd=False, stems=None):
    """Return {stem: {"obb": [inst...], "cwd": [inst...]}} for usable tiles of a flight."""
    return {name: labels for name, labels, _ in iter_gt(flight, tiles_dir, want_cwd, stems)}


def iter_gt(flight, tiles_dir=None, want_cwd=False, stems=None):
    """Yield one tile at a time, including labeled tiles with no objects."""
    tdir = tiles_dir or paths.site_dir(flight) / "tiles"
    for jp in sorted(glob.glob(os.path.join(tdir, "*.json"))):
        stem = os.path.splitext(os.path.basename(jp))[0]
        if stems is not None and stem not in stems:
            continue
        d = json.load(open(jp))
        shapes = d.get("shapes", [])
        if any(s.get("label") == "bad_image" for s in shapes):
            continue
        H, W = int(d.get("imageHeight", 1024)), int(d.get("imageWidth", 1024))
        obb = []
        # cwd polygons sharing a group_id are fragments of ONE log -> one instance/mask.
        # group_id None => each polygon is its own instance (use a unique key per shape).
        cwd_groups = {}
        for si, s in enumerate(shapes):
            lbl, st, pts = s.get("label"), s.get("shape_type"), s.get("points", [])
            if lbl == "obb_ref" and st == "oriented_rectangle" and len(pts) == 4:
                obb.append({"poly": np.asarray(pts, np.float64)})
            elif want_cwd and lbl == "cwd" and len(pts) >= 3:
                gid = s.get("group_id")
                key = ("g", gid) if gid is not None else ("s", si)
                cwd_groups.setdefault(key, []).append(np.asarray(pts, np.float64))
        cwd = []
        for polys in cwd_groups.values():
            mask = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mask, [p.round().astype(np.int32) for p in polys], 1)
            single = polys[0] if len(polys) == 1 and len(polys[0]) == 4 else None
            cwd.append({"poly": single, "mask": mask.astype(bool), "xywhr": None})
        yield stem, {"obb": obb, "cwd": cwd}, (H, W)


# --------------------------------------------------------------------------- predictions: file
def _parse_row(r):
    """One prediction row -> instance dict. Accepts several dumped formats:
    (poly_4x2, score)     -- e.g. striprcnn/ai4rs `ens_preds` and o2preds.json  [(pts, conf)]
    [x,y,w,h,angle,score] -- xywhr + score (pixels, angle radians)
    [x1,y1,...,x4,y4,sc]  -- flat 8-point polygon + score
    [x,y,w,h,angle]       -- xywhr, score defaults to 1.0
    """
    # (poly, score): 2-element row whose first element is a nested list of points
    if len(r) == 2 and np.ndim(r[0]) == 2:
        return {"poly": np.asarray(r[0], np.float64).reshape(-1, 2), "score": float(r[1])}
    r = list(map(float, r))
    if len(r) == 6:
        return {"xywhr": np.array(r[:5]), "score": r[5]}
    if len(r) == 9:                         # exactly 8 poly coords + score
        return {"poly": np.array(r[:8]).reshape(4, 2), "score": r[8]}
    if len(r) == 5:
        return {"xywhr": np.array(r[:5]), "score": 1.0}
    # anything else (e.g. an extra class_id/logit column) is ambiguous -> fail loudly rather
    # than silently treating the wrong field as the score. Verify the dump's schema.
    raise ValueError(f"unrecognized prediction row of length {len(r)}: {r[:12]}")


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_pred_file(path):
    """Load a predictions dict from .json/.pkl (any format handled by _parse_row).

    Works for YOLO dumps and, via the (poly, score) branch, for the transformer/ai4rs
    `ens_preds/*.pkl` and `o2preds.json` dumps -- so every model plugs into the same evaluator.
    """
    if path.endswith(".pkl"):
        with open(path, "rb") as stream:
            raw = pickle.load(stream)
    else:
        with open(path) as stream:
            raw = json.load(stream, object_pairs_hook=unique_keys)
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object mapping tile names to predictions")
    out = {}
    for k, rows in raw.items():
        stem = os.path.splitext(k)[0]
        if stem in out:
            raise ValueError(f"Duplicate prediction tile {stem}")
        out[stem] = [_parse_row(r) for r in rows]
    return out


# --------------------------------------------------------------------------- predictions: YOLO
def yolo_predict(weights, tiles_dir, stems, imgsz=1024, conf=0.001, task="obb", device="0"):
    """Run a YOLO checkpoint over the tiles -> {stem: [inst...]}. task 'obb' or 'seg'."""
    from ultralytics import YOLO
    model = YOLO(weights)
    out = {}
    for stem in stems:
        img = os.path.join(tiles_dir, stem + ".png")
        r = model.predict(img, imgsz=imgsz, conf=conf, task="segment" if task == "seg" else task, verbose=False, device=device)[0]
        insts = []
        if task == "obb" and getattr(r, "obb", None) is not None and len(r.obb):
            xywhr = r.obb.xywhr.cpu().numpy(); cf = r.obb.conf.cpu().numpy()
            for k in range(len(xywhr)):
                insts.append({"xywhr": xywhr[k].astype(np.float64), "score": float(cf[k])})
        elif task == "seg" and getattr(r, "masks", None) is not None:
            cf = r.boxes.conf.cpu().numpy()
            H, W = r.orig_shape
            for k, mp in enumerate(r.masks.xy):                # polygon per mask, orig-image px
                m = np.zeros((H, W), np.uint8)
                if len(mp) >= 3:
                    cv2.fillPoly(m, [mp.round().astype(np.int32)], 1)
                poly = cv2.boxPoints(cv2.minAreaRect(mp.astype(np.float32))) if len(mp) >= 3 else None
                insts.append({"poly": None if poly is None else poly.astype(np.float64),
                              "mask": m.astype(bool), "score": float(cf[k])})
        out[stem] = insts
    return out
