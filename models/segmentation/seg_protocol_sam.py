"""SAM-from-OBB (argmax + logness) under the unified protocol (seg_protocol.py).
SAM2-hiera-large is box-prompted with the GT obb_ref -> one mask per GT box (oracle localization):
an UPPER BOUND on mask quality given the box, NOT an end-to-end detector. Because every GT box gets
exactly one mask, there is no detection confidence to tune, so c* does not apply (use all masks).
Reads sam_<flight>_<var>.pkl from paths.SAM for A, ACC and deadtree_all.
Writes proto_sam_<var>_<flight>.json.   envs/cu121 python seg_protocol_sam.py
"""
from configs import paths
import sys, pickle, json
from pathlib import Path
import numpy as np
from evaluation import io as EIO
from models.segmentation import seg_protocol as SP

CW = str(paths.TILES)
SAM = paths.SAM
OUT = paths.WORK / "metrics"; OUT.mkdir(exist_ok=True)

for fl in (sys.argv[1:] or ("A", "ACC", "deadtree_all")):
    gt = EIO.load_gt(fl, f"{CW}/{fl}/tiles", want_cwd=True)
    for var in ("argmax", "logness"):
        pk = SAM / f"sam_{fl}_{var}.pkl"
        if not pk.exists():
            raise FileNotFoundError(pk)
        raw = pickle.load(open(pk, "rb"))
        preds = {st: list(raw.get(st, [])) for st in gt}
        m = SP.six_metrics(gt, preds, cstar=-1.0)          # -1 => no threshold (oracle: all masks)
        json.dump(m, open(OUT / f"proto_sam_{var}_{fl}.json", "w"))
        print(f"[sam_{var:7s} {fl:3s}] AP25 {m['mAP25']:.3f} AP50 {m['mAP50']:.3f} AP50:95 {m['mAP50_95']:.3f} | "
              f"P {m['P_box']:.3f} R {m['R_box']:.3f} F {m['F_box']:.3f}  (oracle, GT-OBB prompt)", flush=True)
print("=== PROTO SAM DONE ===", flush=True)
