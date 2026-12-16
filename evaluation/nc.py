"""Merge native NC predictions and evaluate after rotated NMS."""
from configs import paths
import sys, json, pickle
from pathlib import Path
import numpy as np, cv2
from evaluation import io as EIO, metrics as M
CROP_PKL, OUT = sys.argv[1], sys.argv[2]
CW = str(paths.TILES)
MAN = json.load(open(paths.SLICES / "manifest.json"))
gt = EIO.load_gt("NC", f"{CW}/NC/tiles", want_cwd=False)
pr = pickle.load(open(CROP_PKL, "rb"))


def riou(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    if a[:,0].max()<b[:,0].min() or b[:,0].max()<a[:,0].min() or a[:,1].max()<b[:,1].min() or b[:,1].max()<a[:,1].min(): return 0.0
    try: inter, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error: return 0.0
    return inter/(cv2.contourArea(a)+cv2.contourArea(b)-inter+1e-9) if inter > 0 else 0.0


def rnms(polys, scores, thr=0.3):
    idx = list(np.argsort(scores)[::-1]); keep = []
    while idx:
        i = idx.pop(0); keep.append(i); idx = [j for j in idx if riou(polys[i], polys[j]) < thr]
    return keep


# gather crop preds -> full-tile coords
byorig = {st: {"polys": [], "scores": []} for st in gt}
for cs, preds in pr.items():
    m = MAN.get(cs) or MAN.get(cs.replace(".png", ""))
    if m is None: raise ValueError(cs)
    sc = 1.0; off = np.array([m["x0"], m["y0"]], float)   # crops saved at native S; detector returns preds in S-coords
    for poly, s in preds:
        if float(s) < 0.05: continue                       # score floor before NMS (AP25/50 saturate; keeps NMS tractable)
        byorig[m["orig"]]["polys"].append(np.asarray(poly, float) * sc + off)
        byorig[m["orig"]]["scores"].append(float(s))

imgs = {}
for st, d in gt.items():
    P = byorig[st]["polys"]; Sc = np.array(byorig[st]["scores"])
    keep = rnms(P, Sc) if P else []
    imgs[st] = {"preds": [{"poly": P[i], "score": float(Sc[i])} for i in keep], "gts": gt[st]["obb"]}

r = M.evaluate(imgs, centerline_source="obb", conf_thres=float(sys.argv[3]), legacy_best_f1="--legacy-best-f1" in sys.argv)
io_, co = r["detection"]["iou"], r["correspondence"]["obb"]
out = {"iou_AP25": io_["AP25"], "iou_AP50": io_["AP50"], "iou_AP50_95": io_["AP50_95"],
       "iou_P": io_.get("P"), "iou_R": io_.get("R"), "iou_F1": io_.get("F1"),
       "corr_P_inst": co["P_inst"], "corr_R_inst": co["R_inst"], "corr_F_inst": co["F_inst"],
       "corr_F_line": co["F_line"], "corr_S_theta": co["S_theta"]}
out.update(conf_thres=float(sys.argv[3]), legacy_best_f1="--legacy-best-f1" in sys.argv, corr_n_gt=co["n_gt"])
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(OUT, "w"))
print(f"[{Path(OUT).parent.name}] AP25 {out['iou_AP25']:.3f} AP50 {out['iou_AP50']:.3f} F_inst {out['corr_F_inst']:.3f}", flush=True)
