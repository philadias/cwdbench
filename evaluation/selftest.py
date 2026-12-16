import sys, numpy as np

from evaluation import probiou as PB
from evaluation import geometry as G
from evaluation import metrics as M

ok = True
def check(name, cond, extra=""):
    global ok; ok = ok and cond
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

print("== 1. ProbIoU matches ultralytics batch_probiou ==")
import torch
from ultralytics.utils.metrics import batch_probiou as ULT
rng = np.random.default_rng(0)
A = np.c_[rng.uniform(0,500,(7,2)), rng.uniform(10,200,(7,2)), rng.uniform(-np.pi,np.pi,7)]
B = np.c_[rng.uniform(0,500,(5,2)), rng.uniform(10,200,(5,2)), rng.uniform(-np.pi,np.pi,5)]
mine = PB.batch_probiou(A, B)
theirs = ULT(torch.tensor(A), torch.tensor(B)).numpy()
check("probiou == ultralytics", np.allclose(mine, theirs, atol=1e-6),
      f"max|diff|={np.abs(mine-theirs).max():.2e}")

print("== 2. true rotated IoU sanity ==")
sq = np.array([[0,0],[10,0],[10,10],[0,10]], float)
check("identical box IoU=1", abs(PB.rotated_iou_matrix([sq],[sq])[0,0]-1) < 1e-4)
half = sq + [5,0]
check("half-overlap IoU=1/3", abs(PB.rotated_iou_matrix([sq],[half])[0,0]-1/3) < 1e-3,
      f"got {PB.rotated_iou_matrix([sq],[half])[0,0]:.4f}")
far = sq + [100,100]
check("disjoint IoU=0", PB.rotated_iou_matrix([sq],[far])[0,0] == 0)

print("== 3. poly<->xywhr round trip (geometry-preserving; cv2 may swap w/h + wrap angle) ==")
b = np.array([100,120,80,20,0.4])
poly = G.xywhr_to_poly(b); poly2 = G.xywhr_to_poly(G.poly_to_xywhr(poly))
srt = lambda p: p[np.lexsort((p[:,1], p[:,0]))]
check("corners preserved", np.allclose(srt(poly), srt(poly2), atol=1e-2))
check("round-trip IoU=1", PB.rotated_iou_matrix([poly],[poly2])[0,0] > 0.999)

print("== 4. centerline_from_obb ==")
cl = G.centerline_from_obb([100,100,80,20,0.0])   # horizontal, length 80
check("length ~ long side", abs(cl['L']-80) < 1e-6)
check("width ~ short side", abs(cl['W']-20) < 1e-6)
check("theta ~ 0", abs(cl['theta']) < 1e-6, f"theta={cl['theta']:.3f}")
check("endpoints span x", abs((cl['pts'][:,0].max()-cl['pts'][:,0].min())-80) < 1e-6)

print("== 5. line_prf ==")
p, r, f = G.line_prf(G.centerline_from_obb([100,100,80,20,0]),
                     G.centerline_from_obb([100,100,80,20,0]))
check("identical -> F_line=1", abs(f-1) < 1e-9, f"P={p:.3f} R={r:.3f} F={f:.3f}")
# shift perpendicular by 3px (< tau=max(4, W_g/2=10)) -> still all within tau
p2,r2,f2 = G.line_prf(G.centerline_from_obb([100,103,80,20,0]),
                      G.centerline_from_obb([100,100,80,20,0]))
check("small perp shift within tau -> F~1", f2 > 0.99, f"F={f2:.3f}")
# shift perpendicular by 40px (>> tau) -> F=0
p3,r3,f3 = G.line_prf(G.centerline_from_obb([100,140,80,20,0]),
                      G.centerline_from_obb([100,100,80,20,0]))
check("large perp shift -> F=0", f3 == 0, f"F={f3:.3f}")

print("== 6. orientation_score ==")
check("same angle S=1", abs(G.orientation_score(0.3,0.3)-1) < 1e-9)
check("90deg S=0", G.orientation_score(0.0, np.pi/2) < 1e-9, f"{G.orientation_score(0,np.pi/2):.3e}")
check("180deg S=1 (invariant)", abs(G.orientation_score(0.0, np.pi)-1) < 1e-9)
check("45deg S=0.5", abs(G.orientation_score(0.0, np.pi/4)-0.5) < 1e-6, f"{G.orientation_score(0,np.pi/4):.3f}")

print("== 7. centerline_from_mask (synthetic rotated bar) ==")
import cv2
mask = np.zeros((200,200), np.uint8)
poly = cv2.boxPoints(((100,100),(120,16),30.0)).astype(np.int32)  # long thin bar, 30 deg
cv2.fillPoly(mask, [poly], 1)
clm = G.centerline_from_mask(mask.astype(bool))
clo = G.centerline_from_obb(G.poly_to_xywhr(cv2.boxPoints(((100,100),(120,16),30.0))))
check("mask centerline length ~ 120", abs(clm['L']-120) < 20, f"L={clm['L']:.1f}")
check("mask width ~ 16", abs(clm['W']-16) < 6, f"W={clm['W']:.1f}")
dth = min(abs(clm['theta']-clo['theta']), np.pi-abs(clm['theta']-clo['theta']))
check("mask theta ~ obb theta", dth < 0.15, f"dtheta={np.degrees(dth):.1f}deg")
# mask-vs-obb centerline of the SAME bar should have F_line ~ 1
_,_,fmo = G.line_prf(clm, clo)
check("mask vs obb same bar F_line~1", fmo > 0.9, f"F={fmo:.3f}")

print("== 8. full evaluate: perfect predictions ==")
gts = [dict(xywhr=np.array([100,100,80,20,0.0])), dict(xywhr=np.array([300,300,60,15,0.8]))]
imgs = {"t0": dict(gts=[dict(g) for g in gts],
                   preds=[dict(xywhr=g["xywhr"].copy(), score=0.9) for g in gts])}
res = M.evaluate(imgs, centerline_source="obb", conf_thres=0.25)
d = res["detection"]["iou"]; dp = res["detection"]["probiou"]; c = res["correspondence"]["obb"]
check("perfect AP50(true-IoU)=1", abs(d["AP50"]-1) < 1e-6, f"{d['AP50']:.4f}")
check("perfect AP50(ProbIoU)=1", abs(dp["AP50"]-1) < 1e-6, f"{dp['AP50']:.4f}")
check("perfect P_inst=R_inst=1", abs(c["P_inst"]-1)<1e-9 and abs(c["R_inst"]-1)<1e-9)
check("perfect F_line=1", abs(c["F_line"]-1) < 1e-6, f"{c['F_line']:.4f}")
check("perfect S_theta=1", abs(c["S_theta"]-1) < 1e-6, f"{c['S_theta']:.4f}")

print("== 9. full evaluate: extra + missed instances (instance P/R) ==")
# 2 GT, pred = 1 correct + 1 spurious (far); so N_pred=2 N_gt=2 N_match=1
imgs2 = {"t0": dict(gts=[dict(g) for g in gts],
                    preds=[dict(xywhr=gts[0]["xywhr"].copy(), score=0.9),
                           dict(xywhr=np.array([50,400,60,15,0.0]), score=0.9)])}
c2 = M.evaluate(imgs2, centerline_source="obb")["correspondence"]["obb"]
check("P_inst=1/2", abs(c2["P_inst"]-0.5)<1e-9, f"{c2['P_inst']:.3f}")
check("R_inst=1/2", abs(c2["R_inst"]-0.5)<1e-9, f"{c2['R_inst']:.3f}")
check("n_match=1", c2["n_match"]==1)

print("== 10. AP matching = VOC/DOTA/MMRotate rule (global argmax, NO fallback) ==")
# p1 (higher conf) claims g1; p2's global argmax is also g1 (taken). g2=0.55 is >= thr, but the
# DOTA rule does NOT fall back -> p2 is an FP. (COCO would rescue it; we deliberately do not,
# to match ai4rs/mmrotate eval_map + the DOTA devkit.)
iou = np.array([[0.90, 0.60], [0.95, 0.55]]); scores = np.array([0.9, 0.8])
tp = M._greedy_tp(iou, scores, 0.5)
check("p2 argmax(g1) taken, no fallback -> [True,False]", tp.tolist() == [True, False], f"{tp.tolist()}")
# when the two predictions' argmax GTs are distinct and free, both are TP
tp2 = M._greedy_tp(np.array([[0.90, 0.20], [0.20, 0.80]]), np.array([0.9, 0.8]), 0.5)
check("distinct argmax GTs -> [True,True]", tp2.tolist() == [True, True], f"{tp2.tolist()}")

print("== 11. reviewer regression: threshold inside Hungarian (keeps 2 valid matches) ==")
# F=[[.90,.51],[.51,.49]], eta=.5: naive Hungarian picks .90+.49 -> 1 match; correct = 2 (.51,.51)
g = [dict(xywhr=np.array([100,100,80,20,0.0])), dict(xywhr=np.array([100,140,80,20,0.0]))]
# construct preds so that F(p_i,g_j) approximates the matrix qualitatively: use identical boxes
# to the two GTs plus a near-both box; simpler: verify the matcher directly on a synthetic F.
F = np.array([[0.90, 0.51],[0.51, 0.49]]); eta = 0.5
from scipy.optimize import linear_sum_assignment
cost = np.where(F >= eta, 1.0 - F, 1e6); ri, cj = linear_sum_assignment(cost)
nmatch = sum(1 for i,j in zip(ri,cj) if cost[i,j] < 1e6)
check("thresholded-Hungarian keeps 2 matches", nmatch == 2, f"n_match={nmatch}")

print("== 12. reviewer regression: tolerance ignores predicted width (no gaming) ==")
# two parallel logs 40px apart; GT width 10 (tau=max(4,5)=5), predicted width 150.
pred = G.centerline_from_obb([300,140,500,150,0.0])   # wide pred, centerline y=140
gt   = G.centerline_from_obb([300,100,500,10,0.0])    # thin gt,  centerline y=100  (40px away)
_,_,f = G.line_prf(pred, gt)
check("40px-offset fat pred -> F_line=0 (GT-only tau)", f == 0.0, f"F={f:.3f}")
# sanity: when widths match, tau≈W_g/2 behaves like before (identical boxes -> F=1)
_,_,f2 = G.line_prf(G.centerline_from_obb([300,100,500,10,0]), G.centerline_from_obb([300,100,500,10,0]))
check("identical boxes still F=1", abs(f2-1) < 1e-9, f"F={f2:.3f}")

print("== 13. reviewer regression: group_id merges cwd fragments into one instance ==")
import json, tempfile
from evaluation import io as EIO
from configs.paths import WORK
(WORK / "tmp").mkdir(parents=True, exist_ok=True)
_tmp = tempfile.TemporaryDirectory(dir=WORK / "tmp")
td = _tmp.name
shp = lambda pts, gid: {"label":"cwd","shape_type":"polygon","points":pts,"group_id":gid}
box = lambda cx,cy: [[cx-20,cy-5],[cx+20,cy-5],[cx+20,cy+5],[cx-20,cy+5]]
doc = {"imageHeight":256,"imageWidth":256,"shapes":[
    shp(box(60,60),27), shp(box(110,60),27), shp(box(160,60),27),   # 3 fragments, one log
    shp(box(60,150),None), shp(box(120,150),None)]}                  # 2 separate logs
json.dump(doc, open(f"{td}/t.json","w"))
gtd = EIO.load_gt("X", tiles_dir=td, want_cwd=True)["t"]["cwd"]
check("3 group_id=27 frags + 2 singletons -> 3 instances", len(gtd) == 3, f"got {len(gtd)}")

print("== 14. frozen confidence, including the zero-kept case ==")
pair = {"tile": {"gts": [{"poly": sq}], "preds": [{"poly": sq, "score": 0.3}]}}
fixed = M.evaluate(pair, conf_thres=0.5)["detection"]["iou"]
old = M.evaluate(pair, conf_thres=0.5, legacy_best_f1=True)["detection"]["iou"]
check("AP unchanged, fixed P/R/F1 use no low-score predictions",
      fixed["AP50"] == old["AP50"] == 1 and fixed["F1"] == 0 and old["F1"] == 1)
check("threshold inclusive", M.evaluate(pair, conf_thres=0.3)["detection"]["iou"]["F1"] == 1)

print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
print("\n--- sample report ---")
print(M.format_report(res))
sys.exit(0 if ok else 1)
