"""For each ACC log recovered by CHM, dump 4 separate images into ex##_<stem>/:
  gt.png        RGB crop + GT box (cyan)
  pred.png      RGB crop + ONLY the CHM-exclusive predictions (what RGB-only missed and CHM added, green)
  chm.png       CHM overlay crop (clean)
  chm_gt.png    CHM overlay crop + GT box of the recovered log (cyan)
envs/cu121 python dump_chm_recovered.py
"""
from configs import paths
import sys, glob
from pathlib import Path
import numpy as np, cv2
from evaluation import io as EIO
import torch
from visualization.viz_chm_help_hurt import CW, OV, dev, six, iou, predict

OUT = paths.FIGURES / "chm_examples/ACC_recovered"
FL, OVDIR = "ACC", "chm_overlays_pc"
CONF, T_HIT, T_MISS, EXCL = 0.25, 0.35, 0.15, 0.30

gt = EIO.load_gt(FL, f"{CW}/{FL}/tiles", want_cwd=False)
cases = []
for st in sorted(gt):
    t, rgb, ov = six(f"{CW}/{FL}/tiles/{st}.png", f"{CW}/{FL}/{OVDIR}/{st}.png")
    tt = torch.from_numpy(t.transpose(2,0,1)).unsqueeze(0).to(dev)
    pon = [p for p, _ in predict(tt, True)]
    poff = [p for p, _ in predict(tt, False)]
    # CHM-exclusive preds = CHM-on boxes not matched by any CHM-off box
    excl = [p for p in pon if max([iou(p,q) for q in poff], default=0.0) < EXCL]
    for g in [o["poly"] for o in gt[st]["obb"]]:
        i_on = max([iou(g,p) for p in pon], default=0.0)
        i_off = max([iou(g,p) for p in poff], default=0.0)
        if i_on >= T_HIT and (i_on - i_off) >= 0.12:
            cases.append((i_on-i_off, st, g, pon, poff, excl, rgb, ov, i_on, i_off))
cases.sort(key=lambda x:-x[0])
seen, picks = set(), []
for c in cases:
    if c[1] not in seen: seen.add(c[1]); picks.append(c)
for c in cases:
    if c not in picks: picks.append(c)
picks = picks[:12]

for idx,(_,st,g,pon,poff,excl,rgb,ov,i_on,i_off) in enumerate(picks):
    allp=g.astype(int); PAD=90
    x0=max(allp[:,0].min()-PAD,0); x1=min(allp[:,0].max()+PAD,rgb.shape[1]); y0=max(allp[:,1].min()-PAD,0); y1=min(allp[:,1].max()+PAD,rgb.shape[0])
    off=np.array([x0,y0])
    def C(im): return im[y0:y1,x0:x1].copy()
    d=OUT/f"ex{idx:02d}_{st}_off{i_off:.2f}_on{i_on:.2f}"; d.mkdir(parents=True, exist_ok=True)
    # 1 gt
    a=C(rgb); cv2.polylines(a,[(g-off).astype(int)],True,(0,220,255),2); cv2.imwrite(str(d/"gt.png"),cv2.cvtColor(a,cv2.COLOR_RGB2BGR))
    # 2 pred = CHM-exclusive boxes only (what RGB missed, CHM added)
    b=C(rgb)
    for p in excl: cv2.polylines(b,[(p-off).astype(int)],True,(60,220,60),2)
    cv2.imwrite(str(d/"pred.png"),cv2.cvtColor(b,cv2.COLOR_RGB2BGR))
    # 3 chm clean
    cv2.imwrite(str(d/"chm.png"),cv2.cvtColor(C(ov),cv2.COLOR_RGB2BGR))
    # 4 chm + GT of recovered log
    e=C(ov); cv2.polylines(e,[(g-off).astype(int)],True,(0,220,255),2); cv2.imwrite(str(d/"chm_gt.png"),cv2.cvtColor(e,cv2.COLOR_RGB2BGR))
    print(f"ex{idx:02d} {st[:30]} off {i_off:.2f} on {i_on:.2f}  chm-exclusive preds in crop", flush=True)
print(f"=== {len(picks)} recovered examples -> {OUT} ===", flush=True)
