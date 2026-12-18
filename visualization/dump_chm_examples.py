"""Dump individual example images (not grids): ~10 ACC 'CHM helps' + ~10 Woodfin B 'CHM misguides'.
Per example folder ex##_<stem>/:  rgb.png (GT cyan + CHM-off red + CHM-on green) , chm.png (overlay + GT box).
envs/cu121 python dump_chm_examples.py
"""
from configs import paths
import sys, glob
from pathlib import Path
import numpy as np, cv2
from evaluation import io as EIO
import torch
from visualization.viz_chm_help_hurt import OV, dev, six, iou, predict

OUT = paths.FIGURES / "chm_examples"
CONF, T_HIT, T_MISS = 0.25, 0.40, 0.15

def dump(fl, want, ntarget=10):
    gt = EIO.load_gt(fl, want_cwd=False); stems = sorted(gt)
    hits = []
    for st in stems:
        t, rgb, ov = six(f"{paths.site_dir(fl)}/tiles/{st}.png", f"{paths.site_dir(fl)}/{OV[fl]}/{st}.png")
        tt = torch.from_numpy(t.transpose(2,0,1)).unsqueeze(0).to(dev)
        pon = predict(tt, True); poff = predict(tt, False)
        for g in [o["poly"] for o in gt[st]["obb"]]:
            i_on = max([iou(g,p) for p,_ in pon], default=0.0); i_off = max([iou(g,p) for p,_ in poff], default=0.0)
            ok = (i_on>=0.35 and (i_on-i_off)>=0.12) if want=="help" else (i_off>=T_HIT and i_on<T_MISS)
            if ok:
                hits.append((abs(i_on-i_off), st, g, pon, poff, rgb, ov, i_on, i_off))
    hits.sort(key=lambda x:-x[0])
    # prefer distinct tiles, then fill
    seen, picks = set(), []
    for h in hits:
        if h[1] not in seen: seen.add(h[1]); picks.append(h)
        if len(picks)>=ntarget: break
    if len(picks)<ntarget:
        for h in hits:
            if h not in picks: picks.append(h)
            if len(picks)>=ntarget: break
    d0 = OUT / (f"{fl}_" + ("help" if want=="help" else "hurt")); d0.mkdir(parents=True, exist_ok=True)
    for idx,(_,st,g,pon,poff,rgb,ov,i_on,i_off) in enumerate(picks):
        allp=g.astype(int); PAD=90
        x0=max(allp[:,0].min()-PAD,0); x1=min(allp[:,0].max()+PAD,rgb.shape[1]); y0=max(allp[:,1].min()-PAD,0); y1=min(allp[:,1].max()+PAD,rgb.shape[0])
        off=np.array([x0,y0])
        rc=rgb[y0:y1,x0:x1].copy()
        for p,_ in poff: cv2.polylines(rc,[(p-off).astype(int)],True,(235,70,70),2)
        for p,_ in pon: cv2.polylines(rc,[(p-off).astype(int)],True,(60,220,60),2)
        cv2.polylines(rc,[(g-off).astype(int)],True,(0,220,255),2)
        oc=ov[y0:y1,x0:x1].copy(); cv2.polylines(oc,[(g-off).astype(int)],True,(0,220,255),2)
        dd=d0/f"ex{idx:02d}_{st}_off{i_off:.2f}_on{i_on:.2f}"; dd.mkdir(exist_ok=True)
        cv2.imwrite(str(dd/"rgb.png"), cv2.cvtColor(rc, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(dd/"raw.png"), cv2.cvtColor(rgb[y0:y1,x0:x1], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(dd/"chm.png"), cv2.cvtColor(oc, cv2.COLOR_RGB2BGR))
        dsp=f"{paths.site_dir(fl)}/chm_overlays_dsmdtm/{st}.png"      # add dsmdtm overlay crop (same crop + GT box)
        if Path(dsp).exists():
            dov=cv2.cvtColor(cv2.imread(dsp),cv2.COLOR_BGR2RGB); dc=dov[y0:y1,x0:x1].copy()
            cv2.polylines(dc,[(g-off).astype(int)],True,(0,220,255),2)
            cv2.imwrite(str(dd/"chm_dsmdtm.png"), cv2.cvtColor(dc, cv2.COLOR_RGB2BGR))
        print(f"  {fl} {want} ex{idx:02d} {st[:30]} off {i_off:.2f} on {i_on:.2f}", flush=True)
    print(f"[{fl} {want}] {len(picks)} examples -> {d0}", flush=True)


dump("ACC", "help", 10)
dump("B", "hurt", 10)
print("=== DUMP DONE ===", flush=True)
