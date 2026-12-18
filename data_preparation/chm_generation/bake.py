"""Prepare paired RGB and overlay arrays from the training and validation split."""
from configs import paths
import glob
import os
import shutil
import numpy as np
import cv2

WOODFIN = paths.site_dir("A")
import sys
FC = paths.DATA / "cwd_AtoB"
source = sys.argv[1]
subdir = {"kc": "chm_overlays_pc", "dsmdtm": "chm_overlays_dsmdtm"}[source]
OUT = paths.DATA / source
SPLITS = {sp: (FC / "images" / sp, FC / "labels" / sp) for sp in ("train", "val")}


def bake(rgb_png, ov_png):
    rgb = cv2.cvtColor(cv2.imread(rgb_png), cv2.COLOR_BGR2RGB)
    ov = cv2.cvtColor(cv2.imread(ov_png), cv2.COLOR_BGR2RGB)
    if ov.shape[:2] != rgb.shape[:2]:
        ov = cv2.resize(ov, (rgb.shape[1], rgb.shape[0]))
    if rgb.shape[:2] != (1024, 1024):
        rgb = cv2.resize(rgb, (1024, 1024)); ov = cv2.resize(ov, (1024, 1024))
    return np.dstack([rgb, ov]).astype(np.uint8)          # (H,W,6) = R,G,B, oR,oG,oB


def main():
    n = {}
    for sp, (imgdir, lbldir) in SPLITS.items():
        os.makedirs(f"{OUT}/images/{sp}", exist_ok=True)
        os.makedirs(f"{OUT}/labels/{sp}", exist_ok=True)
        k = 0
        for ip in sorted(glob.glob(f"{imgdir}/*.png")):
            stem = os.path.splitext(os.path.basename(ip))[0]
            rgb = f"{WOODFIN}/tiles/{stem}.png"
            ov = f"{WOODFIN}/{subdir}/{stem}.png"
            if not (os.path.exists(rgb) and os.path.exists(ov)):
                raise FileNotFoundError(ov)
            np.save(f"{OUT}/images/{sp}/{stem}.npy", bake(rgb, ov))
            png = f"{OUT}/images/{sp}/{stem}.png"
            if not os.path.exists(png):
                os.symlink(os.path.realpath(rgb), png)
            lbl = f"{lbldir}/{stem}.txt" if lbldir else None
            out_lbl = f"{OUT}/labels/{sp}/{stem}.txt"
            if lbl and os.path.exists(lbl):
                shutil.copy(lbl, out_lbl)
            else:
                open(out_lbl, "w").close()
            k += 1
        if not k: raise ValueError("Prepare OBB data first")
        n[sp] = k
    yaml = f"""# 6-channel [RGB, CHM-overlay] OBB dataset (train and validation on Woodfin A); overlay = jet CHM
path: {OUT}
train: images/train
val: images/val
channels: 6
nc: 1
names:
  - cwd
"""
    open(f"{OUT}/cwd_overlay.yaml", "w").write(yaml)
    print("splits:", n, "->", OUT)
    s = sorted(glob.glob(f"{OUT}/images/train/*.npy"))[0]
    a = np.load(s)
    print("sample npy", a.shape, a.dtype, "| overlay ch[3:] range", int(a[..., 3:].min()), int(a[..., 3:].max()))


if __name__ == "__main__":
    main()
