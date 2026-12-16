"""Prepare NC crops at native scale and record offsets."""
from configs import paths
import json
from pathlib import Path
import numpy as np, cv2
SRC = f"{paths.TILES}/NC/tiles"
DST = paths.SLICES / "tiles"; DST.mkdir(parents=True, exist_ok=True)
import sys as _s
S = int(_s.argv[1]) if len(_s.argv) > 1 else 342
OV, T = 96, 1024


def windows(T, S, ov):
    step = S - ov; st = list(range(0, max(1, T - S + 1), step))
    if st[-1] != T - S: st.append(T - S)
    return st


manifest = {}
stems = sorted(p.stem for p in Path(SRC).glob("*.png"))
for st in stems:
    rgb = cv2.imread(f"{SRC}/{st}.png")
    for y0 in windows(T, S, OV):
        for x0 in windows(T, S, OV):
            crop = rgb[y0:y0 + S, x0:x0 + S]              # native S x S; each detector upscales to its test imgsz internally
            cs = f"{st}__y{y0}_x{x0}"
            cv2.imwrite(str(DST / f"{cs}.png"), crop)
            json.dump({"shapes": [], "imagePath": f"{cs}.png", "imageHeight": S, "imageWidth": S},
                      open(DST / f"{cs}.json", "w"))
            manifest[cs] = {"orig": st, "x0": x0, "y0": y0, "S": S}
json.dump(manifest, open(DST.parent / "manifest.json", "w"))
print(f"wrote {len(manifest)} crops for {len(stems)} tiles -> {DST}")
print(f"manifest -> {DST.parent / 'manifest.json'}")
