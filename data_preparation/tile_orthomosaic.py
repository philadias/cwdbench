"""Create RGB image tiles and their geospatial index from a north-up mosaic.

Port of dataset_processing_scripts/tile_orthomosaic.py. With --index-only the
same windows and valid-pixel thresholds are used without saving RGB tiles.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--tile", type=int, default=4096)
    ap.add_argument("--prefix", default="woodfin_ortho", help="filename prefix for a new site")
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--min-valid", type=float, default=0.10)
    args = ap.parse_args()
    if args.tile <= 0 or not 0 <= args.overlap < 1 or not 0 <= args.min_valid <= 1:
        ap.error("Check tile size, overlap and minimum validity")
    if not args.prefix or Path(args.prefix).name != args.prefix or args.prefix in (".", ".."):
        ap.error("--prefix must be a single filename component")
    out = args.out
    if out.exists() and any(out.iterdir()):
        ap.error("Choose an empty output folder to preserve existing tiles")
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / "images"
    if not args.index_only:
        img_dir.mkdir()
    T = args.tile
    stride = max(1, int(round(T * (1 - args.overlap))))
    rows_idx = []

    with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(args.src) as ds:
        if (ds.count < 3 or ds.crs is None or ds.transform.b or ds.transform.d
                or ds.transform.a <= 0 or ds.transform.e >= 0 or ds.dtypes[0] != "uint8"):
            raise ValueError("Expected an 8-bit north-up RGB or RGBA mosaic with a CRS")
        W, H, nb = ds.width, ds.height, ds.count
        has_alpha = nb >= 4
        # top-left offsets; last one snapped to the edge so we cover the border
        def offsets(total):
            o = list(range(0, max(1, total - T + 1), stride))
            if not o or o[-1] != total - T:
                o.append(max(0, total - T))
            return sorted(set(o))
        col_offs, row_offs = offsets(W), offsets(H)
        print(f"src {W}x{H}, {nb} bands | tile {T}, stride {stride} "
              f"-> grid {len(col_offs)} x {len(row_offs)} = {len(col_offs)*len(row_offs)} candidate tiles")

        kept = skipped = 0
        for ri, roff in enumerate(row_offs):
            for ci, coff in enumerate(col_offs):
                win = Window(coff, roff, T, T)
                # boundless read pads past-edge area with 0 so every tile is TxT
                arr = ds.read(window=win, boundless=True, fill_value=0)  # (bands, T, T)
                if has_alpha:
                    valid = arr[3] > 0
                else:
                    valid = np.any(arr[:3] > 0, axis=0)
                frac = valid.mean()
                if frac < args.min_valid:
                    skipped += 1
                    continue
                name = f"{args.prefix}_r{ri:02d}_c{ci:02d}.png"
                if not args.index_only:
                    rgb = np.transpose(arr[:3], (1, 2, 0))
                    if has_alpha:
                        rgb = rgb * valid[..., None]
                    Image.fromarray(rgb).save(img_dir / name)
                wt = ds.window_transform(win)
                left, top = wt.c, wt.f
                right, bottom = left + T * wt.a, top + T * wt.e
                rows_idx.append({"tile": name, "col_off": coff, "row_off": roff,
                                 "width": T, "height": T, "valid_frac": round(float(frac), 3),
                                 "left": round(left, 3), "top": round(top, 3),
                                 "right": round(right, 3), "bottom": round(bottom, 3),
                                 "crs": str(ds.crs)})
                kept += 1
            print(f"  row {ri+1}/{len(row_offs)} done (kept {kept}, skipped {skipped})", flush=True)

    if not rows_idx:
        raise ValueError("No valid tiles for the selected threshold")
    with open(out / "tiles_index.csv", "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_idx[0].keys()))
        w.writeheader()
        w.writerows(rows_idx)

    print(f"\nDone. kept {kept}, skipped {skipped} (mostly-transparent) "
          f"-> {out/'tiles_index.csv'}")


if __name__ == "__main__":
    main()
