"""Pre-render aligned, colour-mapped CHM overlays for the LabelMe CHM toggle.

For every RGB tile <stem>.png in a labelme tile dir, sample the flight's CHM at
the tile's exact geographic window and write
a same-size colour-mapped PNG to <out>/<stem>.png. labelme_chm.py picks these up.

The overlay is DISPLAY-ONLY -- annotations stay in RGB pixel coordinates.

  python3 bench.py chm-overlays --tiles <dir> --index <tiles_index.csv> \
           --chm-raster <height.tif> --out <dir> [--max-h 0.8] [--cmap jet]

The default color scale covers 0 to 0.8 m. Taller features saturate at the upper limit.
"""
from configs import paths
import argparse, csv, re
from pathlib import Path
import numpy as np, cv2, rasterio, warnings
from rasterio.transform import rowcol, from_bounds
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt
warnings.filterwarnings('ignore')

CHMDIR = paths.input_path("KC_dtm/chm_dsmdtm")
VERIFIED = paths.VERIFIED_DATA
IDX = {"A": paths.ROOT / "configs/geo/woodfin_200930.csv",
       "B": VERIFIED / "ortho_tiles_4096_labelled/tiles_index.csv",
       "153607": VERIFIED / "ortho_tiles_153607_verified/tiles_index.csv"}
CMAPS = {'turbo': cv2.COLORMAP_TURBO, 'magma': cv2.COLORMAP_MAGMA,
         'jet': cv2.COLORMAP_JET, 'viridis': cv2.COLORMAP_VIRIDIS,
         'inferno': cv2.COLORMAP_INFERNO}


def height_raster(flight):
    # The original three surveys used different identifiers from the two benchmark sites.
    if (CHMDIR / "C_chm.tif").is_file():
        flight = paths.ARCHIVE_FLIGHTS.get(flight, "B" if flight == "153607" else flight)
    return CHMDIR / f"{flight}_chm.tif"


def load_index(f):
    rows = {}
    with open(f, newline="") as stream:
        for row in csv.DictReader(stream):
            stem = Path(row["tile"]).stem
            if stem in rows:
                raise ValueError(f"Duplicate index entry for {stem}")
            rows[stem] = row
    return rows


def sample_tile(ds, row, shape, offset):
    """Sample full indexed tiles directly or historical 1024-pixel subwindows."""
    height, width = shape
    left, top, right, bottom = (float(row[k]) for k in ("left", "top", "right", "bottom"))
    if offset is not None:
        x, y = offset
        gx = (right - left) / float(row["width"])
        gy = (top - bottom) / float(row["height"])
        left, top = left + x * gx, top - y * gy
        right, bottom = left + 1024 * gx, top - 1024 * gy
    elif (width, height) != (int(row["width"]), int(row["height"])):
        raise ValueError(f"Indexed dimensions do not match {row['tile']}")

    crs = row.get("crs") or ds.crs
    if offset is not None and ds.crs == crs:
        # Preserve the original sampling and gap filling for legacy benchmark crops.
        r0, c0 = rowcol(ds.transform, left, top)
        r1, c1 = rowcol(ds.transform, right, bottom)
        if 0 <= r0 < r1 <= ds.height and 0 <= c0 < c1 <= ds.width:
            data = ds.read(1, window=((r0, r1), (c0, c1)), masked=True, out_dtype="float32")
            return data.filled(np.nan)

    # Warp only this tile, leaving any area outside the height raster empty.
    values = np.full(shape, np.nan, np.float32)
    reproject(rasterio.band(ds, 1), values, dst_crs=crs, dst_nodata=np.nan,
              dst_transform=from_bounds(left, bottom, right, top, width, height),
              resampling=Resampling.bilinear)
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiles', required=True, help='labelme tile dir (has <stem>.png)')
    ap.add_argument('--flight', choices=list(IDX), help='Woodfin A (train/val), B (test), or the separate 153607 survey')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-h', type=float, default=0.8)     # log band; KC-style
    ap.add_argument('--cmap', default='jet', choices=list(CMAPS))
    ap.add_argument('--strip-prefix', default='', help='e.g. b153607__ for the 153607 survey')
    ap.add_argument('--chm-raster', default=None,
                    help='explicit CHM raster (e.g. KC chm_32617.tif); overrides '
                    'the survey height raster. Pair with --index for new sites.')
    ap.add_argument('--fill-radius', type=int, default=8,
                    help='CHM px: fill nodata gaps within this many px of real data so '
                         'scattered point-to-raster returns read as continuous ridges (0=off). '
                         'Areas farther than this from any data stay grey.')
    ap.add_argument('--index', help='tile-mosaic CSV for a new site or an override for --flight')
    a = ap.parse_args()

    if not a.flight and not (a.index and a.chm_raster):
        ap.error("Supply both --index and --chm-raster for a new site, or use --flight")
    if not np.isfinite(a.max_h) or a.max_h <= 0 or a.fill_radius < 0:
        ap.error("Use a positive --max-h and a nonnegative --fill-radius")
    out = Path(a.out).resolve()
    if out == Path(a.tiles).resolve() or out.is_relative_to(paths.ASSETS.resolve()):
        ap.error("Use a separate overlay folder outside assets/")
    idx = load_index(a.index or IDX[a.flight])
    tiles = sorted(Path(a.tiles).glob('*.png'))
    if not tiles:
        ap.error(f"No PNGs in {a.tiles}")
    with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(
            a.chm_raster or height_raster(a.flight)) as ds:
        if ds.crs is None:
            ap.error("The CHM needs a coordinate reference system")
        out.mkdir(parents=True, exist_ok=True)
        render(ds, tiles, idx, out, a)


def render(ds, tiles, idx, out, a):
    n_ok = n_sparse = n_miss = 0
    for ip in tiles:
        stem = ip.stem
        sstem = stem[len(a.strip_prefix):] if a.strip_prefix and stem.startswith(a.strip_prefix) else stem
        image = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable tile {ip}")
        H, W = image.shape[:2]
        m = re.match(r'(.+?)__y(\d+)_x(\d+)$', sstem)
        if sstem in idx:
            values = sample_tile(ds, idx[sstem], (H, W), None)
        elif m and m[1] in idx:
            values = sample_tile(ds, idx[m[1]], (H, W), (int(m[3]), int(m[2])))
        else:
            n_miss += 1
            continue
        nod = ~np.isfinite(values)
        cov = 1.0 - nod.mean()
        n_ok += int(cov > 0)
        n_sparse += int(cov < 0.1)
        values = np.nan_to_num(values, nan=0.0)
        if a.fill_radius and nod.any() and not nod.all():
            dist, (iy, ix) = distance_transform_edt(nod, return_indices=True)
            values = values[iy, ix]
            nod = dist > a.fill_radius
        chm = cv2.resize(values, (W, H), interpolation=cv2.INTER_LINEAR)
        nod = cv2.resize(nod.astype('uint8'), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        # KC-style: colormap the FULL 0..max_h ramp (true 0-ground -> colormap floor,
        # e.g. blue for jet), and grey ONLY genuine nodata -- not zero-height ground.
        norm = (np.clip(chm, 0, a.max_h) / a.max_h * 255).astype('uint8')
        col = cv2.applyColorMap(norm, CMAPS[a.cmap])          # BGR
        col[nod] = (40, 40, 40)
        dest = out / ip.name
        if dest.is_symlink() or dest.exists():
            raise FileExistsError(f"Choose an unused overlay directory to preserve {dest}")
        if not cv2.imwrite(str(dest), col):
            raise OSError(f"Cannot save {dest}")
    print(f'{len(tiles)} tiles: sampled {n_ok}, <10% CHM coverage {n_sparse}, no-index {n_miss} '
          f'-> {out}  (max_h={a.max_h}m, cmap={a.cmap})')
    if not n_ok or n_miss:
        raise SystemExit("Check tile names, geographic coverage, CRS and the tile index")


if __name__ == '__main__':
    main()
