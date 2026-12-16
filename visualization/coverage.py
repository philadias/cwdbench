"""Draw flight footprints on satellite imagery. Requires network access."""
from configs import paths
import glob, os, re, math, io, warnings, numpy as np
import rasterio, urllib.request
from pyproj import Transformer
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from matplotlib.lines import Line2D
warnings.filterwarnings('ignore')
Image.MAX_IMAGE_PIXELS = None
T4 = Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)


def ortho_b(pat):
    for f in [f for f in glob.glob(pat) if not os.path.basename(f).startswith('._')]:
        try:
            with rasterio.open(f) as d:
                b = d.bounds; return (b.left, b.bottom, b.right, b.top, str(d.crs))
        except Exception:
            pass


def lidar_b(d, crs='EPSG:6346', t=250):
    es = []; ns = []
    for f in glob.glob(d + '/*.la*'):
        b = os.path.basename(f)
        if b.startswith('._'): continue
        m = re.search(r'_(\d{6})_(\d{7})', b)
        if m: es += [int(m.group(1))]; ns += [int(m.group(2))]
    return (min(es), min(ns), max(es) + t, max(ns) + t, crs) if es else None


B = f'{paths.SHARED}/DroneData/202604_Woodfin/photogrammetry'
NCB = str(paths.input_path("nc_woodfin"))
# name -> (ortho/lidar source).  Names are the NEW (relabeled) flight names; each keeps its ORIGINAL footprint.
srcs = {'Woodfin A (drone)': ortho_b(f'{B}/20260407-200930/*mosaic*.tif'),   # was C
        'Woodfin B (drone)': ortho_b(f'{B}/20260408-144416/*mosaic*.tif'),   # was A
        # 'Woodfin LiDAR': lidar_b(f'{paths.SHARED}/DroneData/202604_Woodfin/lidarPointClouds'),
        'ACC': lidar_b(f'{paths.SHARED}/DroneData/202604_ACC/lidarPointClouds'),
        'NC aerial (Woodfin B)': ortho_b(f'{NCB}/NCA_labeled_tiles_mosaic.tif'),
        'NC aerial (Woodfin C)': ortho_b(f'{NCB}/NCB_labeled_tiles_mosaic.tif'),}
polys = {}
for n, v in srcs.items():
    if not v: continue
    xmn, ymn, xmx, ymx, crs = v; t = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    ll = [t.transform(x, y) for x, y in [(xmn, ymn), (xmx, ymn), (xmx, ymx), (xmn, ymx)]]
    polys[n] = np.array([T4.transform(lo, la) for lo, la in ll])


def deg2num(lat, lon, z):
    n = 2 ** z; return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def num2deg(x, y, z):
    n = 2 ** z; return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))), x / n * 360 - 180


def basemap(lon0, lat0, lon1, lat1, z):
    x0, y0 = deg2num(lat1, lon0, z); x1, y1 = deg2num(lat0, lon1, z)
    xa, xb = int(math.floor(min(x0, x1))), int(math.floor(max(x0, x1)))
    ya, yb = int(math.floor(min(y0, y1))), int(math.floor(max(y0, y1)))
    W = (xb - xa + 1) * 256; H = (yb - ya + 1) * 256; mos = Image.new('RGB', (W, H))
    for xi in range(xa, xb + 1):
        for yi in range(ya, yb + 1):
            url = f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{yi}/{xi}'
            try:
                d = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=12).read()
                mos.paste(Image.open(io.BytesIO(d)).convert('RGB'), ((xi - xa) * 256, (yi - ya) * 256))
            except Exception:
                pass
    latN, lonW = num2deg(xa, ya, z); latS, lonE = num2deg(xb + 1, yb + 1, z)
    ext = [T4.transform(lonW, latN)[0], T4.transform(lonE, latS)[0], T4.transform(lonE, latS)[1], T4.transform(lonW, latN)[1]]
    return np.asarray(mos), ext


OI = {'Woodfin A (drone)': '#4DA3FF',       # was C (blue)
      'Woodfin B (drone)': '#F0B429',       # was A (yellow)
      # 'Woodfin LiDAR': '#E979C6',
      'ACC': '#56D0E8',
      'NC aerial (Woodfin B)': '#3FA34D',
      'NC aerial (Woodfin C)': '#B85C38'}
fig, (axO, axW) = plt.subplots(1, 2, figsize=(15, 7.2))


def panel(ax, names, title, padfrac, z):
    P = [polys[n] for n in names if n in polys]; allp = np.vstack(P)
    xmn, ymn = allp.min(0); xmx, ymx = allp.max(0); dx = (xmx - xmn) or 1; dy = (ymx - ymn) or 1
    px, py = dx * padfrac, dy * padfrac
    tl = Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True)
    lo0, la0 = tl.transform(xmn - px, ymn - py); lo1, la1 = tl.transform(xmx + px, ymx + py)
    img, ext = basemap(lo0, la0, lo1, la1, z); ax.imshow(img, extent=ext, zorder=0, interpolation='bilinear')
    for n in names:
        if n not in polys: continue
        p = polys[n]; c = OI[n]
        ax.add_patch(MplPoly(p, closed=True, facecolor=c, alpha=0.18, lw=0, zorder=2))
        ax.add_patch(MplPoly(p, closed=True, fill=False, edgecolor=c, lw=2.4, zorder=3))
    ax.set_xlim(xmn - px, xmx + px); ax.set_ylim(ymn - py, ymx + py)
    ax.set_title(title, fontsize=11.5, fontweight='bold', loc='left', color='#111')
    xt = np.linspace(xmn - px, xmx + px, 4); yt = np.linspace(ymn - py, ymx + py, 4)
    ax.set_xticks(xt); ax.set_yticks(yt)
    ax.set_xticklabels([f'{tl.transform(x, yt[0])[0]:.3f}' for x in xt], fontsize=7, color='#555')
    ax.set_yticklabels([f'{tl.transform(xt[0], y)[1]:.3f}' for y in yt], fontsize=7, color='#555')
    ax.set_xlabel('Longitude', fontsize=8, color='#555'); ax.set_ylabel('Latitude', fontsize=8, color='#555')


panel(axO, list(polys), 'A · NC overview — two sites (~53 km apart)', 0.9, 11)
panel(axW, [n for n in polys if n != 'ACC'], 'B · Woodfin — 2 flights + LiDAR + NC aerial', 0.18, 16)
woodfin_pt = np.vstack([polys['Woodfin A (drone)'], polys['Woodfin B (drone)']])
axO.annotate('Woodfin', (woodfin_pt.mean(0)[0], woodfin_pt.min(0)[1]), color='white',
             fontsize=10, fontweight='bold', ha='center', va='top', xytext=(0, -6), textcoords='offset points')
axO.annotate('ACC', (polys['ACC'].mean(0)[0], polys['ACC'].max(0)[1]), color='white',
             fontsize=10, fontweight='bold', ha='center', va='bottom', xytext=(0, 6), textcoords='offset points')
handles = [Line2D([0], [0], marker='s', ls='', mfc=OI[n], mec='white', mew=0.5, ms=11, label=n) for n in polys]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle('CWD / fallen-log dataset — spatial coverage on satellite imagery', fontsize=14, fontweight='bold', x=0.02, ha='left')
fig.text(0.985, 0.015, 'Basemap: Esri World Imagery', fontsize=7, color='#999', ha='right')
plt.tight_layout(rect=[0, 0.05, 1, 0.94])
op = f'{paths.FIGURES}/dataset_coverage_map_satellite_relabeled4.png'
plt.savefig(op, dpi=145, bbox_inches='tight', facecolor='white'); print('wrote', op)
# save also as .svg
op_svg = f'{paths.FIGURES}/dataset_coverage_map_satellite_relabeled4.svg'
plt.savefig(op_svg, bbox_inches='tight', facecolor='white'); print('wrote', op_svg)
