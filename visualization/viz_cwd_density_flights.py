"""CWD instances per 1024x1024 tile, one separate histogram image per flight (A, C, ACC, deadtree).
envs/cu121 python viz_cwd_density_flights.py  ->  figs/cwd_density_<flight>.png/.pdf
"""
from configs import paths
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation import io as EIO
FIGS = paths.FIGURES / "cwd_density_per_flight"; FIGS.mkdir(parents=True, exist_ok=True)
CW = str(paths.TILES)
# (data_flight, display_label, out_tag, color).  Paper naming: data C -> "A", data A -> "B".
FLIGHTS = [("C", "A (train/val)", "A", "#2E86C1"), ("A", "B (test)", "B", "#28B463"),
           ("ACC", "ACC (cross-site)", "ACC", "#E67E22"), ("deadtree_all", "deadtree (cross-domain)", "deadtree_all", "#8E44AD"),
           ("NC", "NC (cross-site)", "NC", "#C0392B")]

for fl, label, tag, col in FLIGHTS:
    gt = EIO.load_gt(fl, f"{CW}/{fl}/tiles", want_cwd=False)
    c = np.array([len(d["obb"]) for d in gt.values()])
    plt.rcParams.update({"font.size": 11, "figure.facecolor": "white", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    bw = max(1, int(np.ceil(c.max() / 22)))
    ax.hist(c, bins=np.arange(0, c.max() + bw + 1, bw), color=col, edgecolor="white")
    ax.axvline(c.mean(), color="#C0392B", ls="--", lw=1.8)
    ax.text(c.mean(), ax.get_ylim()[1] * 0.96, f" mean {c.mean():.1f}", color="#C0392B", fontsize=9.5, fontweight="bold", va="top")
    ax.set_title(f"CWD instances per 1024×1024 tile — {label}", fontweight="bold", fontsize=12)
    ax.set_xlabel("CWD instances in the tile"); ax.set_ylabel("# tiles")
    ax.text(0.97, 0.72, f"total {c.sum()} logs\nmedian {np.median(c):.0f}\nmax {c.max()}",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="#F4F6F7", ec="#D5D8DC"))
    fig.tight_layout()
    fig.savefig(FIGS / f"cwd_density_{tag}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / f"cwd_density_{tag}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[data {fl:12s} -> {tag:4s}] n={len(c)} total={c.sum()} mean={c.mean():.1f} median={np.median(c):.0f} max={c.max()}", flush=True)
print(f"-> {FIGS}", flush=True)

# ---- combined one-row figure (all flights side by side, paper style) ----
#   (data_flight, display_name, subtitle, color)
COMBINED = [("C", "Woodfin A", "train", "#2E86C1"), ("A", "Woodfin B", "test", "#28B463"),
            ("ACC", "ACC", "cross-site", "#E67E22"), ("deadtree_all", "deadtrees.earth", "cross-domain", "#8E44AD"),
            ("NC", "NC orthos", "cross-site", "#C0392B")]
plt.rcParams.update({"font.size": 11, "figure.facecolor": "white", "savefig.facecolor": "white"})
# precompute per-flight counts; share the x-range across all panels EXCEPT NC (which reaches ~175)
cnts = {fl: np.array([len(d["obb"]) for d in EIO.load_gt(fl, f"{CW}/{fl}/tiles", want_cwd=False).values()])
        for fl, _, _, _ in COMBINED}
shared_max = max(cnts[fl].max() for fl, _, _, _ in COMBINED if fl != "NC")
sbw = max(1, int(np.ceil(shared_max / 22)))
fig = plt.figure(figsize=(4.4 * 3, 3.5 * 2))
gs = fig.add_gridspec(2, 6)
# 5 panels over 2 rows; bottom row (2 panels) CENTERED via a 6-col grid
slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 1:3], gs[1, 3:5]]
axes = [fig.add_subplot(s) for s in slots]
for ax, (fl, name, sub, col) in zip(axes, COMBINED):
    c = cnts[fl]
    if fl == "NC":
        bw = max(1, int(np.ceil(c.max() / 22))); bins = np.arange(0, c.max() + bw + 1, bw)
    else:
        bins = np.arange(0, shared_max + sbw + 1, sbw); ax.set_xlim(0, shared_max + sbw)
    ax.hist(c, bins=bins, color=col, edgecolor="white")
    ax.axvline(c.mean(), color="#C0392B", ls="--", lw=1.8)
    ax.text(c.mean(), ax.get_ylim()[1] * 0.98, f" mean {c.mean():.1f}", color="#C0392B",
            fontsize=9, fontweight="bold", va="top")
    ax.text(0.96, 0.74, f"{c.sum():,} logs\nmedian {np.median(c):.0f}\nmax {c.max()}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#333")
    ax.set_title(f"{name}\n{sub}", fontsize=11)
    ax.set_xlabel("logs per tile", fontsize=9)
for i in (0, 3):                          # y-label on the first panel of each row
    axes[i].set_ylabel("# tiles")
fig.suptitle("CWD instances per 1024×1024 tile", fontsize=14, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(FIGS / "cwd_density_combined.png", dpi=200, bbox_inches="tight")
fig.savefig(FIGS / "cwd_density_combined.pdf", bbox_inches="tight")
plt.close(fig)
print(f"-> {FIGS}/cwd_density_combined.png", flush=True)
