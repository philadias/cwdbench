"""Paper panel recipes. 1, 4, 6 and 8 need additional assets or layout work."""
from configs import paths as p

PANELS = {
    2: ["viz_metric_capability_pooled"],
    3: ["analyze_size_aspect_f1", "yolo11n,rtmdet_r,o2_rtdetr,oriented_rcnn"],
    4: ["coverage"],
    5: ["viz_cwd_density_flights"],
    6: ["viz_sam_logness"],
    7: ["analyze_size_aspect_f1"],
    8: ["viz_chm_help_hurt"],
    9: ["viz_metric_views_obb", "B", "woodfin_ortho_r02_c05__y2304_x2304"],
    10: ["viz_metric_views_obb", "ACC", "acc_164105_000133_y1488_x2488"],
    11: ["viz_metric_views_obb", "deadtree_all", "deadtrees_5602"],
    12: ["viz_metric_views_obb", "NC", "woodfinNCB_y4096_x1024"],
    13: ["viz_metric_views_seg", "B"],
    14: ["viz_metric_views_seg", "ACC"],
    15: ["viz_metric_views_seg", "deadtree_all"],
}


def run(launch, selection):
    p.FIGURES.mkdir(parents=True, exist_ok=True)
    for n in selection or [i for i in PANELS if i not in (4, 8)]:
        module, *args = PANELS[n]
        launch("tcd_env" if n == 4 else "cu121", ["-m", "visualization."+module, *args])


def reference(name):
    """Match public figure names to the original archived panel filenames."""
    name = (name.replace("metricviews_obb_v2_B_", "metricviews_obb_v2_A_")
            .replace("metricviews_seg_B.png", "metricviews_seg_A.png")
            .replace("chm_hurts_b.png", "chm_hurts_a.png")
            .replace("f1_size_aspect_main_B.png", "f1_size_aspect_main_A.png"))
    if name.startswith("chm_"):
        return p.CHM / "final_cA/overlay/figs" / name
    if name.startswith("metricviews"):
        return p.ANALYSIS / "figs/detector_examples" / name
    return p.ANALYSIS / "figs" / name.replace("aspect_main_", "aspect_")


def reference_panels():
    """Original PNGs used by compare-figures, independent of generated outputs."""
    for name in ("metric_capability_pooled_orientedformer", "sam_logness_vs_argmax",
                 "chm_helps_acc", "chm_hurts_b", "f1_size_aspect_main_B", "f1_size_aspect_main_ACC"):
        yield reference(name + ".png")
    for site in ("A", "ACC", "B", "NC", "deadtree_all", "combined"):
        yield reference(f"cwd_density_per_flight/cwd_density_{site}.png")
    for panel in range(9, 13):
        _, site, stem = PANELS[panel]
        yield reference(f"metricviews_obb_v2_{site}_{stem}.png")
    for panel in range(13, 16):
        yield reference(f"metricviews_seg_{PANELS[panel][1]}.png")


def compare():
    from PIL import Image, ImageChops
    for out in sorted(p.FIGURES.rglob("*.png")):
        name = str(out.relative_to(p.FIGURES))
        ref = reference(name)
        if not ref.exists():
            print(out.name, "no archived counterpart")
            continue
        with Image.open(out) as a, Image.open(ref) as b:
            match = a.size == b.size and not ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox()
            print(out.name, "RGB match" if match else f"different ({a.size}, {b.size})")


if __name__ == "__main__":
    compare()
