"""Run only the paper model families, with new configs and checkpoints under work/."""
import ast
import re
from configs import paths as p
from configs.models import DETECTORS, FUSION

YOLO = {
    "yolo11n": (DETECTORS["yolo11n"][1], p.WEIGHTS / "yolo11n-obb.pt", 12),
    "yolo": ("yolo11n_seg", p.WEIGHTS / "yolo11n-seg.pt", 12),
    "yolov8_normal_ft": ("normal_ft", p.WEIGHTS / "yolov8n-seg.pt", 16),
    "yolov8_deadwood_ft": ("deadwood_ft", p.DEADWOOD, 16),
}
M2F = ("m2f_dinov3", "m2f_effnet")
MODELS = [*DETECTORS, *list(YOLO)[1:], *M2F, *FUSION]


def config(model, seed, write=True):
    segment = model in M2F
    group, ext = ("segmentation", "yaml") if segment else ("detection", "py")
    template = p.ROOT / "configs" / group / f"{model}.{ext}.in"
    text = template.read_text()
    for key in ("DATA", "TRAIN", "PRETRAINED", "DINO"):
        text = text.replace(f"@{key}@", str(getattr(p, key)))
    text = text.replace("@SEED@", str(seed))
    if re.search(r"@[A-Z]+@", text):
        raise ValueError(f"Unresolved paths in {template}")
    if not segment:
        ast.parse(text)
    out = p.WORK / ("bundled_configs" if p.BUNDLED else "configs") / f"{model}_s{seed}.{ext}"
    if write:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    return out


def overlay_env(model):
    mode, source = model.split("_")
    extra = {"OV_DATA": str(p.DATA / source / "cwd_overlay.yaml"),
             "OV_TAG": FUSION[model][1][len(mode):],
             "BLANK_RGBONLY": "1" if mode == "early" else "",
             "A_OV": str(p.site_dir("A") / "chm_overlays_pc")}
    if source == "dsmdtm":
        extra.update(B_OV=str(p.site_dir("B") / "chm_overlays_dsmdtm"), ACC_OV=str(p.TILES / "ACC/chm_overlays"))
    else:
        extra.update(B_OV=str(p.site_dir("B") / "chm_overlays"), ACC_OV=str(p.TILES / "ACC/chm_overlays_pc"))
    return extra


def train(model, seed, launch, dry):
    extra = {}
    if model in M2F:
        if seed:
            raise SystemExit("Mask2Former uses a single run (seed 0)")
        env = "tcd_env"
        run = p.TRAIN / f"cwd_{model}_AtoB"
        args = ["-m", "models.segmentation.mask2former", "--cfg", config(model, seed, not dry)]
    elif model in YOLO:
        env = "cu121"
        run = p.TRAIN / f"{YOLO[model][0]}_s{seed}"
        args = ["-m", "training.yolo", model, seed]
    elif model in FUSION:
        env = "cu121"
        run = p.TRAIN / "overlay" / f"ov_{FUSION[model][1]}_obb_s{seed}"
        args = [p.ROOT / "models/chm_fusion/native_overlay.py", 0, model.split("_")[0], 100, seed, 0.20]
        extra = overlay_env(model)
    else:
        _, prefix, env = DETECTORS[model]
        run = p.TRAIN / f"{prefix}_s{seed}"
        args = [p.FRAMEWORKS / env / "tools/train.py", config(model, seed, not dry), "--work-dir", run]
        if env == "striprcnn":
            args.extend(["--seed", seed, "--gpu-ids", "0"])
    if run.exists() and not dry:
        raise SystemExit(f"Refusing to mix new results into {run}")
    launch(env, args, extra)
