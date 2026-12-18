"""Configurable data roots. Archived inputs stay separate from new jobs."""
import csv
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
BUNDLED = os.environ.get("CWD_BUNDLE") == "1"


def location(key, default):
    # A bundled replay must not silently pick up a live data override.
    if BUNDLED and key not in ("WORKSPACE", "SHARED", "DINO", "FRAMEWORKS"):
        return default
    return Path(os.environ.get("CWD_" + key, default)).expanduser().absolute()


WS = location("WORKSPACE", ROOT.parent)
SHARED = location("SHARED", WS.parent)
INPUT = ASSETS / "inputs" if BUNDLED else WS
FRAMEWORKS = location("FRAMEWORKS", WS / "frameworks")
# Each detector runtime must import its own compatible MMRotate checkout.
DETECTOR_LIBS = {
    "ai4rs": (FRAMEWORKS / "ai4rs",),
    "striprcnn": (FRAMEWORKS / "striprcnn",),
    "mmyolo": (FRAMEWORKS / "mmyolo", FRAMEWORKS / "mmrotate1x"),
}


@lru_cache(maxsize=1)
def archive_locations(workspace):
    """Look up former workspace names without changing logical manifest keys."""
    index = workspace / "research_archive/locations.csv"
    result = {}
    if index.is_file():
        with index.open(newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["previous_path"]
                current = Path(row["current_path"])
                if (not name or name in (".", "..") or Path(name).name != name
                        or current.parts[:1] != ("research_archive",) or ".." in current.parts):
                    raise ValueError(f"Invalid archive mapping for {name!r}")
                if not (workspace / name).exists():
                    result[name] = workspace / current
    return result


def input_path(relative):
    """Resolve a research input in an original, organized or bundled workspace."""
    key = Path(relative)
    if key.is_absolute() or ".." in key.parts or not key.parts:
        raise ValueError(f"Invalid input path: {relative}")
    name, *parts = key.parts
    # Resolve former initialization paths for saved recipes in both modes.
    if name == "striprcnn_setup" and parts[:1] == ["pretrained"]:
        return PRETRAINED.joinpath(*parts[1:])
    if name == "phase_2" and parts[:1] == ["weights"]:
        return WEIGHTS.joinpath(*parts[1:])
    if key.as_posix() == SAM2_RELATIVE:
        return SAM2
    if key.as_posix() == DEADWOOD_RELATIVE:
        return DEADWOOD
    if key.as_posix() == "cwd_experiments/c2a/yolov8n-seg.pt":
        return WEIGHTS / key.name
    if BUNDLED:
        return INPUT / key
    if name == "final_codebase":
        return ARCHIVE.joinpath(*parts)
    if name == "chm_fusion":
        return CHM.joinpath(*parts)
    if name == "dataset" and parts[:1] == ["all_verified_data"]:
        return VERIFIED_DATA.joinpath(*parts[1:])
    if name in ("KC_v2", "notes", "KC_dtm", "pc_labels", "nc_woodfin", "acc_prep", "supp_sample_dataset"):
        local = ASSETS / "inputs" / key
        if local.is_file() or (name not in ("KC_v2", "notes") and local.is_dir()):
            return local
    if name == "cwd_experiments":
        if parts[:2] == ["c2a", "sam_preds"]:
            return SAM.joinpath(*parts[2:])
        if parts[:1] == ["c2a"]:
            return C2A.joinpath(*parts[1:])
    return archive_locations(WS).get(name, WS / name).joinpath(*parts)


TILES = location("TILES", ASSETS / "inputs/tiles")

# Public labels are stable even when reading the original research folders.
ARCHIVE_FLIGHTS = {"A": "C", "B": "A"}


def site_folders(root):
    """Map public Woodfin names to disk only for a pre-release tile tree."""
    if not (root / "C").is_dir():
        return {}
    if (root / "B").is_dir():
        raise ValueError(f"Mixed Woodfin layouts in {root}. Keep the released A/B folders together.")
    return ARCHIVE_FLIGHTS


def site_dir(site):
    """Return the directory containing a site's RGB tiles and height overlays."""
    if site == "C":
        raise ValueError("Use A for Woodfin training and validation or B for testing.")
    return TILES / site_folders(TILES).get(site, site)


# Historical runs in research_archive are incomplete. Use the verified inputs
# even if a legacy shortcut is restored in the workspace.
ARCHIVE = location("ARCHIVE", ASSETS / "inputs" / "final_codebase")
VERIFIED_DATA = location("VERIFIED_DATA", ASSETS / "inputs/dataset/all_verified_data")
RUNS = location("RUNS", ARCHIVE / "runs")
ARCHIVE_MODELS = ARCHIVE / "models"
ANALYSIS = location("ANALYSIS", ARCHIVE_MODELS / "analysis")
PREDS = location("PREDS", ANALYSIS / "preds")
EXAMPLES = location("EXAMPLES", ANALYSIS / "figs/seg_examples")
PROTOCOL = location("PROTOCOL", ANALYSIS / "mask_recovery")
CHM = location("CHM", ASSETS / "inputs" / "chm_fusion")
OVERLAY = location("OVERLAY", CHM / "runs/overlay")
C2A = location("C2A", ASSETS / "inputs/cwd_experiments/c2a")
SAM = location("SAM", C2A / "sam_preds")


def sam_prediction(site, variant):
    """Only the frozen research cache uses the original flight identifiers."""
    if SAM == C2A / "sam_preds" and not (SAM / f"sam_B_{variant}.pkl").is_file():
        site = ARCHIVE_FLIGHTS.get(site, site)
    return SAM / f"sam_{site}_{variant}.pkl"


# Trained checkpoints are independent of the historical metric and log folders.
WEIGHT_ROOT = location("WEIGHT_ROOT", ASSETS / "weights")
DETECTION_WEIGHTS = WEIGHT_ROOT / "detection"
SEGMENTATION_WEIGHTS = WEIGHT_ROOT / "segmentation"
FUSION_WEIGHTS = WEIGHT_ROOT / "chm_fusion"
WEIGHTS = location("WEIGHTS", WEIGHT_ROOT / "pretrained/yolo")
PRETRAINED = location("PRETRAINED", WEIGHT_ROOT / "pretrained/detectors")
SAM2_RELATIVE = (
    "cwd_experiments/hf_cache/hub/models--facebook--sam2-hiera-large/"
    "snapshots/e6a8e8809b8f1bfa2238b6d080f3d05cc76bd251/sam2_hiera_large.pt"
)
SAM2 = location("SAM2", WEIGHT_ROOT / "pretrained/sam2/sam2_hiera_large.pt")
DEADWOOD_RELATIVE = "cwd_experiments/hf_cache/models--mayrajeo--yolov8-deadwood/snapshots/3e0d7c29b452a1a63d5c6525d06bb4d701c66599/models/YOLOv8n_both.pt"
DEADWOOD = location("DEADWOOD", WEIGHT_ROOT / "pretrained/yolo/YOLOv8n_both.pt")
DINO = location("DINO", SHARED / "codes/dinov3")
DATA = WORK / ("bundled_datasets" if BUNDLED else "datasets")
TRAIN = WORK / "runs"
FIGURES = WORK / "figures"
SLICES = WORK / "NC_sliced"

# User-facing names for the environments selected by the training recipes.
ENV_NAMES = {
    "scoring": "scoring", "cu121": "yolo", "tcd_env": "mask2former", "samgeo_env": "sam2",
    "alserver_yolo": "geometry", "labelme": "labelme",
    **{name: name for name in DETECTOR_LIBS},
}


def python(env):
    # Preserve the interpreter symlink so Python discovers its virtual environment.
    override = os.environ.get("CWD_PY_" + env.upper())
    if override:
        return Path(override).expanduser().absolute()
    if env in ENV_NAMES:
        folder = WORK / "labelme-env" if env == "labelme" else WORK / "envs" / ENV_NAMES[env]
        local = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if local.is_file():
            return local
    if env == "scoring":
        return python("cu121")  # The YOLO installation includes the scoring packages.
    if env == "labelme":
        return Path(sys.executable)
    base = SHARED if env in ("samgeo_env", "tcd_env", "alserver_yolo", "m2f") else WS
    return base / "envs" / env / "bin/python"


def environment():
    cache = WORK / "cache"
    local = {"HOME": WORK / "home", "TMPDIR": WORK / "tmp", "TEMP": WORK / "tmp",
             "TMP": WORK / "tmp", "XDG_CACHE_HOME": cache, "MPLCONFIGDIR": cache / "matplotlib",
             "YOLO_CONFIG_DIR": cache / "ultralytics", "TORCH_HOME": cache / "torch",
             "HF_HOME": cache / "hf", "CUDA_CACHE_PATH": cache / "cuda", "XDG_CONFIG_HOME": cache / "config"}
    for d in local.values():
        d.mkdir(parents=True, exist_ok=True)
    (cache / "ultralytics/Ultralytics").mkdir(exist_ok=True)
    return {**os.environ, **{k: str(v) for k,v in local.items()},
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "MPLBACKEND": "Agg",
            "PYTHONPATH": str(ROOT), "YOLO_AUTOINSTALL": "false", "NO_ALBUMENTATIONS_UPDATE": "1",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
