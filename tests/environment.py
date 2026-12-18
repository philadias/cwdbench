"""Check the packages used by one task without downloading data or weights."""
import sys


def check(name):
    print(f"Checking {name} with {sys.executable}", flush=True)
    if name == "scoring":
        from evaluation import run_eval, run_masks
        return
    if name == "labelme":
        from data_preparation.annotation.labelme_chm import apply_patches
        apply_patches()
        return

    import torch
    from torchvision.ops import nms
    # A driver can detect the card even if these packages cannot run on it.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        selected = nms(torch.zeros((1, 4), device=device), torch.ones(1, device=device), 0.5)
        if selected.tolist() != [0]:
            raise RuntimeError("Unexpected result from torchvision")
    except RuntimeError as exc:
        raise SystemExit(f"PyTorch and torchvision failed on {device}. "
                         f"See environments/README.md for compatible versions.\n{exc}") from exc
    print(f"PyTorch {torch.__version__} · "
          f"{torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU only'}")
    if name == "yolo":
        from training import yolo
        from models.chm_fusion import native_overlay
        from evaluation import run_eval, run_masks
    elif name == "mask2former":
        import rasterio
        import pyproj
        from tests import framework_configs
        framework_configs.main("tcd_env")
    elif name == "sam2":
        from hydra import compose
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from data_preparation.sam_masks import annotations
        compose(config_name="configs/sam2/sam2_hiera_l.yaml")
    elif name == "geometry":
        import pyproj
        import rasterio
        from skimage.morphology import skeletonize
        from ultralytics import YOLO
    else:
        from mmcv.ops import box_iou_rotated
        from tests import framework_configs
        framework_configs.main(name)


if __name__ == "__main__":
    task = sys.argv[1]
    try:
        check(task)
    except ImportError as exc:
        raise SystemExit(f"{exc}\nCheck the {task} instructions in environments/README.md.") from exc
    print(f"Package check passed for {task}.")
