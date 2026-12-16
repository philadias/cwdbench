"""Shared full fine-tuning recipe for the paper's YOLO heads."""
import sys
from ultralytics import YOLO
from configs import paths
from training.recipes import YOLO as RECIPES


def main(model, seed):
    prefix, weights, batch = RECIPES[model]
    obb = model == "yolo11n"
    data = paths.DATA / ("cwd_CtoA/cwd.yaml" if obb else "cwd_CtoA_seg/cwd_seg.yaml")
    for file in (data, weights):
        if not file.is_file():
            raise FileNotFoundError(file)
    aug = dict(degrees=0.0, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5,
               scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=10,
               hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, mixup=0.0)
    YOLO(str(weights)).train(
        data=str(data), task="obb" if obb else "segment", epochs=100, imgsz=1024,
        batch=batch, device="0", patience=20, optimizer="auto", cos_lr=True, warmup_epochs=3,
        seed=seed, project=str(paths.TRAIN), name=f"{prefix}_s{seed}", exist_ok=False,
        plots=False, verbose=False, **aug)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
