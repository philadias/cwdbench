"""Dump all tile predictions in the common polygon and confidence format."""
import pickle
import sys
import numpy as np
from pathlib import Path
from configs import paths
from configs.models import DETECTORS
from evaluation.geometry import xywhr_to_poly
from evaluation import io


def mm_predict(model, cfg, checkpoint, directory, stems, device="cuda:0", conf=0.001):
    env = DETECTORS[model][2]
    if env == "striprcnn":
        import mmrotate
    elif env == "mmyolo":
        from mmyolo.utils import register_all_modules
        register_all_modules()
    elif model == "o2":
        import projects.rotated_rtdetr.rotated_rtdetr
    else:
        import projects.OrientedFormer.orientedformer
    from mmdet.apis import init_detector, inference_detector
    detector = init_detector(str(cfg), str(checkpoint), device=device)
    for stem in stems:
        result = inference_detector(detector, str(directory / (stem+".png")))
        if env == "striprcnn":
            arr = np.asarray(result[0] if isinstance(result, (list, tuple)) else result)
            boxes, scores = arr[:, :5], arr[:, 5]
        else:
            inst = result.pred_instances
            boxes = getattr(inst.bboxes, "tensor", inst.bboxes).cpu().numpy()
            scores = inst.scores.cpu().numpy()
        rows = []
        for box, score in zip(boxes, scores):
            if score >= conf:
                poly = xywhr_to_poly(box) if len(box) == 5 else box.reshape(4, 2)
                rows.append([poly.tolist(), float(score)])
        yield stem, rows


def predict_tiles(model, checkpoint, directory, stems, cfg=None, device="cuda:0", conf=0.001):
    """Run the same detector on benchmark tiles or a list of unlabeled PNGs."""
    if model == "yolo11n":
        raw = io.yolo_predict(checkpoint, directory, stems, conf=conf,
                              device="0" if device == "cuda:0" else device)
        for stem, rows in raw.items():
            yield stem, [[xywhr_to_poly(row["xywhr"]).tolist(), row["score"]] for row in rows]
    else:
        yield from mm_predict(model, cfg, checkpoint, directory, stems, device, conf)


def main(model, flight, checkpoint, out, cfg=None):
    directory = (paths.SLICES if flight == "NC_sliced" else paths.site_dir(flight)) / "tiles"
    stems = sorted(io.load_gt(flight, directory))
    if not stems:
        raise ValueError(f"No tiles under {directory}")
    predictions = dict(predict_tiles(model, checkpoint, directory, stems, cfg))
    file = Path(out)
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("wb") as fp:
        pickle.dump(predictions, fp)
    print(f"{len(predictions)} tiles saved in {file}")


if __name__ == "__main__":
    main(*sys.argv[1:])
