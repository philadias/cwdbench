"""Mask2Former backbones under the unified protocol (seg_protocol.py), single run each.
Predicts C/A/ACC via the COCO splits, but scores against the same benchmark masks and boxes the
other models use, c* on C.  Writes proto_m2f_<name>_<flight>.json.
  envs/tcd_env python seg_protocol_m2f.py CFG CKPT NAME [flights]
"""
from configs import paths
from data_preparation.dataset import split
import sys, json
from pathlib import Path
import numpy as np, torch
from models.segmentation import mask2former as T
from evaluation import io as EIO
from models.segmentation import seg_protocol as SP

CFG, CKPT, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
FLIGHTS = ["A", "ACC", "deadtree_all"]
CW = str(paths.TILES)
OUT = paths.WORK / "metrics"; OUT.mkdir(exist_ok=True)


def stub(fl, stems):
    """Use the selected holdout or test stems in a temporary COCO index."""
    tiles = f"{CW}/{fl}/tiles"
    imgs = [{"id": i, "file_name": f"{stem}.png", "height": 1024, "width": 1024}
            for i, stem in enumerate(sorted(stems))]
    fp = paths.WORK / "tmp" / f"m2f_{NAME}_{fl}.json"
    json.dump({"images": imgs, "annotations": [], "categories": [{"id": 1, "name": "cwd"}]}, open(fp, "w"))
    return tiles, str(fp)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); TILE, THR = 1024, 0.001
cfg, model, processor = T.from_checkpoint(CFG, CKPT)
model.to(dev)


@torch.no_grad()
def predict(img_dir, ann):
    cfg["data"]["val_img_dir"] = img_dir; cfg["data"]["val_ann_file"] = ann
    _, loader = T.build_dataloaders(cfg); ds = loader.dataset
    stems = [ds.coco.loadImgs(i)[0]["file_name"].rsplit(".", 1)[0] for i in ds.img_ids]
    out, k = {}, 0
    for images, inst_maps, inst2class in loader:
        enc = processor.preprocess(images=images, segmentation_maps=inst_maps, instance_id_to_semantic_id=inst2class,
                                   return_tensors="pt", input_data_format="channels_last", do_resize=False, do_rescale=False, do_normalize=False)
        pv = enc["pixel_values"].to(dev)
        with torch.amp.autocast("cuda", enabled=dev.type == "cuda" and cfg["trainer"].get("use_amp", True)):
            o = model(pixel_values=pv)
        res = processor.post_process_instance_segmentation(o, target_sizes=[(TILE, TILE)] * pv.shape[0], threshold=THR)
        for b in range(pv.shape[0]):
            seg = res[b]["segmentation"].cpu().numpy()
            out[stems[k]] = [((seg == s["id"]), float(s["score"])) for s in res[b]["segments_info"]]; k += 1
    return out


val = {f.stem for f, _, _ in split()["val"]}
for fl in ["C", *FLIGHTS]:
    gt = EIO.load_gt(fl, want_cwd=True, stems=val if fl == "C" else None)
    img, ann = stub(fl, gt)
    predictions = predict(img, ann)
    if gt.keys() != predictions.keys():
        raise ValueError(f"Mask2Former prediction stems differ on {fl}")
    if fl == "C":
        cstar, _ = SP.pick_cstar(gt, predictions, SP.obbs_of(gt))
    else:
        metrics = SP.six_metrics(gt, predictions, cstar)
        file = OUT / f"proto_m2f_{NAME}_{fl}.json"
        file.write_text(json.dumps(metrics, indent=2))
        print(file, metrics, flush=True)
    del gt, predictions
