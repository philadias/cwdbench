"""Check local Mask2Former state dictionaries and read a held-out COCO sample on CPU."""
import gc
from configs import paths
from training.recipes import config, M2F
from models.segmentation import mask2former as m

for key in M2F:
    file = paths.SEGMENTATION_WEIGHTS / key / "best.pth"
    cfg, model, processor = m.from_checkpoint(config(key, 0), file)
    print(key, "checkpoint loaded", flush=True)
    cfg["data"]["num_workers"] = 0
    train, val = m.build_dataloaders(cfg)
    assert len(train.dataset) == 238 and len(val.dataset) == 40
    image, mask, classes = val.dataset[0]
    assert image.shape[:2] == mask.shape == (1024, 1024)
    print(key, "COCO sample read", flush=True)
    del model, processor, train, val
    gc.collect()
