# Compare your own model

Train in your preferred framework. CWDBench can score the **predictions** from a new architecture without importing your model code or loading its weights.

To see working files first, install the [CPU scoring packages](../environments/README.md#score-saved-predictions) and run `python3 -B examples/quickstart.py`. Open `work/examples/quickstart/` to compare the two prediction files with their labels.

## 1. Choose the data

Install the [benchmark data](datasets.md). Use the [split index](../assets/inputs/tiles/main_dataset.csv) to choose the images. The `image` and `annotation` columns are relative to `assets/inputs/tiles/`.

| Purpose | Folder and split | Usable tiles |
|---|---|---:|
| Train your model | `A`, `train` | 238 |
| Select the checkpoint and confidence threshold | `A`, `val` | 40 |
| Test on the same site | `B`, `test` | 259 |
| Test at another site | `ACC`, `test` | 97 |
| Test on DeadTrees | `deadtree_all`, `test` | 75 |
| Test on aerial images with box labels only | `NC`, `test` | 5 |

Read the original PNG and LabelMe JSON pairs or run the preparation command for your framework.

| Format | Command | Folder under `work/datasets/` |
|---|---|---|
| YOLO oriented boxes | `python3 bench.py prepare obb` | `cwd_AtoB/` |
| DOTA oriented boxes | `python3 bench.py prepare dota` | `cwd_AtoB_dota/` |
| YOLO segmentation | `python3 bench.py prepare seg` | `cwd_AtoB_seg/` |
| COCO instance segmentation | `python3 bench.py prepare coco` | `cwd_AtoB_coco/` |

These exports contain train, validation and Woodfin B test splits. Read the other test sites from their original folders. The COCO export preserves multiple polygons belonging to one instance. The YOLO segmentation export stores one polygon per row.

## 2. Export one JSON file per split and task

Use each image's filename without `.png` as the key. Include an empty list `[]` for an image with no predictions. Keep the sites separate because two Woodfin filenames occur in both A and B. Undo any resizing or padding before saving the coordinates. The origin is the upper left, x increases to the right and y increases downwards.

Write the 40 validation tiles and each test site to separate files under `work/preds/`. You can also supply predictions for all 278 Woodfin A tiles. The scorer selects the 40 validation tiles. The examples below show two entries from a hypothetical Woodfin B file.

### Oriented boxes

Save one row per log, with four corners in order around the box followed by its confidence between 0 and 1.

```json
{
  "woodfin_ortho_r00_c04__y1536_x1536": [
    [120, 100, 280, 140, 276, 156, 116, 116, 0.94]
  ],
  "woodfin_ortho_r00_c04__y1536_x2304": []
}
```

The alternative row format is `[center_x, center_y, width, height, angle_radians, confidence]`. Use pixel units for lengths. A zero angle puts the width along the x axis. For a different angle convention, export corners.

### Instance masks

Save one object per log. Its `segmentation` is a list of polygons. Each polygon contains alternating x and y values in pixels. Put disconnected fragments of the **same log** together in one object. Give separate logs their own objects and confidence scores.

```json
{
  "woodfin_ortho_r00_c04__y1536_x1536": [
    {
      "score": 0.94,
      "segmentation": [
        [120, 100, 180, 115, 176, 131, 116, 116],
        [200, 120, 280, 140, 276, 156, 196, 136]
      ]
    }
  ],
  "woodfin_ortho_r00_c04__y1536_x2304": []
}
```

CWDBench rounds polygon coordinates to pixels and fills each fragment. To preserve holes or exact pixel boundaries, use binary masks instead.

### Export binary masks from NumPy

For each tile, save one `.npz` file named after the image. Include `masks` of shape `(N, height, width)` containing zeros and ones, and `scores` of shape `(N,)`. Here `N` is the number of predicted logs. Use arrays of length zero for empty tiles.

```python
# Inside your prediction loop, with one output directory per split
from pathlib import Path
import numpy as np

folder = Path("work/my_model/B")
folder.mkdir(parents=True, exist_ok=True)
np.savez_compressed(folder / f"{Path(image_path).stem}.npz", masks=masks, scores=scores)
```

Run the [converter](../examples/export_masks.py) with Python and NumPy. If you installed only the YOLO environment, replace `work/envs/scoring/bin/python` with `work/envs/yolo/bin/python`. The following commands assume you also exported validation predictions under `work/my_model/val/`. Choose a new output filename each time.

```bash
work/envs/scoring/bin/python examples/export_masks.py work/my_model/val work/preds/masks_val.json
work/envs/scoring/bin/python examples/export_masks.py work/my_model/B work/preds/masks_B.json
```

The converter writes uncompressed run lengths in the `segmentation` field. The `size` is `[height, width]`. The `counts` array alternates background and foreground lengths down each column, starting with background. Compressed COCO strings and a single category map for the whole image are unsupported.

## 3. Score your predictions

Use the [evaluation commands](evaluation.md) for your task. Report the site, training seed, confidence selection method and metric names. To add a model to `bench.py train` itself, register its recipe in [training/recipes.py](../training/recipes.py) and its runtime in [configs/paths.py](../configs/paths.py). For detector inference, see the [detector registry](../configs/models.py) and [prediction adapter](../models/detection/predict.py). These code changes are optional for file-based evaluation.
