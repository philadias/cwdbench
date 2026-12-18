# Which data should I use?

For new imagery, start with [predicting boxes, generating SAM2 masks and reviewing with CHM overlays](annotation.md).

Place the downloaded folders in **`assets/inputs/tiles/`**. Keep the folders separate and use their released names. Two filenames occur in both Woodfin folders, but the images are different. **`A` is Woodfin A** for training and validation. **`B` is Woodfin B** for testing.

Keep the [main index](../assets/inputs/tiles/main_dataset.csv) supplied with the code. It assigns each tile to a split. The `image` and `annotation` paths start at `assets/inputs/tiles/`. Each PNG has a matching LabelMe JSON file with the same base name.

```text
assets/inputs/tiles/
  main_dataset.csv
  A/tiles/              Woodfin A, 238 training and 40 validation tiles
  B/tiles/              Woodfin B, 259 test tiles
  ACC/tiles/            ACC, test
  deadtree_all/tiles/   DeadTrees, test
  NC/tiles/             NC, test
```

There are 769 raw pairs. The benchmark excludes 55 marked `bad_image`. The remaining 714 contain 10,399 oriented boxes and 9,912 grouped masks. A tile with no objects is still valid. The split reserves row `r05` of Woodfin A for validation. Use the other four sites only for testing. The [site totals](reproduction.md#labels-and-protocols) include separate counts for training and validation.

- `obb_ref` is a four-point oriented rectangle.
- `cwd` polygons with the same group ID form one instance. Each ungrouped polygon forms its own instance. NC has only boxes.
- `python3 -B bench.py audit-data` checks membership, split, label counts and both file hashes for each usable pair. `python3 -B bench.py bundle check tiles --local` checks all 769 pairs, including excluded pairs.
- `python3 -B bench.py prepare obb seg dota coco` creates the four training formats. Each export uses Woodfin B as its test split. The evaluators read the other test sites from the original tile folders. `prepare nc` generates 80 overlapping crops from the five NC tiles.

## Height inputs

The paired overlays are next to each site's `tiles/` folder. Each uses the name of its RGB tile. Use the folder names below to select the height source for each site.

| Site | LiDAR | DSM minus DTM |
|---|---|---|
| `A` | `chm_overlays_pc/` | `chm_overlays_dsmdtm/` |
| `B` | `chm_overlays/` | `chm_overlays_dsmdtm/` |
| `ACC` | `chm_overlays_pc/` | `chm_overlays/` |

There are 1,268 overlays for 634 RGB tiles. For training use `prepare obb kc` or `prepare obb dsmdtm`. The builder combines RGB with the three channels of a rendered height overlay. The historical four-channel experiment arrays are unnecessary for this workflow. See the [evaluation protocol](reproduction.md#file-formats-and-selection) for the historical validation overlay choice.

## Other folders under `assets/inputs/`

| Location | What it contains |
|---|---|
| `dataset/all_verified_data/` | Source imagery, annotations and spatial indexes before the benchmark split |
| `KC_v2/`, `KC_dtm/`, `pc_labels/` | Selected height and elevation rasters |
| `nc_woodfin/`, `acc_prep/`, `notes/` | NC mosaics, ACC frame geometry and the verified coverage map SVG |
| `supp_sample_dataset/` | Five example tiles per site for the paper overview |
| `final_codebase/datasets/` | Historical YOLO, DOTA and COCO exports for investigating changed labels and splits |
| `final_codebase/runs/` and `final_codebase/models/` | Detector and segmentation measurements, training records, cached predictions and figure inputs |
| `chm_fusion/` | Fusion training records, evaluation logs and reference panels |
| `cwd_experiments/` | Cached SAM predictions |

Trained checkpoints and pretrained files live separately in `assets/weights/`. See the [checkpoint guide](../README.md#model-weights).

Use the [manifests](../assets/manifests/) for exact filenames. Avoid combining the old label exports with the current split. The saved Woodfin B detection runs used 1,840 boxes. The current labels contain 1,827. See the [affected tiles](../results/evidence/site_b_labels.csv).
