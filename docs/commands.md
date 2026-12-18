# Running the benchmark

For a walkthrough, choose [training a baseline](baselines.md), [running predictions](inference.md), [using your own model](custom_models.md) or [evaluating results](evaluation.md). The [examples](../examples/README.md) include a small CPU test.

Run all commands from `CWDBench/`. [Environment setup](../environments/README.md) explains how to change interpreter and input locations. GPU examples assume a device exposed as CUDA device 0. The examples using existing weights are independent of the fresh training jobs.

## Prepare the data

```bash
python3 bench.py audit-data
python3 bench.py prepare obb seg dota coco nc
```

All four supervised formats use the same spatial split. Image files are linked to the original tiles. Labels, COCO annotations, YAML files and NC crop images are generated in `work/`. OBB and segmentation coordinates assume 1024-pixel tiles. COCO and evaluation merge fragments sharing a group ID. YOLO segmentation training stores one polygon per row.

For unlabeled imagery, follow the [new-site annotation workflow](annotation.md). Use `prelabel` for detector proposals and SAM2 masks, `--boxes-only` for a manual checkpoint, and `labelme` for visual review with CHM support. The `predict` and `sam-predict` commands below are for benchmark evaluation.

## Check installed models

Check one installation before downloading any data or weights. For example, run `python3 -B bench.py check-env yolo`. The [installation guide](../environments/README.md) gives the command for each task.

The checks below cover multiple models. Run only the ones you need. `selftest` uses the geometry packages. `check-configs` requires all three detector environments and Mask2Former. The last three checks require the relevant data, weights or saved predictions. Use the same input mode for preparation and testing. Only load checkpoints and pickle files from a trusted source.

```bash
python3 -B bench.py selftest
python3 -B bench.py check-configs
python3 -B bench.py check-models
HF_HUB_OFFLINE=1 python3 -B bench.py check-masks
python3 -B bench.py replay
```

These commands check scoring, framework configurations, five fusion checkpoints and both Mask2Former models. The replay compares cached Site B detections against two versions of the labels. See the [protocol notes](reproduction.md#labels-and-protocols) for the expected differences.

## Train

```bash
python3 bench.py --dry-run train o2 --seed 0
python3 bench.py train yolo11n --seed 0
python3 bench.py train oriented_rcnn --seed 0
python3 bench.py train yolo --seed 1
python3 bench.py train m2f_effnet
```

| Task | Model keys | Required preparation |
|---|---|---|
| YOLO11n OBB | `yolo11n` | `obb` |
| MMDetection 3 | `o2`, `of`, `rtmdet` | `dota` |
| MMRotate 0 | `redet`, `oriented_rcnn`, `strip_rcnn`, `lsknet` | `dota` |
| YOLO segmentation | `yolo`, `yolov8_normal_ft`, `yolov8_deadwood_ft` | `seg` |
| Mask2Former | `m2f_effnet`, `m2f_dinov3` | `coco` |
| CHM | `early_kc`, `early_dsmdtm`, `xattn_kc`, `xattn_dsmdtm` | `obb` then `kc` or `dsmdtm` |

Repeat detector and fusion runs for seeds 0 through 4. Use a single seed for each Mask2Former and YOLOv8 training run. Mask2Former uses seed 0 in the new trainer. `yolov8_deadwood_zero` is evaluation only. The launcher refuses to mix a new training job into an existing run. O²-RT-DETR now keeps the three latest numbered checkpoints to limit disk growth. Preserve checkpoints used for evaluation separately before another training session.

## Score detection

For a quick CPU check, use the explicit threshold saved for the first YOLO11n run.

```bash
python3 bench.py evaluate --pred assets/weights/detection/yolo11n/seed_0/best.pt --device cpu --limit 2 --gt-flight ACC --conf 0.35417476296424866
```

Choose the confidence threshold on the 40 validation tiles in Woodfin A (row `r05`). Then evaluate on Woodfin B. The evaluator accepts a YOLO checkpoint or prediction file. The commands below use an archived detector to demonstrate the process. Replace the checkpoint with the corresponding file under `work/runs/` for a fresh model.

```bash
weights=assets/weights/detection/o2/seed_0/epoch_72.pth
python3 bench.py predict o2 A "$weights"
python3 bench.py predict o2 B "$weights"
python3 bench.py evaluate --pred work/preds/o2_B_s0.pkl --validation work/preds/o2_A_s0.pkl --gt-flight B --save o2_B_s0.json
```

Use `B`, `ACC` or `deadtree_all` for full-tile tests. Prediction files map tile stems to lists of polygon and score pairs, or flat `[cx, cy, width, height, angle_radians, confidence]` rows. Include empty lists for tiles with no detections. `--legacy-best-f1` reproduces the archived detection threshold policy. The correspondence threshold remains explicit. The JSON under `work/metrics/` records the settings.

For NC, first run `python3 bench.py prepare nc`. Use the same checkpoint and substitute its validated threshold for the value below. Historical correspondence used 0.25.

```bash
python3 bench.py predict yolo11n NC_sliced assets/weights/detection/yolo11n/seed_0/best.pt
python3 bench.py merge-nc work/preds/yolo11n_NC_sliced_s0.pkl --conf 0.35417476296424866
```

## Score CHM and segmentation

To score predicted masks saved as JSON, follow the [mask format](custom_models.md#instance-masks) and [evaluation steps](evaluation.md#score-masks). The commands below use checkpoints or cached SAM2 predictions.

```bash
python3 bench.py prepare obb kc
python3 bench.py train xattn_kc --seed 0
python3 bench.py fusion-eval xattn_kc assets/weights/chm_fusion/xattn_kc/seed_0/best.pt
python3 bench.py segment yolo assets/weights/segmentation/yolo11n_seg/seed_1/best.pt --seed 1
python3 bench.py segment m2f_dinov3 assets/weights/segmentation/m2f_dinov3/best.pth
python3 bench.py sam-eval ACC
```

Baking RGB and CHM arrays for training takes about 1.6 GiB per source. Evaluation reads the source overlays directly. `fusion-eval` prints both modes. `sam-eval` reads the existing oracle mask caches.

Both `sam-annotations` and `sam-predict` use the local SAM2 Hiera Large checkpoint by default. Add `--include-boxes` to `sam-annotations` to keep box prompts and mask polygons together in a new review folder. For a small offline test in the installed SAM2 environment, run the following command. It writes to `work/sam_annotations/`.

```bash
HF_HUB_OFFLINE=1 python3 bench.py --bundled sam-annotations --device cpu --limit 2
```

To regenerate and score new SAM caches, use the following commands. They require CUDA and several GiB of space.

```bash
python3 bench.py sam-predict B,ACC,deadtree_all
CWD_SAM="$PWD/work/sam_preds" python3 bench.py sam-eval
```

## Spatial inference

Use `python3 bench.py geotiff --help` for sliding windows over a georeferenced image and `python3 bench.py mosaic --help` for pre-tiled Woodfin or ACC data. Both accept an explicit `--out`. Use a directory under `work/`. The ACC frame placement is approximate. The Oriented R-CNN engine needs its config and the legacy MMRotate environment. New model outputs are kept separate from the frozen paper evidence.
