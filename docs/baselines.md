# Train a baseline

Start with **YOLO11n** for a first run. It needs RGB images, box labels and one small file of starting weights. If you already have a detector trained on fallen logs, skip to [predictions](inference.md). For an architecture outside the paper, see [custom models](custom_models.md).

Run commands from the directory containing `bench.py`. Install the [dataset](datasets.md), then run `python3 -B bench.py audit-data`. Expect 714 verified image and annotation pairs. Training uses 238 Woodfin A tiles and validation uses 40. Reserve Woodfin B, ACC, DeadTrees and NC for testing.

Each section lists the packages and starting weights for that model. Use an NVIDIA GPU for training. You can preview any training command by placing `--dry-run` before `train`.

## YOLO11n

1. Follow the [YOLO installation steps](../environments/README.md#yolo).
2. Download [yolo11n-obb.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-obb.pt) from the [Ultralytics release](https://github.com/ultralytics/assets/releases/tag/v8.3.0). Save it as `assets/weights/pretrained/yolo/yolo11n-obb.pt`. Create the parent folder if needed. These weights initialize training. Use the resulting `best.pt` to detect fallen logs.
3. Prepare the oriented boxes and start training.

```bash
python3 -B bench.py prepare obb
python3 -B bench.py --dry-run train yolo11n --seed 0
python3 -B bench.py train yolo11n --seed 0
```

After training, run the [detector example](../examples/run_detector.sh).

```bash
bash examples/run_detector.sh yolo11n work/runs/yolo11n_AtoB_s0/weights/best.pt B 0
```

Open `work/metrics/yolo11n_B_s0.json`. See [evaluation](evaluation.md#read-the-results) for the meaning of each score.

## Other detectors

Choose one row. Follow its installation link, place the listed starting files in `assets/weights/pretrained/detectors/` and run `python3 -B bench.py prepare dota` once. DOTA is the box label format these detectors read. Some frameworks also download backbone weights at startup.

| Detector | Installation | Starting files | Training command |
|---|---|---|---|
| O²-RT-DETR | [AI4RS](../environments/detectors.md#ai4rs) | `o2_rtdetr_r50vd_dota.pth` | `python3 bench.py train o2 --seed 0` |
| OrientedFormer | [AI4RS](../environments/detectors.md#ai4rs) | `orientedformer_r50_dota.pth` | `python3 bench.py train of --seed 0` |
| RTMDet-R | [MMYOLO](../environments/detectors.md#mmyolo) | `rtmdet_r_l_dota.pth` | `python3 bench.py train rtmdet --seed 0` |
| ReDet | [Strip R-CNN](../environments/detectors.md#strip-r-cnn) | `redet_re50_dota.pth` and `re_resnet50_c8_batch256.pth` | `python3 bench.py train redet --seed 0` |
| Oriented R-CNN | [Strip R-CNN](../environments/detectors.md#strip-r-cnn) | `oriented_rcnn_r50_dota.pth` | `python3 bench.py train oriented_rcnn --seed 0` |
| Strip R-CNN | [Strip R-CNN](../environments/detectors.md#strip-r-cnn) | `striprcnn_s_dota_remapped.pth` and `stripnet_s.pth.tar` | `python3 bench.py train strip_rcnn --seed 0` |
| LSKNet-S | [Strip R-CNN](../environments/detectors.md#strip-r-cnn) | `lsk_s_dota.pth` and `lsk_s_backbone.pth.tar` | `python3 bench.py train lsknet --seed 0` |

The [weight inventory](../assets/manifests/weights.json) gives sizes and checksums. These files are outside Git. [Download links for the research collection](../README.md#model-weights) are pending. A model that needs a local file can run once you have the matching file.

Use the checkpoint from your run in `work/runs/`. For example, after Oriented R-CNN training, install [scoring](../environments/README.md#score-saved-predictions) and run the following command if you retained epoch 72.

```bash
bash examples/run_detector.sh oriented_rcnn work/runs/oriented_rcnn_cwd_AtoB_s0/epoch_72.pth B 0
```

## Instance segmentation

**YOLO.** Install [YOLO](../environments/README.md#yolo), place the chosen starting file in `assets/weights/pretrained/yolo/` and run `python3 -B bench.py prepare seg`. Select one row.

| Model | Starting file | Training command | Output under `work/runs/` |
|---|---|---|---|
| YOLO11n-Seg | [yolo11n-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt) | `python3 bench.py train yolo --seed 1` | `yolo11n_seg_s1/weights/best.pt` |
| YOLOv8n-Seg | [yolov8n-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt) | `python3 bench.py train yolov8_normal_ft --seed 0` | `normal_ft_s0/weights/best.pt` |
| YOLOv8n-Seg fine-tuned from Deadwood | [YOLOv8n_both.pt](https://huggingface.co/mayrajeo/yolov8-deadwood/resolve/3e0d7c29b452a1a63d5c6525d06bb4d701c66599/models/YOLOv8n_both.pt) | `python3 bench.py train yolov8_deadwood_ft --seed 0` | `deadwood_ft_s0/weights/best.pt` |

For the Deadwood comparison without additional training, run `python3 bench.py segment yolov8_deadwood_zero assets/weights/pretrained/yolo/YOLOv8n_both.pt`.

**Mask2Former.** Install [Mask2Former](../environments/README.md#mask2former) and run `python3 -B bench.py prepare coco`. Choose one model. EfficientNet can download its initial weights on the first run. DINOv3 requires the extra installation step in the guide.

| Model | Training command | Output under `work/runs/` |
|---|---|---|
| EfficientNet | `python3 bench.py train m2f_effnet` | `cwd_m2f_effnet_AtoB/best.pth` |
| DINOv3 | `python3 bench.py train m2f_dinov3` | `cwd_m2f_dinov3_AtoB/best.pth` |

Use [segment](inference.md#segmentation-and-height-models) to score these checkpoints.

## Height fusion

Install [YOLO](../environments/README.md#yolo), use the same starting weights as [YOLO11n](#yolo11n) and install the [paired overlays](datasets.md#height-inputs). Prepare your chosen height source once. Allow about 1.6 GiB of additional disk space per source.

| Height source | Preparation | Early fusion | Gated cross-attention |
|---|---|---|---|
| LiDAR | `python3 bench.py prepare obb kc` | `python3 bench.py train early_kc --seed 0` | `python3 bench.py train xattn_kc --seed 0` |
| Surface height minus terrain height | `python3 bench.py prepare obb dsmdtm` | `python3 bench.py train early_dsmdtm --seed 0` | `python3 bench.py train xattn_dsmdtm --seed 0` |

Find the trained weights under `work/runs/overlay/` and run [fusion-eval](inference.md#segmentation-and-height-models).

## SAM2

This baseline gives SAM2 the verified boxes to measure mask quality when the log location is known. It needs [SAM2 and its checkpoint](../environments/README.md#sam2), CUDA and the [YOLO environment](../environments/README.md#yolo) for scoring. It requires no training.

```bash
python3 -B bench.py sam-predict B,ACC,deadtree_all
CWD_SAM="$PWD/work/sam_preds" python3 -B bench.py sam-eval
```

For a pipeline that detects boxes before generating masks, use [new images](inference.md#new-images).

## Repeat runs

A seed controls the random choices made during training. Use seeds 0 through 4 for the paper's detection and fusion comparisons. Table 3 uses seed 1 for YOLO11n-Seg and a single run for each Mask2Former and YOLOv8 model. Mask2Former accepts seed 0 only. The launcher protects existing training runs. Keep the checkpoints and reports for each run separate. See [protocol notes](reproduction.md#labels-and-protocols) before comparing new results with the paper.
