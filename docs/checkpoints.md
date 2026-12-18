# Choose a checkpoint

You can [rebuild the tables](../README.md#quick-start) without downloading weights. For training, see the [starting weights](baselines.md). We will post separate public download links for the full collection in the [Model weights section](../README.md#model-weights).

## Seven recommended checkpoints

Choose a model by task. The paths and sizes below describe the original files in the [full inventory](../assets/manifests/weights.json). Inference exports may be smaller.

| Task | Path under `assets/weights/` | MiB |
|---|---|---:|
| Generate oriented boxes for [new images](annotation.md) with YOLO11n | `detection/yolo11n/seed_0/best.pt` | 5.63 |
| Predict masks directly with the YOLO11n-Seg run in Table 3 | `segmentation/yolo11n_seg/seed_1/best.pt` | 5.81 |
| Compare with the fine-tuned YOLOv8n-Seg baseline | `segmentation/yolov8_normal_ft/best.pt` | 6.55 |
| Evaluate gated fusion with high-resolution height data | `chm_fusion/xattn_kc/seed_0/best.pt` | 8.25 |
| Evaluate gated fusion with the DSM–DTM overlay | `chm_fusion/xattn_dsmdtm/seed_0/best.pt` | 8.25 |
| Recreate the [Figure 8 examples](../results/figures/README.md) with the original model | `chm_fusion/figure_8/seed_0/best.pt` | 8.25 |
| Run Oriented R-CNN with the [patched detector framework](../environments/README.md#detector-source-paths) | `detection/oriented_rcnn/seed_0/epoch_72.pth` | 314.99 |

For boxes followed by SAM2 masks, the [annotation workflow](annotation.md) also needs `pretrained/sam2/sam2_hiera_large.pt`. For boxes alone, add `--boxes-only` to the prelabel command. LabelMe review works without any model files.

Seed 0 is a convenient example for detection and height fusion. [Tables 1 and 2](reproduction.md) aggregate five seeds. A single checkpoint cannot reproduce those averages. Table 3 uses seed 1 for YOLO11n-Seg. The Figure 8 model predates the positional bias in the Table 2 gated HR model.

## Check a single file

For an inference export, follow the installation instructions and use the checksum included with its download. For an original checkpoint, place the file under `assets/weights/` and compare the output of the following command with the matching `sha256` field in [weights.json](../assets/manifests/weights.json).

```bash
sha256sum assets/weights/detection/yolo11n/seed_0/best.pt
```

Use `python3 -B bench.py bundle check weights --local` only when you have all 116 original files. Follow the [model commands](commands.md) for the required data and environments.
