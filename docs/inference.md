# Run predictions

**Have a trained detector?** Choose the input below. If you already have prediction files, go straight to [evaluation](evaluation.md).

| Input | Command | Output |
|---|---|---|
| New PNG tiles without labels | `prelabel` | Editable boxes and optional masks |
| Labeled benchmark tiles | `predict` | A prediction file for one site |
| A trained segmentation or height model | `segment` or `fusion-eval` | Benchmark scores |
| A large georeferenced image | `geotiff` or `tile-mosaic` | Map predictions or smaller tiles |

Run commands from the folder containing `bench.py`. Install [YOLO](../environments/README.md#yolo) or the [detector you trained](../environments/detectors.md). Use a trusted checkpoint trained for log detection. The examples use the output of [training YOLO11n](baselines.md#yolo11n). If you received a checkpoint separately, set `weights` to its location.

## New images

Put PNGs in `work/new_site/rgb/images/`. Try two images on a CPU first.

```bash
weights=work/runs/yolo11n_AtoB_s0/weights/best.pt
python3 -B bench.py prelabel --model yolo11n --checkpoint "$weights" \
  --tiles-dir work/new_site/rgb/images --out work/new_site/trial \
  --boxes-only --device cpu --limit 2
```

Inspect `work/new_site/trial/boxes/`. Each tile has a LabelMe JSON file, even if no logs were found. Remove `--limit 2` to process every tile and use a new output folder. Use `--device cuda` for GPU inference. The seven other detectors require CUDA.

For masks, install [SAM2](../environments/README.md#sam2) and its checkpoint, then run the command without `--boxes-only`. The `review/` folder contains the combined labels. The [annotation guide](annotation.md) explains how to correct boxes first, generate masks and review them with canopy height overlays.

For a GeoTIFF, follow [image preparation](annotation.md#1-prepare-the-images) to make PNGs. For direct map inference, install the [geometry packages](../environments/README.md#geometry) and see `python3 bench.py geotiff --help` or `python3 bench.py mosaic --help`.

## Benchmark images

Install the [dataset](datasets.md) and [scoring packages](../environments/README.md#score-saved-predictions). YOLO already includes those packages. The [detector example](../examples/run_detector.sh) generates both prediction files and scores Woodfin B.

```bash
bash examples/run_detector.sh yolo11n work/runs/yolo11n_AtoB_s0/weights/best.pt B 0
```

The arguments are the model name, checkpoint, test site and training seed. Use `B`, `ACC` or `deadtree_all`. The seed identifies a training run. Supply the checkpoint from that run. Reusing a model, site and seed replaces its prediction files and report.

To run the steps separately, use the same checkpoint for both sites.

```bash
weights=work/runs/yolo11n_AtoB_s0/weights/best.pt
python3 -B bench.py predict yolo11n A "$weights" --seed 0
python3 -B bench.py predict yolo11n B "$weights" --seed 0
python3 -B bench.py evaluate --validation work/preds/yolo11n_A_s0.pkl \
  --pred work/preds/yolo11n_B_s0.pkl --gt-flight B --save yolo11n_B_s0.json
```

Prediction covers all 278 Woodfin A tiles. Only the 40 validation tiles select the confidence threshold. Look for `GT: flight B (259 tiles)` and open `work/metrics/yolo11n_B_s0.json`. For a different detector, replace `yolo11n` with its [model name](baselines.md#other-detectors) and use its matching checkpoint.

### NC aerial imagery

NC has five large tiles with box labels only. The paper uses 80 overlapping crops. Run the Woodfin example above first, then reuse its validation threshold. Install [YOLO](../environments/README.md#yolo) for crop preparation.

```bash
weights=work/runs/yolo11n_AtoB_s0/weights/best.pt
threshold=$(python3 -c 'import json; print(json.load(open("work/metrics/yolo11n_B_s0.json"))["params"]["conf_thres"])')
python3 -B bench.py prepare nc
python3 -B bench.py predict yolo11n NC_sliced "$weights"
python3 -B bench.py merge-nc work/preds/yolo11n_NC_sliced_s0.pkl --conf "$threshold"
```

The merger maps predictions back to the original tiles and removes overlapping detections. Historical results used 0.25 for correspondence. See the [protocol notes](reproduction.md#labels-and-protocols).

## Segmentation and height models

Choose the command matching your [training run](baselines.md). The segmentation commands select the threshold on Woodfin A and write per-site JSON reports for B, ACC and DeadTrees under `work/metrics/`.

```bash
python3 -B bench.py segment yolo work/runs/yolo11n_seg_s1/weights/best.pt --seed 1
python3 -B bench.py segment m2f_effnet work/runs/cwd_m2f_effnet_AtoB/best.pth
```

Height fusion requires paired overlays. The command below prints scores for B and ACC with and without the height input.

```bash
python3 -B bench.py fusion-eval xattn_kc work/runs/overlay/ov_xattn_kcp020_posbias_obb_s0/weights/best.pt
```

To evaluate SAM2 using the verified boxes, follow the [SAM2 baseline](baselines.md#sam2). To score masks from another model, see [custom predictions](custom_models.md#instance-masks).
