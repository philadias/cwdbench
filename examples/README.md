# Runnable examples

Start in the repository folder containing `bench.py`. All outputs below stay in `work/`.

## Try the scorers

Install the [CPU scoring packages](../environments/README.md#score-saved-predictions) or use the YOLO environment. Run the [small example](quickstart.py).

```bash
python3 -B examples/quickstart.py
```

It creates one labeled log and one empty tile. It then scores deliberately perfect boxes and masks. You should see `Example passed` with box AP50, mask AP50 and IoU_box of 1.0. This checks the installation and file formats. The scores say nothing about model accuracy.

| Inspect | Location |
|---|---|
| LabelMe annotations | `work/examples/quickstart/labels/` |
| Box and mask predictions | `work/examples/quickstart/boxes.json` and `masks.json` |
| Reports | `work/metrics/example_boxes.json` and `example_masks.json` |

## Run an existing detector

With [data](../docs/datasets.md), [the model packages](../environments/README.md), a CUDA GPU and a trained checkpoint, run [the detector script](run_detector.sh). Replace the path with your own checkpoint.

```bash
bash examples/run_detector.sh yolo11n work/runs/yolo11n_AtoB_s0/weights/best.pt B 0
```

This predicts on Woodfin A and B, chooses a threshold on A validation and scores B. Look for `work/metrics/yolo11n_B_s0.json`. See [inference](../docs/inference.md) for other sites or new images.

## Use your own predictions

The [custom model guide](../docs/custom_models.md) shows the box and mask formats. If your model produces NumPy masks, use [export_masks.py](export_masks.py) to convert them to JSON without losing pixel detail. Then run [evaluation](../docs/evaluation.md).
