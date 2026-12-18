# Evaluate predictions

Install the [CPU scoring packages](../environments/README.md#score-saved-predictions) or use the existing YOLO environment. You need the benchmark labels and your [prediction files](custom_models.md). Saved JSON predictions can be scored without a GPU or model weights.

**Try it first.** Run `python3 -B examples/quickstart.py`. The example makes two synthetic tiles and scores perfect predictions. Expect box AP50, mask AP50 and IoU_box of 1.0.

## Choose the threshold

For a new comparison, supply predictions on Woodfin A validation using `--validation`. CWDBench selects a confidence threshold on the 40 held-out tiles and applies it to the test site. Keep the same validation file for every site. Export low-confidence predictions too, since average precision uses the ranked predictions.

If you already chose a threshold on validation data, replace `--validation FILE` with `--conf VALUE`. Use one option per command. Keep the test labels out of threshold and checkpoint selection.

## Score boxes

```bash
python3 -B bench.py evaluate \
  --validation work/preds/boxes_val.json \
  --pred work/preds/boxes_B.json \
  --gt-flight B --save boxes_B.json
```

This selects the threshold that maximizes detection F1 at an overlap of 0.50 on validation. Use `ACC` or `deadtree_all` with the matching prediction file for the other full-tile tests. For NC, follow the [crop and merge steps](inference.md#nc-aerial-imagery).

You can also use the `.pkl` files produced by `bench.py predict` or a YOLO detector `.pt` checkpoint with the YOLO environment. Load pickle files and checkpoints only from trusted sources.

## Score masks

```bash
python3 -B bench.py evaluate-masks \
  --validation work/preds/masks_val.json \
  --pred work/preds/masks_B.json \
  --gt-flight B --save masks_B.json
```

The scorer uses the [same calculation as the built-in segmentation models](../models/segmentation/seg_protocol.py). It chooses the threshold that maximizes mean `F_box` on validation, testing values from 0.05 to 0.70 in steps of 0.025. Mask AP uses up to 150 predictions per tile ranked by confidence. Mask recovery uses all predictions meeting the chosen threshold. The supported test sites are `B`, `ACC` and `deadtree_all`. NC has no mask labels.

## Read the results

Reports go to `work/metrics/` when you pass `--save`. Use a distinct filename for each model, seed and test site. Higher scores indicate better agreement with the labels.

| Question | Output field | Meaning |
|---|---|---|
| Did the predicted box overlap a labeled log? | `detection.iou.AP25` and `AP50` | Average precision at 25% and 50% intersection over union |
| How many logs did the detector find? | `detection.iou.P`, `R` and `F1` | Precision, recall and their harmonic mean at the selected threshold |
| Did the detector find the right log and cover its length? | `correspondence.obb.F_inst` and `F_line` | Instance F1 and average centerline F1 for matched pairs |
| How accurate are the individual masks? | `mAP25` and `mAP50` | Average precision based on mask overlap at 25% and 50% |
| How much of each labeled log was recovered? | `IoU_box` | Mean overlap between predicted and labeled log pixels inside each reference box |
| Which threshold was used? | `params.conf_thres` for boxes or `cstar` for masks | The confidence cutoff used for threshold-dependent scores |

Compare with [Table 1](../results/tables/table1.md) for detectors, [Table 2](../results/tables/table2.md) for height fusion and [Table 3](../results/tables/table3.md) for segmentation. The original experiments used some different labels and threshold rules. See [reproduction notes](reproduction.md#labels-and-protocols) before drawing conclusions from small differences.

## Score a separate labeled dataset

Pass `--tiles-dir` pointing to a folder of LabelMe JSON files. Use `obb_ref` oriented rectangles for boxes and `cwd` polygons for masks. Fragments of one instance share a group ID. Keep the prediction JSON outside the labels folder. Here is a repeatable example using files created by the quick start.

```bash
python3 -B examples/quickstart.py
python3 -B bench.py evaluate-masks --tiles-dir work/examples/quickstart/labels \
  --pred work/examples/quickstart/masks.json --conf 0.5 --save custom_masks.json
```

If you see a missing-tile error, check the site name, restore any skipped empty lists and compare the filenames with the [split index](../assets/inputs/tiles/main_dataset.csv). Run `python3 -B bench.py audit-data` to check the benchmark installation.
