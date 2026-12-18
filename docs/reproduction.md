# Reproduction notes

## What the evidence establishes

`python3 bench.py verify --live` checks the SHA-256 of `CWD_WACV27.pdf` and extracts the printed numbers on pages 6–8. It compares them with [paper.json](../results/evidence/paper.json), and checks [observations.json](../results/evidence/observations.json) against the original metrics and logs. Offline verification checks the included snapshot and generated tables. A successful check means the evidence and reports are consistent. The [paper comparison](../results/tables/comparison.md) lists every discrepancy.

| Table | Exact printed scalar matches | Evidence |
|---|---:|---|
| 1. Detection | 566 / 576 | Eight detectors × four evaluation settings × five seeds |
| 2. Height fusion | 71 / 72 | RGB baseline from Table 1 plus 80 logged evaluations |
| 3. Segmentation | 72 / 72 | Eight models × three sites, with all five YOLO11n seeds retained |
| Total | 709 / 720 | Means and standard deviations counted separately |

Eight differences in Table 1 and the repeated RGB baseline difference in Table 2 are 0.001. Their cause is unconfirmed. The other two values are the mean and standard deviation for LSKNet-S DeadTrees Fline. The older 216-box subset gives **0.898 ± 0.004**, matching the paper. Using the same 469-box set as the rest of that row gives **0.913 ± 0.002**. The rebuilt table uses the full set. Both sets remain in the evidence.

### File formats and selection

The first field of each observation identifies its source relative to a configured directory. Remaining fields use the following order.

- Detection records contain AP25, AP50, P, R, F1, Pinst, Rinst, Finst, Fline, ground-truth count and confidence. Missing metadata stays null. The five `old_subset` records are diagnostic only.
- Fusion records contain AP50 and Finst from individual `RESULT` lines in `eval_5seed_results.txt` and `eval_5seed_results2.txt`. The second log supplies gated HR with positional bias. The historical tag `A100` was retained by the full-flight launcher. CHM-disabled early fusion uses a constant 114 overlay. Gated fusion switches off the residual. The DSM–DTM runs use the LiDAR overlay for Woodfin A validation, as in the original experiments.
- Mask records contain mask AP25, mask AP50, IoUbox and instance count. The archived YOLO11n row matches seed 1 on all three sites. This seed also has the highest Site B AP50 of the five. Treat this as a single selected run. The files alone cannot establish when the seed was selected. Report all seeds for a new comparison. SAM receives ground-truth boxes and is an oracle comparison.

Means and population standard deviations use Python's `statistics` module on the available precision for each observation. Values are displayed to three decimals. The benchmark table inputs are frozen separately from any new measurements.

## Labels and protocols

| Paper label | Folder | Usable tiles | OBBs | Grouped masks |
|---|---|---:|---:|---:|
| Woodfin A, train | A | 238 | 5,956 | 5,892 |
| Woodfin A, validation | A | 40 | 1,414 | 1,417 |
| Woodfin B, test | B | 259 | 1,827 | 1,839 |
| ACC | ACC | 97 | 298 | 297 |
| DeadTrees | deadtree_all | 75 | 469 | 467 |
| NC | NC | 5 | 435 | 0 |
| Total | | 714 | 10,399 | 9,912 |

The current split excludes tiles containing `bad_image` and reserves row `r05` of Woodfin A for validation. NC uses 342-pixel native windows overlapping by 96 pixels, 80 crops in total. The merger adds the crop offsets, applies a confidence floor of 0.05 and uses rotated NMS at 0.3. NC figure predictions and the sliced benchmark are separate artifacts.

**Site B labels have changed.** All 40 archived detector records count 1,840 ground-truth boxes. The current labels have 1,827. Eight archived tiles now carry `bad_image`. The archived YOLO export has 1,854 boxes over 267 tiles. The DOTA export has 1,840 on 267 tiles, including five retained tiles whose counts differ from current labels. The [affected tile list](../results/evidence/site_b_labels.csv) records differences in counts only. Blank cells mean exclusion from the current set. Coordinates can also differ on tiles with the same counts.

`python3 bench.py replay` uses the archived YOLO11n seed-0 polygon predictions with the legacy threshold policy. Site B AP50 was 0.266108 in the saved metrics, 0.247093 with the DOTA text export and 0.269888 with current labels. The DOTA box count alone cannot identify the original label snapshot. Keep the original runs and labels until an exact snapshot or a new controlled evaluation is available.

**Operating point.** The archived evaluator selected box P/R/F1 at the best F1 on the evaluated predictions. The passed threshold controlled correspondence. NC used 0.25 for correspondence. New evaluations apply one threshold to both blocks. Supply a validation prediction file to select it on the 40 held-out tiles, or supply an explicit confidence. AP still uses the ranked curve. `--legacy-best-f1` is available for historical comparisons.

**Mask2Former.** The archived COCO files used all 278 Woodfin A images for training and all 259 Woodfin B images for validation. This created a risk of selecting checkpoints on test data. The original segmentation evaluator also chose the mask recovery threshold using all of Woodfin A. The current code uses 238 Woodfin A tiles for training and 40 for validation and threshold selection. Woodfin B is reserved for testing. These changes need a fresh experiment before comparing the new protocol with the original results.

## Executed checks

- Rebuilt the four training data formats and generated 80 NC crops. Tested the empty-prediction merger.
- Ran the standard-library tests with the archive disconnected. Loaded both Mask2Former checkpoint state dictionaries strictly and read a COCO validation sample with each model’s loader in offline mode.
- Loaded seven detector configs in MMCV/MMEngine and both Mask2Former YAMLs with their training environment. Checked the fusion model with both inputs on four Table 2 seed-0 checkpoints and the older Figure 8 checkpoint.
- Ran the geometry and metric self-tests, including threshold edge cases. Ran real YOLO11n CPU inference on two ACC images. Evaluated all 97 ACC tiles from cached predictions. Legacy AP50 was 0.484758 versus 0.484770 in the saved run.
- Recomputed both SAM rows on ACC from cached masks. All six Table 3 entries matched at the displayed precision. For example logness IoUbox was 0.806779 versus 0.807464 archived. Some unrounded values and supplementary metrics differ.
- [Figure checks](../results/figures/README.md) cover the paper panels. No full GPU training, five-seed model reevaluation or raw imagery reconstruction was performed.
