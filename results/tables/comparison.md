# Comparison with CWD_WACV27.pdf

Each mean and population standard deviation counts separately. Values are rounded to three decimals.

| Table | Row | Statistic | Paper | Rebuilt |
|---|---|---|---|---|
| 1 | B · YOLO11n | Finst SD | 0.014 | 0.015 |
| 1 | B · OrientedFormer | AP25 mean | 0.541 | 0.540 |
| 1 | B · OrientedFormer | Finst SD | 0.005 | 0.004 |
| 1 | B · ReDet | Pinst SD | 0.010 | 0.009 |
| 1 | B · Oriented R-CNN | P mean | 0.504 | 0.503 |
| 1 | B · Oriented R-CNN | Rinst mean | 0.689 | 0.688 |
| 1 | B · Strip R-CNN | P mean | 0.504 | 0.503 |
| 1 | B · LSKNet-S | AP50 mean | 0.363 | 0.362 |
| 1 | DeadTrees · LSKNet-S | Fline mean | 0.898 | 0.913 |
| 1 | DeadTrees · LSKNet-S | Fline SD | 0.004 | 0.002 |
| 2 | YOLO11n RGB | B Finst SD | 0.014 | 0.015 |

## Checks on run selection

- LSKNet-S old_subset (216 ground-truth boxes) gives Fline 0.898 ± 0.004.
- LSKNet-S deadtree_all (469 ground-truth boxes) gives Fline 0.913 ± 0.002.
- YOLO11n-Seg Site B AP50 for seeds 0–4 is 0.3358, 0.3587, 0.3285, 0.3226, 0.3365. Table 3 uses seed 1 on all three sites.

See [reproduction notes](../../docs/reproduction.md) for protocol limitations.
