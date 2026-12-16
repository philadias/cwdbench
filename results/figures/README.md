# Paper figure inventory

The generated panels are under `work/figures/` and are excluded from the source tree. Run `python3 bench.py figures` for the CPU plots from archived predictions. Run `python3 bench.py figures 3 7` to regenerate selected panels. `python3 bench.py compare-figures` compares RGB pixels to archived PNGs where a counterpart exists. These comparisons are with research exports. The paper also contains resized and composed graphics.

Run `python3 bench.py --bundled compare-figures` to compare the generated panels with the 19 [archived PNGs in the bundle](../../assets/manifests/references.json). The two full Figure 7 plots have no archived counterparts.

| Figure | Page | Source and status |
|---|---:|---|
| 1 | 1 | Overview. Existing examples are in `supp_sample_dataset/`. [Sample builder](../../data_preparation/sample.py) prepares candidate tiles with `prepare sample`. Each of five sample folders contains five annotation files. The exact montage layout was not recovered. |
| 2 | 4 | [Pooled geometry](../../visualization/viz_metric_capability_pooled.py). The OrientedFormer plot matched the archived PNG pixel for pixel. There were 1,431 matches with median IoU 0.591. |
| 3 | 7 | [Length and aspect ratio](../../visualization/analyze_size_aspect_f1.py). The main panel selects YOLO11n, RTMDet-R, O²-RT-DETR and Oriented R-CNN. Same dimensions as archived, with pixel differences. |
| 4 | 13 | [Coverage map](../../visualization/coverage.py). The verified SVG is in `assets/inputs/notes/dataset_coverage_map_satellite_relabeled4.svg`. A fresh render needs the two NC mosaics, the original Woodfin flight mosaics and ACC point cloud under `CWD_SHARED/DroneData/`, and an online basemap. |
| 5 | 14 | [Density](../../visualization/viz_cwd_density_flights.py). Four single-site histograms matched exactly. The NC and combined panels differed. |
| 6 | 16 | [SAM comparison](../../visualization/viz_sam_logness.py) regenerated from the two oracle mask caches. The comparison plot matched exactly. Panels (a) and (b) need the original diagram artwork. |
| 7 | 21 | [Full length and aspect panels](../../visualization/analyze_size_aspect_f1.py). Both eight-detector plots were generated. Separate filenames protect the four-detector Figure 3 panels. No corresponding standalone eight-detector PNG was available for direct comparison. |
| 8 | 22 | [CHM examples](../../visualization/viz_chm_help_hurt.py). `figures 8` scans ACC and Site B with `ov_xattn_kcp020_obb_s0`. `chm-examples` and `chm-recovered` export individual crops. Both regenerated grids matched the archived PNGs pixel for pixel, including two ACC examples and four Site B examples. The exact paper composition is separate. |
| 9–12 | 23–26 | [OBB examples](../../visualization/viz_metric_views_obb.py). The four selected tiles are pinned in [the registry](../../scripts/figures.py). Regenerated PNGs measured 1824 × 1937 versus 1825 × 1937 for the archived exports. |
| 13–15 | 27–29 | [Segmentation examples](../../visualization/viz_metric_views_seg.py). All three regenerated plots matched the archived PNG pixels. They use cached masks, scored proposals, selected tile IDs and archived thresholds. |

The example plots illustrate individual acceptance decisions. They do not compute the ranked AP statistics in the tables. In the segmentation visualization the recovery panel highlights union masks at IoUbox ≥ 0.30. Table 3 reports mean IoUbox over instances.

The [registry](../../scripts/figures.py) excludes Figures 4 and 8 from the default batch because they involve a network basemap or checkpoint inference. None of the rendering commands updates the manuscript.
