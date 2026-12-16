# Table 3 · Segmentation

Saved metrics. See [comparison](comparison.md) for differences from the paper.

| Model | B mAP25 | B mAP50 | B IoU_box | ACC mAP25 | ACC mAP50 | ACC IoU_box | DeadTrees mAP25 | DeadTrees mAP50 | DeadTrees IoU_box |
|---|---|---|---|---|---|---|---|---|---|
| Mask2Former EfficientNet | 0.072 | 0.013 | 0.126 | 0.107 | 0.030 | 0.184 | 0.048 | 0.006 | 0.069 |
| Mask2Former DINOv3 | 0.087 | 0.011 | 0.269 | 0.118 | 0.027 | 0.323 | 0.063 | 0.002 | 0.224 |
| YOLOv8n-Seg | 0.505 | 0.332 | 0.481 | 0.463 | 0.357 | 0.580 | 0.367 | 0.200 | 0.450 |
| YOLOv8n-Seg Deadwood zero-shot | 0.155 | 0.080 | 0.457 | 0.163 | 0.079 | 0.437 | 0.198 | 0.114 | 0.486 |
| YOLOv8n-Seg Deadwood fine-tuned | 0.491 | 0.290 | 0.525 | 0.381 | 0.276 | 0.585 | 0.349 | 0.207 | 0.498 |
| YOLO11n-Seg (seed 1) | 0.555 | 0.359 | 0.501 | 0.561 | 0.420 | 0.585 | 0.408 | 0.205 | 0.443 |
| SAM argmax (oracle boxes) | 0.944 | 0.838 | 0.704 | 0.964 | 0.899 | 0.738 | 0.957 | 0.884 | 0.755 |
| SAM logness (oracle boxes) | 0.945 | 0.821 | 0.745 | 0.983 | 0.926 | 0.807 | 0.971 | 0.949 | 0.850 |
