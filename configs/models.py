"""Paper order and on-disk run identifiers."""
DETECTORS = {
    "yolo11n": ("YOLO11n", "yolo11n_cA", "cu121"),
    "rtmdet": ("RTMDet-R", "rtmdet_r_cwd_cA", "mmyolo"),
    "o2": ("O²-RT-DETR", "o2_rtdetr_cwd_cA", "ai4rs"),
    "of": ("OrientedFormer", "orientedformer_cwd_cA", "ai4rs"),
    "redet": ("ReDet", "redet_cwd_cA", "striprcnn"),
    "oriented_rcnn": ("Oriented R-CNN", "oriented_rcnn_cwd_cA", "striprcnn"),
    "strip_rcnn": ("Strip R-CNN", "strip_rcnn_cwd_cA", "striprcnn"),
    "lsknet": ("LSKNet-S", "lsknet_cwd_cA", "striprcnn"),
}
FUSION = {
    "early_dsmdtm": ("Early DSM–DTM", "early_dsmdtm"),
    "early_kc": ("Early HR", "early_kc"),
    "xattn_dsmdtm": ("Gated X-Attn DSM–DTM", "xattn_dsmdtm"),
    "xattn_kc": ("Gated X-Attn HR", "xattn_kcp020_posbias"),
}
MASKS = {
    "m2f_effnet": "Mask2Former EfficientNet",
    "m2f_dinov3": "Mask2Former DINOv3",
    "yolov8_normal_ft": "YOLOv8n-Seg",
    "yolov8_deadwood_zero": "YOLOv8n-Seg Deadwood zero-shot",
    "yolov8_deadwood_ft": "YOLOv8n-Seg Deadwood fine-tuned",
    "yolo": "YOLO11n-Seg (seed 1)",
    "sam_argmax": "SAM argmax (oracle boxes)",
    "sam_logness": "SAM logness (oracle boxes)",
}
SITES = {"A": "B", "ACC": "ACC", "deadtree_all": "DeadTrees", "ncsliced": "NC"}
