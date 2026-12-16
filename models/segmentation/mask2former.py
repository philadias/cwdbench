"""Mask2Former instance training with EfficientNet-B4 or DINOv3-B."""
import argparse
import logging
import math
import os
import time

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import (
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
)

try:
    import wandb
except ImportError:
    wandb = None

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
#  EfficientNet — default feature strides by backbone name
# ════════════════════════════════════════════════════════════════

# Maps timm EfficientNet variant name prefixes → default (out_indices, feature_strides).
# All standard EfficientNet variants share the same pyramid structure:
#   index 0 → stride 2, index 1 → stride 4, index 2 → stride 8,
#   index 3 → stride 16, index 4 → stride 32
# We skip index 0 (stride-2) by default: it doubles GPU memory for little gain
# in Mask2Former's FPN-style decoder.
_EFFICIENTNET_DEFAULT_OUT_INDICES = [1, 2, 3, 4]
_EFFICIENTNET_DEFAULT_STRIDES     = [4, 8, 16, 32]


# ════════════════════════════════════════════════════════════════
#  DINOv3 backbone wrapper
# ════════════════════════════════════════════════════════════════

# Lookup: DINOv3 model name → (timm placeholder with matching arch, patch_size, embed_dim)
_DINOV3_ARCH_MAP = {
    "dinov3_vits16":  ("vit_small_patch16_224",  16,  384),
    "dinov3_vitb16":  ("vit_base_patch16_224",   16,  768),
    "dinov3_vitl16":  ("vit_large_patch16_224",  16, 1024),
    "dinov3_vitg16":  ("vit_giant_patch16_224",  16, 1408),
    "dinov3_vits14":  ("vit_small_patch14_224",  14,  384),
    "dinov3_vitb14":  ("vit_base_patch14_224",   14,  768),
    "dinov3_vitl14":  ("vit_large_patch14_224",  14, 1024),
}


class DINOv3Backbone(nn.Module):
    """Wraps a DINOv3 ViT (loaded via ``torch.hub``) so that it behaves
    like a timm ``features_only=True`` model: calling it returns a list
    of ``(B, C, H', W')`` feature tensors extracted at ``out_indices``.

    Parameters
    ----------
    repo_dir     : str   – local path to the DINOv3 repo
    model_name   : str   – hub entry-point name  (e.g. ``dinov3_vitl16``)
    weights_path : str   – path to ``.pth`` checkpoint
    out_indices  : list   – block indices whose output to capture
    img_size     : int   – expected input resolution (for pos-embed interp)
    """

    def __init__(
        self,
        repo_dir: str,
        model_name: str,
        weights_path: str,
        out_indices: list[int] = (5, 11, 17, 23),
        img_size: int = 512,
        feature_strides: list[int] | None = None,
    ):
        super().__init__()
        self.out_indices = list(out_indices)

        logger.info(f"Loading DINOv3 ({model_name}) from {repo_dir}")
        logger.info(f"  weights: {weights_path}")
        self.model = torch.hub.load(
            repo_dir,
            model_name,
            source="local",
            pretrained=False,
        )
        # Torch Hub caches a second copy even for file URLs. Read local weights directly.
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

        self.embed_dim = self.model.embed_dim
        ps = getattr(self.model, "patch_size", None)
        if ps is None:
            ps = self.model.patch_embed.patch_size
        self.patch_size = ps[0] if isinstance(ps, (tuple, list)) else ps

        n_blocks = len(self.model.blocks)
        for idx in self.out_indices:
            if idx >= n_blocks:
                raise ValueError(
                    f"out_indices contains {idx} but backbone only has "
                    f"{n_blocks} blocks (0-{n_blocks - 1})"
                )

        if feature_strides is not None:
            self.feature_strides = list(feature_strides)
        else:
            self.feature_strides = [self.patch_size] * len(self.out_indices)
        self._scale_factors = [
            self.patch_size / s for s in self.feature_strides
        ]

        self._features: dict[int, torch.Tensor] = {}
        for idx in self.out_indices:
            self.model.blocks[idx].register_forward_hook(self._make_hook(idx))

        logger.info(
            f"  arch: embed_dim={self.embed_dim}, patch_size={self.patch_size}, "
            f"blocks={n_blocks}, out_indices={self.out_indices}"
        )
        logger.info(
            f"  feature pyramid: strides={self.feature_strides}, "
            f"scale_factors={self._scale_factors}"
        )

    def _make_hook(self, idx: int):
        def _hook(module, inp, out):
            self._features[idx] = out
        return _hook

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        B, C, H, W = x.shape
        h = H // self.patch_size
        w = W // self.patch_size
        n_patches = h * w

        self.model.forward_features(x)
        norm = self.model.norm

        features = []
        for i, idx in enumerate(self.out_indices):
            feat = self._features[idx]
            if isinstance(feat, tuple) or isinstance(feat, list):
                feat = feat[0]
            if feat.shape[1] != n_patches:
                feat = feat[:, -n_patches:, :]
            feat = norm(feat)
            feat = (
                feat.reshape(B, h, w, -1)
                    .permute(0, 3, 1, 2)
                    .contiguous()
            )
            scale = self._scale_factors[i]
            if scale != 1.0:
                target_h = int(h * scale)
                target_w = int(w * scale)
                feat = F.interpolate(
                    feat, size=(target_h, target_w),
                    mode="bilinear", align_corners=False,
                )
            features.append(feat)

        self._features.clear()
        return features


# ════════════════════════════════════════════════════════════════
#  CLI & configuration
# ════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Train Mask2Former + EfficientNet/DINOv3 for CWD instance segmentation"
    )
    p.add_argument("--cfg", type=str, required=True, help="Path to YAML config")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ════════════════════════════════════════════════════════════════
#  Augmentations  (albumentations)
# ════════════════════════════════════════════════════════════════

def get_train_transforms(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
    ])


def get_val_transforms(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
    ])


# ════════════════════════════════════════════════════════════════
#  Dataset  (COCO-format)
# ════════════════════════════════════════════════════════════════

class CWDInstanceDataset(Dataset):
    """COCO-format dataset for single-class CWD instance segmentation.

    Expects a COCO JSON with:
      • images      – [{id, file_name, height, width}, …]
      • annotations – [{id, image_id, category_id, segmentation, …}, …]
      • categories  – [{id, name}, …]   (at least one entry for "cwd")

    Returns
    -------
    image      : np.ndarray  float32 (H, W, 3)  — ImageNet-normalised
    inst_map   : np.ndarray  int32   (H, W)      — 0 = background, 1…N = instances
    inst2class : dict  {instance_id → model_label}   (all → 0 for single-class)
    """

    def __init__(self, img_dir: str, ann_file: str, transforms=None):
        self.img_dir = img_dir
        self.coco = COCO(ann_file)
        self.transforms = transforms

        self.cat_id_to_label = {cid: 0 for cid in self.coco.getCatIds()}
        self.img_ids = sorted(self.coco.getImgIds())
        logger.info(f"Dataset: {len(self.img_ids)} images from {ann_file}")

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]

        img_path = os.path.join(self.img_dir, img_info["file_name"])
        image = np.array(Image.open(img_path).convert("RGB"))  # uint8 HWC

        ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)

        h, w = image.shape[:2]
        inst_map = np.zeros((h, w), dtype=np.int32)
        inst2class = {}

        for i, ann in enumerate(anns, start=1):
            mask = self.coco.annToMask(ann)
            if mask.shape != (h, w):
                from PIL import Image as _Img
                mask = np.array(
                    _Img.fromarray(mask).resize((w, h), resample=0)
                )
            if mask.sum() == 0:
                continue
            inst_map[mask > 0] = i
            inst2class[i] = self.cat_id_to_label.get(ann["category_id"], 0)

        if self.transforms:
            out = self.transforms(image=image, mask=inst_map)
            image = out["image"]
            inst_map = out["mask"]

        # Drop any instance IDs that became zero-pixel after augmentation
        # (e.g. cropped out or collapsed by resize). np.unique only returns
        # IDs that actually appear in the transformed mask.
        remaining = set(np.unique(inst_map).tolist()) - {0}
        inst2class = {k: inst2class[k] for k in remaining if k in inst2class}

        return image, inst_map, inst2class


def _collate_fn(batch):
    images, inst_maps, inst2class_list = zip(*batch)
    return list(images), list(inst_maps), list(inst2class_list)


def build_dataloaders(cfg: dict):
    img_size = cfg["data"]["img_size"]
    bs = cfg["trainer"]["batch_size"]
    nw = cfg["data"].get("num_workers", 4)

    train_ds = CWDInstanceDataset(
        img_dir=cfg["data"]["train_img_dir"],
        ann_file=cfg["data"]["train_ann_file"],
        transforms=get_train_transforms(img_size),
    )
    val_ds = CWDInstanceDataset(
        img_dir=cfg["data"]["val_img_dir"],
        ann_file=cfg["data"]["val_ann_file"],
        transforms=get_val_transforms(img_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        collate_fn=_collate_fn,
        pin_memory=True,
        drop_last=True,
        persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        collate_fn=_collate_fn,
        pin_memory=True,
        drop_last=False,
        persistent_workers=nw > 0,
    )
    return train_loader, val_loader


# ════════════════════════════════════════════════════════════════
#  Model
# ════════════════════════════════════════════════════════════════

def _build_efficientnet_model(
    cfg: dict,
    mcfg: dict,
    img_size: int,
    out_indices: list,
    num_queries: int,
    no_obj_w: float,
):
    """Build Mask2Former with an EfficientNet backbone from timm.

    EfficientNet with ``features_only=True`` produces a genuine multi-scale
    feature pyramid (unlike ViT backbones), so Mask2Former's deformable-attention
    pixel decoder can leverage proper spatial hierarchies.

    The backbone is loaded directly by HuggingFace's ``TimmBackbone`` adapter
    (``use_timm_backbone=True``), which inspects the output channels via
    ``backbone.feature_info`` and sets up the FPN projections automatically.

    Parameters
    ----------
    out_indices     : block / stage indices to extract (default: [1, 2, 3, 4])
    feature_strides : spatial strides matching ``out_indices`` (default: [4, 8, 16, 32])
    backbone        : timm model name (default: "efficientnet_b4")
    backbone_weights: ``"pretrained"`` (default) to use timm ImageNet weights,
                      or an absolute path to a local ``.pth`` checkpoint.
                      Supported local checkpoint formats: raw state-dict,
                      or dicts with a ``"model"``, ``"state_dict"``, or ``"backbone"``
                      key wrapping the state-dict.
    """
    backbone_name = mcfg.get("backbone", "efficientnet_b4")

    # backbone_weights controls weight initialisation:
    #   "pretrained"  (default) → timm downloads ImageNet pretrained weights
    #   "/path/to/weights.pth"  → load from a local checkpoint file
    backbone_weights = mcfg.get("backbone_weights", "pretrained")
    load_from_local = (
        backbone_weights is not None and backbone_weights != "pretrained"
    )

    # Feature strides: allow explicit override in config, else use defaults.
    feat_strides = mcfg.get(
        "feature_strides",
        _EFFICIENTNET_DEFAULT_STRIDES[: len(out_indices)],
    )
    if len(feat_strides) != len(out_indices):
        raise ValueError(
            f"feature_strides length ({len(feat_strides)}) must match "
            f"out_indices length ({len(out_indices)})"
        )

    logger.info(f"EfficientNet backbone: {backbone_name}")
    logger.info(f"  out_indices={out_indices}, feature_strides={feat_strides}")
    if load_from_local:
        logger.info(f"  weights: {backbone_weights} (local path)")
    else:
        logger.info("  weights: %s", "timm" if mcfg.get("initialize_backbone", True) else "full checkpoint")

    m2f_config = Mask2FormerConfig(
        num_labels=1,
        id2label={0: "cwd"},
        label2id={"cwd": 0},
        use_timm_backbone=True,
        # When loading from a local path, skip timm's pretrained download.
        use_pretrained_backbone=not load_from_local and mcfg.get("initialize_backbone", True),
        backbone=backbone_name,
        backbone_kwargs=dict(
            in_chans=3,
            features_only=True,
            out_indices=out_indices,
        ),
        num_queries=num_queries,
        no_object_weight=no_obj_w,
        feature_strides=feat_strides,
    )

    model = Mask2FormerForUniversalSegmentation(m2f_config)
    backbone_module = model.model.pixel_level_module.encoder._backbone

    if load_from_local:
        if not os.path.isfile(backbone_weights):
            raise FileNotFoundError(
                f"backbone_weights path not found: {backbone_weights}"
            )
        state = torch.load(backbone_weights, map_location="cpu", weights_only=True)
        # Unwrap common checkpoint formats (timm saves under "model",
        # torchvision/other trainers under "state_dict").
        if isinstance(state, dict):
            for key in ("model", "state_dict", "backbone"):
                if key in state:
                    state = state[key]
                    break
        missing, unexpected = backbone_module.load_state_dict(state, strict=False)
        if missing:
            logger.warning(
                f"  Backbone local weights: {len(missing)} missing key(s) "
                f"(e.g. {missing[:3]})"
            )
        if unexpected:
            logger.warning(
                f"  Backbone local weights: {len(unexpected)} unexpected key(s) "
                f"(e.g. {unexpected[:3]})"
            )
        logger.info(f"  Loaded backbone weights from {backbone_weights}")

    return model, m2f_config, backbone_module


def _build_dinov3_model(
    cfg: dict,
    mcfg: dict,
    img_size: int,
    out_indices: list,
    patch_size: int,
    num_queries: int,
    no_obj_w: float,
):
    """Build Mask2Former and swap its timm-placeholder backbone for DINOv3."""
    d3 = mcfg["dinov3"]
    repo_dir     = d3["repo_dir"]
    model_name   = d3["model_name"]
    weights_path = d3["weights_path"]

    if "timm_equiv" in d3:
        timm_equiv = d3["timm_equiv"]
    elif model_name in _DINOV3_ARCH_MAP:
        timm_equiv, _, _ = _DINOV3_ARCH_MAP[model_name]
    else:
        raise ValueError(
            f"Unknown DINOv3 model '{model_name}'.  Either add it to "
            f"_DINOV3_ARCH_MAP or set  model.dinov3.timm_equiv  in the config "
            f"to a timm ViT with matching embed_dim / patch_size."
        )

    logger.info(f"DINOv3: using timm placeholder '{timm_equiv}' for init")

    feat_strides = mcfg.get("feature_strides", [patch_size] * len(out_indices))
    logger.info(f"DINOv3: feature_strides={feat_strides}")

    m2f_config = Mask2FormerConfig(
        num_labels=1,
        id2label={0: "cwd"},
        label2id={"cwd": 0},
        use_timm_backbone=True,
        use_pretrained_backbone=False,
        backbone=timm_equiv,
        backbone_kwargs=dict(
            img_size=img_size,
            in_chans=3,
            patch_size=patch_size,
            features_only=True,
            out_indices=out_indices,
        ),
        num_queries=num_queries,
        no_object_weight=no_obj_w,
        feature_strides=feat_strides,
    )
    model = Mask2FormerForUniversalSegmentation(m2f_config)

    dinov3_bb = DINOv3Backbone(
        repo_dir=repo_dir,
        model_name=model_name,
        weights_path=weights_path,
        out_indices=out_indices,
        img_size=img_size,
        feature_strides=feat_strides,
    )
    model.model.pixel_level_module.encoder._backbone = dinov3_bb
    backbone_module = dinov3_bb

    return model, m2f_config, backbone_module


def build_model(cfg: dict):
    """Build Mask2Former with an EfficientNet or DINOv3 backbone.

    Set ``cfg["model"]["backbone_type"]`` to one of:

    ``"efficientnet"`` (CNN — recommended for multi-scale performance)
        backbone         – timm model name  (default: efficientnet_b4)
                           Any timm-available EfficientNet variant is accepted:
                           efficientnet_b0…b7, efficientnetv2_s/m/l, etc.
        out_indices      – stage indices    (default: [1, 2, 3, 4])
        feature_strides  – matching strides (default: [4, 8, 16, 32])
        backbone_weights – ``"pretrained"`` (default) or path to local ``.pth``

    ``"dinov3"`` (``cfg["model"]["dinov3"]``):
        repo_dir        – local path to the DINOv3 repo
        model_name      – hub entry-point  (e.g. dinov3_vitl16)
        weights_path    – ``.pth`` checkpoint
        timm_equiv      – (optional) matching timm model for init
        patch_size      – ViT patch size   (default: 14)
        out_indices     – block indices    (default: [2, 5, 8, 11])

    Common parameters (``cfg["model"]``):
        num_queries      – query count     (default: 100)
        no_object_weight – ∅-class weight  (default: 0.1)
        freeze_backbone  – freeze encoder  (default: false)
        backbone_lr_scale – LR multiplier for backbone params (default: 0.1)

    Returns
    -------
    model, processor, m2f_config, backbone_module
    """
    mcfg        = cfg["model"]
    bb_type     = mcfg["backbone_type"]
    num_queries = mcfg.get("num_queries", 100)
    no_obj_w    = mcfg.get("no_object_weight", 0.1)
    img_size    = cfg["data"]["img_size"]

    if bb_type == "efficientnet":
        out_indices = mcfg.get("out_indices", _EFFICIENTNET_DEFAULT_OUT_INDICES)
        model, m2f_config, backbone_module = _build_efficientnet_model(
            cfg, mcfg, img_size, out_indices, num_queries, no_obj_w,
        )
    elif bb_type == "dinov3":
        patch_size  = mcfg.get("patch_size", 14)
        out_indices = mcfg.get("out_indices", [2, 5, 8, 11])
        model, m2f_config, backbone_module = _build_dinov3_model(
            cfg, mcfg, img_size, out_indices, patch_size, num_queries, no_obj_w,
        )
    else:
        raise ValueError(bb_type)

    processor = Mask2FormerImageProcessor(
        do_resize=False,
        do_rescale=False,
        do_normalize=False,
        ignore_index=0,
    )

    if mcfg.get("freeze_backbone", False):
        for p in backbone_module.parameters():
            p.requires_grad = False
        logger.info(f"{bb_type.upper()} backbone frozen.")

    total_p     = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters: {total_p:,} total · {trainable_p:,} trainable")

    return model, processor, m2f_config, backbone_module


# ════════════════════════════════════════════════════════════════
#  Instance-level metrics  (simple greedy matching)
# ════════════════════════════════════════════════════════════════

def from_checkpoint(config, checkpoint):
    """Restore a complete local model without fetching the timm initialization weights."""
    cfg = load_config(config)
    cfg["model"]["initialize_backbone"] = False
    model, processor, _, _ = build_model(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("model_state", "model", "model_state_dict", "state_dict"):
        if key in state:
            state = state[key]
            break
    model.load_state_dict(state, strict=True)
    return cfg, model.eval(), processor


def compute_instance_metrics(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
    iou_threshold: float = 0.5,
):
    """Greedy-match predicted + GT boolean masks. Returns (precision, recall, mean_iou)."""
    n_pred, n_gt = len(pred_masks), len(gt_masks)
    if n_pred == 0 and n_gt == 0:
        return 1.0, 1.0, 1.0
    if n_pred == 0:
        return 0.0, 0.0, 0.0
    if n_gt == 0:
        return 0.0, 0.0, 0.0

    ious = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt_masks):
            inter = np.logical_and(pm, gm).sum()
            union = np.logical_or(pm, gm).sum()
            ious[i, j] = inter / max(union, 1)

    matched_p, matched_g, matched_ious = set(), set(), []
    for idx in np.argsort(-ious.ravel()):
        pi, gi = divmod(idx, n_gt)
        if pi in matched_p or gi in matched_g:
            continue
        if ious[pi, gi] >= iou_threshold:
            matched_p.add(pi)
            matched_g.add(gi)
            matched_ious.append(ious[pi, gi])

    tp = len(matched_p)
    precision = tp / n_pred
    recall    = tp / n_gt
    mean_iou  = float(np.mean(matched_ious)) if matched_ious else 0.0
    return precision, recall, mean_iou


# ════════════════════════════════════════════════════════════════
#  train_one_epoch
# ════════════════════════════════════════════════════════════════

def train_one_epoch(
    model,
    processor: Mask2FormerImageProcessor,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    cfg: dict,
    tb_writer: SummaryWriter | None = None,
    global_step: int = 0,
):
    model.train()
    running_loss = 0.0
    n_batches = 0
    log_interval = cfg["logging"].get("log_interval", 10)
    accum_steps  = cfg["trainer"].get("gradient_accumulation_steps", 1)
    use_amp      = cfg["trainer"].get("use_amp", True)
    max_grad_norm = cfg["trainer"].get("max_grad_norm", 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    pbar = tqdm(dataloader, desc=f"Train epoch {epoch}", leave=False)
    optimizer.zero_grad(set_to_none=True)

    for i, (images, inst_maps, inst2class_list) in enumerate(pbar):
        encoded = processor.preprocess(
            images=images,
            segmentation_maps=inst_maps,
            instance_id_to_semantic_id=inst2class_list,
            return_tensors="pt",
            input_data_format="channels_last",
            do_resize=False,
            do_rescale=False,
            do_normalize=False,
        )
        pixel_values = encoded["pixel_values"].to(device)
        mask_labels  = [m.to(device) for m in encoded["mask_labels"]]
        class_labels = [c.to(device) for c in encoded["class_labels"]]

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(
                pixel_values=pixel_values,
                mask_labels=mask_labels,
                class_labels=class_labels,
            )
            loss = outputs.loss / accum_steps

        scaler.scale(loss).backward()

        if (i + 1) % accum_steps == 0 or (i + 1) == len(dataloader):
            if max_grad_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    max_grad_norm,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        running_loss += outputs.loss.item()
        n_batches += 1
        avg_loss = running_loss / n_batches
        pbar.set_postfix(
            loss=f"{avg_loss:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

        if (i + 1) % log_interval == 0:
            step = global_step + i
            with torch.no_grad():
                cls_probs = torch.softmax(
                    outputs.class_queries_logits, dim=-1
                )
                fg_prob = cls_probs[:, :, 0].mean().item()
                mstd = outputs.masks_queries_logits.std().item()
            if tb_writer:
                tb_writer.add_scalar("train/loss_step", avg_loss, step)
                tb_writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                tb_writer.add_scalar("train/fg_prob_mean", fg_prob, step)
                tb_writer.add_scalar("train/mask_logit_std", mstd, step)
            if wandb and wandb.run:
                wandb.log({
                    "train/loss_step": avg_loss,
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "train/fg_prob_mean": fg_prob,
                    "train/mask_logit_std": mstd,
                    "train/epoch": epoch,
                    "global_step": step,
                })

    epoch_loss = running_loss / max(n_batches, 1)

    if tb_writer:
        tb_writer.add_scalar("train/epoch_loss", epoch_loss, epoch)
    if wandb and wandb.run:
        wandb.log({"train/epoch_loss": epoch_loss, "train/epoch": epoch})

    return epoch_loss, global_step + len(dataloader)


# ════════════════════════════════════════════════════════════════
#  Visualisation helpers  (TensorBoard image logging)
# ════════════════════════════════════════════════════════════════

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _denormalize(image: np.ndarray) -> np.ndarray:
    img = image * _IMAGENET_STD + _IMAGENET_MEAN
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def _colorize_instances(image_uint8: np.ndarray, inst_map: np.ndarray,
                        alpha: float = 0.45) -> np.ndarray:
    overlay = image_uint8.copy()
    rng = np.random.RandomState(42)
    ids = [i for i in np.unique(inst_map) if i != 0]
    for inst_id in ids:
        colour = rng.randint(60, 255, size=3).astype(np.uint8)
        mask = inst_map == inst_id
        overlay[mask] = (
            (1 - alpha) * overlay[mask].astype(np.float32)
            + alpha * colour.astype(np.float32)
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, colour.tolist(), 1)
    return overlay


def _build_vis_grid(
    image_hwc: np.ndarray,
    gt_map: np.ndarray,
    pred_seg: np.ndarray,
) -> np.ndarray:
    img = _denormalize(image_hwc)
    gt_vis   = _colorize_instances(img, gt_map)
    pred_vis = _colorize_instances(img, pred_seg)
    return np.concatenate([img, gt_vis, pred_vis], axis=1)


# ════════════════════════════════════════════════════════════════
#  validate_one_epoch
# ════════════════════════════════════════════════════════════════

@torch.no_grad()
def validate_one_epoch(
    model,
    processor: Mask2FormerImageProcessor,
    dataloader: DataLoader,
    device: torch.device,
    epoch: int,
    cfg: dict,
    tb_writer: SummaryWriter | None = None,
):
    model.eval()
    running_loss = 0.0
    n_batches = 0
    all_prec, all_rec, all_iou = [], [], []
    iou_thr   = cfg["trainer"].get("eval_iou_threshold", 0.5)
    score_thr = cfg["trainer"].get("score_threshold", 0.5)
    img_size  = cfg["data"]["img_size"]
    use_amp   = cfg["trainer"].get("use_amp", True)
    n_vis     = cfg["logging"].get("n_vis_samples", 4)
    vis_grids: list[np.ndarray] = []

    all_scores: list[float] = []

    pbar = tqdm(dataloader, desc=f"Val   epoch {epoch}", leave=False)

    for images, inst_maps, inst2class_list in pbar:
        encoded = processor.preprocess(
            images=images,
            segmentation_maps=inst_maps,
            instance_id_to_semantic_id=inst2class_list,
            return_tensors="pt",
            input_data_format="channels_last",
            do_resize=False,
            do_rescale=False,
            do_normalize=False,
        )
        pixel_values = encoded["pixel_values"].to(device)
        mask_labels  = [m.to(device) for m in encoded["mask_labels"]]
        class_labels = [c.to(device) for c in encoded["class_labels"]]

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(
                pixel_values=pixel_values,
                mask_labels=mask_labels,
                class_labels=class_labels,
            )

        running_loss += outputs.loss.item()
        n_batches += 1

        target_sizes = [(img_size, img_size)] * pixel_values.shape[0]
        results = processor.post_process_instance_segmentation(
            outputs,
            target_sizes=target_sizes,
            threshold=score_thr,
        )

        for b in range(pixel_values.shape[0]):
            gt_map = inst_maps[b]
            gt_ids = [gid for gid in np.unique(gt_map) if gid != 0]
            gt_masks = [(gt_map == gid) for gid in gt_ids]

            seg = results[b]["segmentation"].cpu().numpy()
            pred_ids = [s["id"] for s in results[b]["segments_info"]]
            pred_masks = [(seg == pid) for pid in pred_ids]

            for s in results[b]["segments_info"]:
                all_scores.append(s["score"])

            p, r, mi = compute_instance_metrics(pred_masks, gt_masks, iou_thr)
            all_prec.append(p)
            all_rec.append(r)
            all_iou.append(mi)

            if len(vis_grids) < n_vis and tb_writer is not None:
                filtered_seg = np.zeros_like(seg)
                for pid in pred_ids:
                    filtered_seg[seg == pid] = pid
                vis_grids.append(_build_vis_grid(images[b], gt_map, filtered_seg))

        pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

    epoch_loss = running_loss / max(n_batches, 1)
    mean_prec  = float(np.mean(all_prec))  if all_prec else 0.0
    mean_rec   = float(np.mean(all_rec))   if all_rec  else 0.0
    mean_miou  = float(np.mean(all_iou))   if all_iou  else 0.0
    f1 = 2 * mean_prec * mean_rec / max(mean_prec + mean_rec, 1e-8)

    if all_scores:
        s = np.array(all_scores)
        logger.info(
            f"  Pred scores: n={len(s)}, "
            f"min={s.min():.4f}, max={s.max():.4f}, "
            f"mean={s.mean():.4f}, median={np.median(s):.4f}, "
            f">0.5: {(s > 0.5).sum()}, >0.3: {(s > 0.3).sum()}, >0.1: {(s > 0.1).sum()}"
        )
    else:
        logger.warning("  No predicted segments passed score_threshold — all scores below threshold!")

    metrics = {
        "val/epoch_loss": epoch_loss,
        "val/precision":  mean_prec,
        "val/recall":     mean_rec,
        "val/f1":         f1,
        "val/mask_iou":   mean_miou,
    }
    if tb_writer:
        for k, v in metrics.items():
            tb_writer.add_scalar(k, v, epoch)
        for i, grid in enumerate(vis_grids):
            tb_writer.add_image(
                f"val/sample_{i}", grid.transpose(2, 0, 1), epoch,
            )
    if wandb and wandb.run:
        wandb.log({**metrics, "val/epoch": epoch})

    return epoch_loss, mean_prec, mean_rec, f1, mean_miou


# ════════════════════════════════════════════════════════════════
#  main
# ════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    cfg  = load_config(args.cfg)
    import random
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    save_dir = cfg["logging"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # copy src cfg to save_dir for reference
    cfg_path = os.path.join(save_dir, "config.yaml")
    if os.path.isfile(cfg_path):
        logger.warning(f"Config file already exists at {cfg_path} — not overwriting.")
    else:
        with open(cfg_path, "w") as f:
            yaml.dump(cfg, f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    model, processor, m2f_config, backbone_module = build_model(cfg)
    model = model.to(device)

    train_loader, val_loader = build_dataloaders(cfg)
    logger.info(f"Train: {len(train_loader.dataset)} imgs  ({len(train_loader)} batches)")
    logger.info(f"Val  : {len(val_loader.dataset)} imgs  ({len(val_loader)} batches)")

    base_lr = cfg["trainer"]["base_lr"]
    wd      = cfg["trainer"].get("weight_decay", 0.05)
    bb_lr_scale = cfg["model"].get("backbone_lr_scale", 0.1)

    backbone_ids = {id(p) for p in backbone_module.parameters()}
    backbone_params = [p for p in model.parameters()
                       if p.requires_grad and id(p) in backbone_ids]
    head_params     = [p for p in model.parameters()
                       if p.requires_grad and id(p) not in backbone_ids]

    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": base_lr})
    if backbone_params:
        bb_lr = base_lr * bb_lr_scale
        param_groups.append({"params": backbone_params, "lr": bb_lr})
        logger.info(f"Backbone LR: {bb_lr:.2e}  (base_lr * {bb_lr_scale})")
    else:
        logger.info("Backbone has no trainable params (frozen).")

    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)

    n_epochs     = cfg["trainer"]["epochs"]
    sched_type   = cfg["trainer"].get("lr_scheduler", "cosine")
    warmup_ep    = cfg["trainer"].get("warmup_epochs", 5)
    accum_steps  = cfg["trainer"].get("gradient_accumulation_steps", 1)
    steps_per_ep = len(train_loader)
    optim_steps_per_ep = steps_per_ep // accum_steps
    total_steps  = n_epochs * optim_steps_per_ep
    warmup_steps = warmup_ep * optim_steps_per_ep

    min_lr_ratio = cfg["trainer"].get("min_lr_ratio", 0.0)

    if sched_type == "cosine":
        def _lr_fn(step):
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)
    elif sched_type == "step":
        step_size = cfg["trainer"].get("lr_step", 10) * steps_per_ep
        gamma     = cfg["trainer"].get("decay_rate", 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma)
    elif sched_type == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=base_lr,
            epochs=n_epochs,
            steps_per_epoch=steps_per_ep,
            pct_start=warmup_ep / max(n_epochs, 1),
        )
    else:
        scheduler = None

    tb_writer = None
    if cfg["logging"].get("use_tensorboard", True):
        tb_dir = os.path.join(save_dir, "tb_logs")
        tb_writer = SummaryWriter(log_dir=tb_dir)
        logger.info(f"TensorBoard → {tb_dir}")

    if cfg["logging"].get("use_wandb", False):
        if wandb is None:
            logger.warning("wandb not installed — skipping W&B logging.")
        else:
            wandb.init(
                project=cfg["logging"].get("wandb_project", "cwd_instance_seg"),
                entity=cfg["logging"].get("wandb_entity", None),
                name=cfg["logging"].get("wandb_run_name", None),
                config={**cfg, **m2f_config.to_dict()},
                dir=save_dir,
            )
            logger.info("wandb initialised.")

    start_epoch = 0
    best_metric = 0.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        start_epoch = ckpt.get("epoch", -1) + 1
        best_metric = ckpt.get("best_metric", 0.0)
        if scheduler and "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        logger.info(f"Resumed from {args.resume}  (epoch {start_epoch})")

    global_step = start_epoch * steps_per_ep
    patience = cfg["trainer"].get("early_stopping_patience", 0)
    epochs_without_improvement = 0

    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()

        train_loss, global_step = train_one_epoch(
            model, processor, train_loader, optimizer, scheduler,
            device, epoch, cfg, tb_writer, global_step,
        )

        val_loss, prec, rec, f1, miou = validate_one_epoch(
            model, processor, val_loader, device, epoch, cfg, tb_writer,
        )

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:03d} │ "
            f"train_loss {train_loss:.4f} │ "
            f"val_loss {val_loss:.4f} │ "
            f"P {prec:.3f}  R {rec:.3f}  F1 {f1:.3f}  mIoU {miou:.3f} │ "
            f"{elapsed:.0f}s"
        )

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler else None,
            "best_metric": best_metric,
            "config": cfg,
        }
        ckpt_path = os.path.join(save_dir, f"ckpt_epoch_{epoch:03d}.pth")
        torch.save(ckpt, ckpt_path)

        metric = f1
        if metric > best_metric:
            best_metric = metric
            ckpt["best_metric"] = best_metric
            torch.save(ckpt, os.path.join(save_dir, "best.pth"))
            logger.info(f"  → new best (F1={f1:.4f}, mIoU={miou:.4f})")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            logger.info(
                f"Early stopping at epoch {epoch} "
                f"(no F1 improvement for {patience} epochs, "
                f"best F1={best_metric:.4f})"
            )
            break

        keep = cfg["logging"].get("keep_last_n_ckpts", 5)
        old_ckpts = sorted(
            f for f in os.listdir(save_dir)
            if f.startswith("ckpt_epoch_") and f.endswith(".pth")
        )
        for stale in old_ckpts[:-keep]:
            os.remove(os.path.join(save_dir, stale))

    logger.info(f"Training complete.  Best metric: {best_metric:.4f}")
    if tb_writer:
        tb_writer.close()
    if wandb and wandb.run:
        wandb.finish()


if __name__ == "__main__":
    main()
