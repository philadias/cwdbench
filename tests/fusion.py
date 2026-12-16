"""Minimal CPU forward pass on trusted paper checkpoints for each overlay implementation."""
import __main__
import torch
import native_overlay
from configs import paths
from configs.models import FUSION

__main__.GatedOverlayOBBModel = native_overlay.GatedOverlayOBBModel
with torch.inference_mode():
    for name in [*FUSION, "figure_8"]:
        weights = paths.FUSION_WEIGHTS / name / "seed_0/best.pt"
        model = torch.load(weights, map_location="cpu", weights_only=False)["model"].float().eval()
        if name.startswith("xattn") or name == "figure_8":
            for block in model.fusion.values():
                assert hasattr(block, "pos_bias") == (name != "figure_8")
        for rgb_only in (False, True):
            model.chm_off = rgb_only
            x = torch.full((1, 6, 96, 96), 0.25)
            if rgb_only and name.startswith("early"):
                x[:, 3:] = 114 / 255
            output = model(x)
            boxes = output[0] if isinstance(output, tuple) else output
            assert torch.isfinite(boxes).all()
        print(name, "both modes passed")
