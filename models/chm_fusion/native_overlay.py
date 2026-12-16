"""Train an early or gated six-channel YOLO11n-OBB model."""
from configs import paths
import os
import sys
import torch
import torch.nn as nn
from ultralytics.nn.tasks import OBBModel
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.utils import RANK


from chmfusion.modules import CHMEncoder, GatedDCNFusion
from chmfusion.model import _detect_tap_ch, FUSION_LAYERS

DATA = os.environ.get("OV_DATA", str(paths.DATA / "kc/cwd_overlay.yaml"))  # OV_DATA=kc yaml for KC overlay
OV_TAG = os.environ.get("OV_TAG", "")                                             # e.g. "_kc"
WEIGHTS = str(paths.WEIGHTS / "yolo11n-obb.pt")
AUG = dict(degrees=0.0, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5,
           scale=0.5, translate=0.1, mosaic=1.0, close_mosaic=10,
           hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, mixup=0.0)
MODE, P_DROP, ATTN_WS = "xattn", 0.30, 3


class GatedOverlayOBBModel(OBBModel):
    """3-ch RGB backbone; input is 6-ch [RGB, overlay]. Splits the overlay, encodes it (3-ch), and
    fuses a gated residual at taps P3/P4/P5. chm_off -> RGB-only; per-sample modality dropout."""

    def __init__(self, cfg="yolo11n-obb.yaml", ch=3, nc=1, verbose=False, ce=128,
                 p_drop=0.30, align_mode="xattn", attn_ws=3, use_gate=True):
        super().__init__(cfg, ch=3, nc=nc, verbose=verbose)
        self.p_drop = p_drop
        self.fusion_layers = dict(FUSION_LAYERS)
        tap_ch = _detect_tap_ch(self, self.fusion_layers)
        self.chm_encoder = CHMEncoder(in_ch=3, ce=ce)                 # overlay = 3 channels
        self.fusion = nn.ModuleDict(
            {str(i): GatedDCNFusion(tap_ch[i], ce=ce, align_mode=align_mode, attn_ws=attn_ws, use_gate=use_gate)
             for i in self.fusion_layers})
        self._ov_ready = True

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        if not getattr(self, "_ov_ready", False) or x.shape[1] == 3:
            return super()._predict_once(x, profile, visualize, embed)
        ov = x[:, 3:6]
        x = x[:, :3].contiguous()
        val = torch.ones(x.shape[0], 1, *x.shape[2:], device=x.device, dtype=x.dtype)
        if getattr(self, "chm_off", False):
            has = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        else:
            has = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
            if self.training and self.p_drop > 0:
                has = has * (torch.rand(x.shape[0], device=x.device) >= self.p_drop).to(x.dtype)
        cf = self.chm_encoder(ov)
        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i in self.fusion_layers:
                x = self.fusion[str(m.i)](x, cf[self.fusion_layers[m.i]], val, has)
            y.append(x if m.i in self.save else None)
        return x


class OverlayTrainer(OBBTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if MODE == "early":
            m = OBBModel("yolo11n-obb.yaml", ch=6, nc=self.data["nc"], verbose=verbose and RANK == -1)
            if weights is not None:
                m.load(weights)                                       # intersecting (stem excluded)
                src = weights["model"] if isinstance(weights, dict) and "model" in weights else weights
                csd = src.float().state_dict()
                with torch.no_grad():                                 # inflate stem: RGB=pretrained, overlay=0
                    w = m.model[0].conv.weight
                    w[:, :3].copy_(csd["model.0.conv.weight"]); w[:, 3:].zero_()
            return m
        m = GatedOverlayOBBModel(nc=self.data["nc"], verbose=verbose and RANK == -1,
                                 p_drop=P_DROP, align_mode=MODE, attn_ws=ATTN_WS,
                                 use_gate=(os.environ.get("OV_NOGATE") is None))   # OV_NOGATE=1 -> ablate tanh(gate)
        if weights is not None:
            m.load(weights)
        return m


def main():
    global MODE, P_DROP
    dev = sys.argv[1] if len(sys.argv) > 1 else "0"
    MODE = sys.argv[2] if len(sys.argv) > 2 else "xattn"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    P_DROP = float(sys.argv[5]) if len(sys.argv) > 5 else 0.30
    name = f"ov_{MODE}{OV_TAG}_obb_s{seed}"
    amp = (MODE == "early")                                           # deformable/xattn -> amp off
    batch = 3 if MODE == "xattn" else 12
    overrides = dict(model=WEIGHTS, data=DATA, task="obb", epochs=epochs, imgsz=1024, batch=batch,
                     device=dev, optimizer="auto", cos_lr=True, warmup_epochs=3, patience=20,
                     seed=seed, amp=amp, workers=4, project=str(paths.TRAIN / "overlay"),
                     name=name, exist_ok=False, plots=False, verbose=False, cache=False, **AUG)
    OverlayTrainer(overrides=overrides).train()
    print(f"[DONE] overlay {name} (mode={MODE}, amp={amp}, batch={batch})")


if __name__ == "__main__":
    main()
