"""Overlay encoder and gated local cross-attention for the Table 2 models."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv


class CHMEncoder(nn.Module):
    """Encode the three-channel height overlay into features at strides 8/16/32.

    Returns a dict {'p3','p4','p5'} each with `ce` channels. Deliberately slim
    (small trunk + 1x1 projections) to stay well under ~15% of backbone FLOPs.
    """

    def __init__(self, in_ch: int = 2, ce: int = 128, widths=(24, 48, 96, 192, 384)):
        super().__init__()
        w = widths
        self.stem = Conv(in_ch, w[0], k=3, s=2)   # /2
        self.d1 = Conv(w[0], w[1], k=3, s=2)      # /4
        self.d2 = Conv(w[1], w[2], k=3, s=2)      # /8   -> p3
        self.d3 = Conv(w[2], w[3], k=3, s=2)      # /16  -> p4
        self.d4 = Conv(w[3], w[4], k=3, s=2)      # /32  -> p5
        self.p3 = nn.Conv2d(w[2], ce, 1)
        self.p4 = nn.Conv2d(w[3], ce, 1)
        self.p5 = nn.Conv2d(w[4], ce, 1)

    def forward(self, x):
        x = self.d1(self.stem(x))
        a = self.d2(x)          # /8
        b = self.d3(a)          # /16
        c = self.d4(b)          # /32
        return {"p3": self.p3(a), "p4": self.p4(b), "p5": self.p5(c)}


class GatedDCNFusion(nn.Module):
    """Alignment-tolerant, validity-aware, zero-init residual fusion for one level.

        F_out = F_rgb + alpha * tanh(gate) * proj( cross_attention(F_rgb, F_chm) )

    `alpha` is a zero-initialised per-channel vector, so at init F_out == F_rgb
    exactly. `DCN` is a modulated 3x3 deformable conv whose offsets are predicted
    from concat(F_rgb, F_chm) -- this is what tolerates misalignment. `gate` is a
    per-channel sigmoid/tanh gate that also sees pooled validity, so NoData CHM
    regions can be gated down.
    """

    def __init__(self, c_rgb: int, ce: int = 128, k: int = 3,
                 align_mode: str = "xattn", use_alpha: bool = True, use_gate: bool = True,
                 attn_ws: int = 3, attn_heads: int = 4):
        super().__init__()
        assert align_mode == "xattn", f"only xattn is supported (dcnv2/dcnv1/corr/ccff/conv dropped); got {align_mode}"
        self.align_mode = "xattn"
        self.use_alpha = use_alpha
        self.use_gate = use_gate
        self.aws = attn_ws                        # aws x aws neighborhood each RGB query attends over
        self.ah = attn_heads
        self.q_att = nn.Conv2d(c_rgb, ce, 1)      # RGB = query
        self.k_att = nn.Conv2d(ce, ce, 1)         # CHM = key
        self.v_att = nn.Conv2d(ce, ce, 1)         # CHM = value
        self.o_att = nn.Conv2d(ce, ce, 1)
        self.pos_bias = nn.Parameter(torch.zeros(attn_heads, attn_ws * attn_ws))
        self.proj = nn.Conv2d(ce, c_rgb, 1)
        if use_gate:
            self.gate = nn.Sequential(
                Conv(c_rgb + c_rgb + 1, max(c_rgb // 2, 16), k=1),
                nn.Conv2d(max(c_rgb // 2, 16), c_rgb, 1),
            )
        if use_alpha:
            self.alpha = nn.Parameter(torch.zeros(c_rgb))  # zero-init -> residual starts at 0

    def forward(self, f_rgb, f_chm, validity, has_chm=None):
        """has_chm: optional (B,) 0/1 mask; per-sample residual so no-CHM samples in a
        mixed batch stay EXACT identity in a single batched forward."""
        if f_chm.shape[-2:] != f_rgb.shape[-2:]:
            f_chm = F.interpolate(f_chm, size=f_rgb.shape[-2:], mode="bilinear", align_corners=False)
        aligned = self.proj(self._cross_attn(f_rgb, f_chm))
        residual = aligned
        if self.use_gate:
            v = F.adaptive_avg_pool2d(validity.float(), f_rgb.shape[-2:])
            g = torch.tanh(self.gate(torch.cat([f_rgb, aligned, v], 1)))
            residual = g * residual
        if self.use_alpha:
            residual = self.alpha.view(1, -1, 1, 1) * residual
        if has_chm is not None:
            residual = residual * has_chm.view(-1, 1, 1, 1).to(residual.dtype)
        return f_rgb + residual

    def _cross_attn(self, f_rgb, f_chm):
        """Local multi-head cross-attention: each RGB position (query) attends to the CHM
        (key/value) within an aws x aws neighborhood -> soft, learned misalignment handling
        (the attention analog of DCN's local deformable sampling)."""
        B, _, H, W = f_rgb.shape
        ce = self.q_att.out_channels; nh = self.ah; d = ce // nh; ws = self.aws
        q = self.q_att(f_rgb).view(B, nh, d, H * W)
        k = F.unfold(self.k_att(f_chm), ws, padding=ws // 2).view(B, nh, d, ws * ws, H * W)
        v = F.unfold(self.v_att(f_chm), ws, padding=ws // 2).view(B, nh, d, ws * ws, H * W)
        attn = torch.einsum('bhdn,bhdkn->bhkn', q, k) * (d ** -0.5)   # (B, nh, ws*ws, HW)
        if getattr(self, "pos_bias", None) is not None:
            attn = attn + self.pos_bias.view(1, self.ah, -1, 1)
        attn = attn.softmax(2)
        out = torch.einsum('bhkn,bhdkn->bhdn', attn, v).reshape(B, ce, H, W)
        return self.o_att(out)

    def gate_magnitude(self, f_rgb, f_chm, validity):
        """L1 norm of the residual term (alpha*tanh(g)*aligned) -- for logging CHM influence."""
        with torch.no_grad():
            out = self.forward(f_rgb, f_chm, validity)
            return (out - f_rgb).abs().mean().item()
