"""DMC-TopoNet: Directional Multi-scale Context with topology auxiliary head."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    for groups in (16, 8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1,
                 dilation: int = 1, groups: int = 1, activate: bool = True):
        padding = dilation * (kernel // 2)
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, dilation=dilation,
                      groups=groups, bias=False),
            nn.GroupNorm(_groups(out_ch), out_ch),
        ]
        if activate:
            layers.append(nn.GELU())
        super().__init__(*layers)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvNormAct(in_ch, out_ch, 3, stride)
        self.conv2 = ConvNormAct(out_ch, out_ch, 3, activate=False)
        self.skip = (ConvNormAct(in_ch, out_ch, 1, stride, activate=False)
                     if in_ch != out_ch or stride != 1 else nn.Identity())
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class DirectionalScaleBranch(nn.Module):
    """Depthwise dilated context or separable horizontal/vertical context."""
    def __init__(self, channels: int, dilation: int = 1, directional: bool = False):
        super().__init__()
        if directional:
            self.spatial = nn.Sequential(
                nn.Conv2d(channels, channels, (1, 9), padding=(0, 4),
                          groups=channels, bias=False),
                nn.GroupNorm(_groups(channels), channels), nn.GELU(),
                nn.Conv2d(channels, channels, (9, 1), padding=(4, 0),
                          groups=channels, bias=False),
                nn.GroupNorm(_groups(channels), channels), nn.GELU(),
            )
        else:
            self.spatial = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation,
                          groups=channels, bias=False),
                nn.GroupNorm(_groups(channels), channels), nn.GELU(),
            )
        self.project = ConvNormAct(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.spatial(x))


class MultiScaleDirectionalContext(nn.Module):
    """Four receptive-field branches with sample-wise scale attention."""
    def __init__(self, channels: int, use_directional: bool = True, use_attention: bool = True):
        super().__init__()
        branch_defs = [
            DirectionalScaleBranch(channels, dilation=1),
            DirectionalScaleBranch(channels, dilation=2),
            DirectionalScaleBranch(channels, dilation=4),
        ]
        if use_directional:
            branch_defs.append(DirectionalScaleBranch(channels, directional=True))
        self.branches = nn.ModuleList(branch_defs)
        self.use_attention = use_attention
        hidden = max(channels // 4, 32)
        self.scale_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, len(self.branches), 1),
        )
        self.fuse = ConvNormAct(channels, channels, 1, activate=False)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False), nn.Sigmoid()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = torch.stack([branch(x) for branch in self.branches], dim=1)
        if self.use_attention:
            weights = self.scale_gate(x).softmax(dim=1).unsqueeze(2)
        else:
            weights = x.new_full((x.shape[0], len(self.branches), 1, 1, 1), 1.0 / len(self.branches))
        mixed = (features * weights).sum(dim=1)
        fused = self.fuse(mixed)
        avg = fused.mean(dim=1, keepdim=True)
        peak = fused.amax(dim=1, keepdim=True)
        spatial = self.spatial_gate(torch.cat((avg, peak), dim=1)) if self.use_attention else 1.0
        return self.act(x + fused * spatial)


class GatedUpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, gated: bool = True):
        super().__init__()
        self.gated = gated
        self.up = ConvNormAct(in_ch, out_ch, 1)
        self.skip_proj = ConvNormAct(skip_ch, out_ch, 1)
        self.gate = nn.Sequential(nn.Conv2d(out_ch * 2, out_ch, 1), nn.Sigmoid()) if gated else None
        self.refine = ResidualBlock(out_ch * 2, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up(x)
        skip = self.skip_proj(skip)
        gated_skip = skip * self.gate(torch.cat((x, skip), dim=1)) if self.gated else skip
        return self.refine(torch.cat((x, gated_skip), dim=1))


class DMC_TopoNet(nn.Module):
    """U-shaped crack segmenter with directional scale fusion and skeleton supervision.

    Returns logits for the crack mask, an auxiliary skeleton map, and a low-weight
    deep-supervision mask. No pretrained weights or torchvision dependency required.
    """
    def __init__(self, in_channels: int = 3, variant: str = "full"):
        super().__init__()
        valid_variants = {"full", "unet", "no_direction", "no_attention", "no_topology"}
        if variant not in valid_variants:
            raise ValueError(f"variant must be one of {sorted(valid_variants)}")
        self.variant = variant
        self.stem = ResidualBlock(in_channels, 32)
        self.enc1 = ResidualBlock(32, 48, stride=2)
        self.enc2 = ResidualBlock(48, 96, stride=2)
        self.enc3 = ResidualBlock(96, 160, stride=2)
        self.enc4 = ResidualBlock(160, 256, stride=2)
        self.context = (nn.Identity() if variant == "unet" else
                        MultiScaleDirectionalContext(256,
                                                     use_directional=variant != "no_direction",
                                                     use_attention=variant != "no_attention"))
        gated = variant != "unet"
        self.dec3 = GatedUpBlock(256, 160, 160, gated)
        self.dec2 = GatedUpBlock(160, 96, 96, gated)
        self.dec1 = GatedUpBlock(96, 48, 64, gated)
        self.dec0 = GatedUpBlock(64, 32, 32, gated)
        self.mask_head = nn.Conv2d(32, 1, 1)
        self.skeleton_head = nn.Sequential(ConvNormAct(32, 24, 3), nn.Conv2d(24, 1, 1))
        self.aux_head = nn.Conv2d(64, 1, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        input_size = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        z = self.context(self.enc4(s3))
        d3 = self.dec3(z, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)
        aux = F.interpolate(self.aux_head(d1), size=input_size, mode="bilinear", align_corners=False)
        return {
            "mask": self.mask_head(d0),
            "skeleton": self.skeleton_head(d0),
            "aux": aux,
        }


def build_model(variant: str = "full") -> DMC_TopoNet:
    return DMC_TopoNet(variant=variant)

