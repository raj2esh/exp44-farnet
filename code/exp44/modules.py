"""Decoder-side modules for FAR-Net."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    g = 8
    while c % g:
        g //= 2
    return nn.GroupNorm(g, c)


class ConvGNAct(nn.Sequential):
    """Conv -> GroupNorm -> GELU. GroupNorm, not BatchNorm, because batches are small at 672 px."""

    def __init__(self, c_in, c_out, k=3, s=1):
        super().__init__(nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False), _gn(c_out), nn.GELU())


class DetailStem(nn.Module):
    """High-frequency CNN side stem (strides 2, 4, 8).

    A stride-16 ViT has no fine detail. The stem sees the image and its
    high-frequency residual (image minus a box blur), following the side-stem
    idea of ViT-Adapter / SAM-Adapter / SALT.
    """

    def __init__(self, c2=32, c4=64, c8=96, blur=5):
        super().__init__()
        self.blur = blur
        self.s2 = nn.Sequential(ConvGNAct(6, c2, 3, 2), ConvGNAct(c2, c2))
        self.s4 = nn.Sequential(ConvGNAct(c2, c4, 3, 2), ConvGNAct(c4, c4))
        self.s8 = nn.Sequential(ConvGNAct(c4, c8, 3, 2), ConvGNAct(c8, c8))
        self.channels = {2: c2, 4: c4, 8: c8}

    def forward(self, x):
        k = self.blur
        low = F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="reflect"), k, 1)
        f2 = self.s2(torch.cat([x, x - low], 1))
        f4 = self.s4(f2)
        f8 = self.s8(f4)
        return {2: f2, 4: f4, 8: f8}


class LayerMix(nn.Module):
    """Mix the tapped ViT layers: 1x1 projection per tap, softmax-weighted sum, 3x3 conv."""

    def __init__(self, c_in, c_out, n_taps=4):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c_in, c_out, 1, bias=False) for _ in range(n_taps)])
        self.w = nn.Parameter(torch.zeros(n_taps))
        self.out = ConvGNAct(c_out, c_out)

    def forward(self, feats):
        w = self.w.softmax(0)
        x = sum(w[i] * self.proj[i](f) for i, f in enumerate(feats))
        return self.out(x)


class SimplePyramid(nn.Module):
    """ViTDet-style simple feature pyramid: stride p -> p, p/2, p/4."""

    def __init__(self, c_in, c):
        super().__init__()
        self.p16 = ConvGNAct(c_in, c)
        self.p8 = nn.Sequential(nn.ConvTranspose2d(c_in, c_in // 2, 2, 2), _gn(c_in // 2), nn.GELU(),
                                ConvGNAct(c_in // 2, c))
        self.p4 = nn.Sequential(nn.ConvTranspose2d(c_in, c_in // 2, 2, 2), _gn(c_in // 2), nn.GELU(),
                                nn.ConvTranspose2d(c_in // 2, c_in // 4, 2, 2), _gn(c_in // 4), nn.GELU(),
                                ConvGNAct(c_in // 4, c))

    def forward(self, x):
        return self.p16(x), self.p8(x), self.p4(x)


class Fuse(nn.Module):
    """Top-down fusion: upsampled coarse feature + lateral inputs at this stride."""

    def __init__(self, c_coarse, c_laterals, c_out):
        super().__init__()
        self.block = nn.Sequential(ConvGNAct(c_coarse + sum(c_laterals), c_out), ConvGNAct(c_out, c_out))

    def forward(self, coarse, laterals):
        size = laterals[0].shape[-2:]
        up = F.interpolate(coarse, size=size, mode="bilinear", align_corners=False)
        lat = [l if l.shape[-2:] == size else
               F.interpolate(l, size=size, mode="bilinear", align_corners=False) for l in laterals]
        return self.block(torch.cat([up] + lat, 1))


class TopDownDecoder(nn.Module):
    """Plain top-down decoder with deep supervision.

    Deliberately has no learned inter-stage gate: Phases 0.5-0.6b showed that
    gates did not convert error detection into S-measure.
    """

    def __init__(self, c=96, stem_channels=None):
        super().__init__()
        sc = stem_channels or {2: 32, 4: 64, 8: 96}
        self.f8 = Fuse(c, [c, sc[8]], c)
        self.f4 = Fuse(c, [c, sc[4]], c)
        self.f2 = Fuse(c, [sc[2]], c // 2)
        self.h16 = nn.Conv2d(c, 1, 1)
        self.h8 = nn.Conv2d(c, 1, 1)
        self.h4 = nn.Conv2d(c, 1, 1)
        self.h2 = nn.Sequential(ConvGNAct(c // 2, c // 2), nn.Conv2d(c // 2, 1, 1))

    def forward(self, p16, p8, p4, stem):
        d8 = self.f8(p16, [p8, stem[8]])
        d4 = self.f4(d8, [p4, stem[4]])
        d2 = self.f2(d4, [stem[2]])
        return [self.h16(p16), self.h8(d8), self.h4(d4), self.h2(d2)]
