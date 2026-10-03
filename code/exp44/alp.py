"""Affinity Label Propagation (ALP).

A second, SAM-independent pseudo-label source: scribble labels are diffused
over a k-NN graph built on *frozen* foundation-ViT patch features (LoRA off),
with the closed-form-style iteration of Zhou et al., "Learning with Local and
Global Consistency" (NeurIPS 2003):  F <- alpha * S F + (1 - alpha) * Y.

It is non-parametric and has no gradient. Its output is coarse (patch stride),
so it is used as a semantic "second opinion" on the SAM-derived AMSP mask,
not as a boundary-accurate label.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def seeds_from_scribble(scrib, grid_hw, fg_value=1, bg_value=2):
    """scrib (H,W) integer map -> fractional fg / bg coverage per patch, each (h,w)."""
    s = scrib[None, None]
    fg = F.adaptive_avg_pool2d((s == fg_value).float(), grid_hw)[0, 0]
    bg = F.adaptive_avg_pool2d((s == bg_value).float(), grid_hw)[0, 0]
    return fg, bg


@torch.no_grad()
def affinity_label_propagation(feat, fg_seed, bg_seed, k=32, tau=0.07, alpha=0.95,
                               iters=50, balance=True, spatial_sigma=None, eps=1e-8):
    """Propagate scribble seeds over a feature k-NN graph.

    feat      : (C,h,w) patch features (will be L2-normalised)
    fg_seed   : (h,w) non-negative seed mass for foreground
    bg_seed   : (h,w) non-negative seed mass for background
    balance   : normalise each class's seed mass to 1 (background scribbles are
                usually much longer than foreground ones)
    spatial_sigma : optional Gaussian spatial prior, in units of the grid diagonal
    returns   : prob (h,w) in [0,1] (0.5 where no label mass arrived), reach (h,w) in [0,1]
    """
    C, h, w = feat.shape
    N = h * w
    f = F.normalize(feat.reshape(C, N).t().float(), dim=1)
    sim = f @ f.t()
    if spatial_sigma is not None:
        ys, xs = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device),
                                indexing="ij")
        pos = torch.stack([ys.flatten(), xs.flatten()], 1).float()
        d2 = torch.cdist(pos, pos).pow(2) / float(h * h + w * w)
        sim = sim - d2 / (2 * spatial_sigma ** 2) * tau  # equals multiplying the kernel by a Gaussian
    sim.fill_diagonal_(float("-inf"))
    k = min(k, N - 1)
    topv, topi = sim.topk(k, dim=1)
    W = torch.zeros(N, N, device=f.device)
    W.scatter_(1, topi, torch.exp((topv - 1.0) / tau))
    W = torch.maximum(W, W.t())
    d = W.sum(1).clamp_min(eps).rsqrt()
    S = d[:, None] * W * d[None, :]
    Y = torch.stack([fg_seed.flatten(), bg_seed.flatten()], 1).float()
    if balance:
        Y = Y / Y.sum(0, keepdim=True).clamp_min(eps)
    Fm = Y.clone()
    for _ in range(iters):
        Fm = alpha * (S @ Fm) + (1 - alpha) * Y
    mass = Fm.sum(1)
    prob = Fm[:, 0] / mass.clamp_min(eps)
    reach = mass / mass.max().clamp_min(eps)
    prob = torch.where(mass > eps, prob, torch.full_like(prob, 0.5))
    return prob.reshape(h, w), reach.reshape(h, w)


@torch.no_grad()
def alp_from_image(encoder, image, scrib, fg_value=1, bg_value=2, **kw):
    """image (1,3,H,W) normalised, scrib (H,W). Returns prob at image size (H,W) and reach."""
    feat = encoder.frozen_features(image)[-1][0]
    fg, bg = seeds_from_scribble(scrib, feat.shape[-2:], fg_value, bg_value)
    if fg.sum() <= 0 or bg.sum() <= 0:
        H, W = image.shape[-2:]
        return torch.full((H, W), 0.5, device=image.device), torch.zeros(H, W, device=image.device)
    prob, reach = affinity_label_propagation(feat, fg, bg, **kw)
    size = image.shape[-2:]
    up = lambda t: F.interpolate(t[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    return up(prob), up(reach)
