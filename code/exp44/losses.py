"""Losses for FAR-Net.

Conventions: logits (B,1,H,W); scribble (B,1,H,W) integer with 0 = unlabelled,
1 = foreground, 2 = background; pseudo / alp / teacher maps (B,1,H,W) in [0,1].
"""
import torch
import torch.nn.functional as F

EPS = 1e-6


def partial_bce(logits, scrib):
    """Class-balanced BCE on scribble pixels only (the only clean labels)."""
    fg, bg = scrib == 1, scrib == 2
    zero = logits.sum() * 0.0
    lf = F.binary_cross_entropy_with_logits(logits[fg], torch.ones_like(logits[fg])) if fg.any() else zero
    lb = F.binary_cross_entropy_with_logits(logits[bg], torch.zeros_like(logits[bg])) if bg.any() else zero
    n = int(fg.any()) + int(bg.any())
    return (lf + lb) / max(n, 1)


def gce_binary(logits, target, q=0.5):
    """Generalised cross-entropy (Zhang & Sabuncu, NeurIPS 2018), binary, per pixel.

    L_q = (1 - p_t^q) / q.  q -> 0 recovers BCE; q = 1 is MAE (noise-robust but slow).
    Supports soft targets.
    """
    if q <= 1e-6:
        return F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = target * p + (1 - target) * (1 - p)
    return (1 - pt.clamp_min(EPS).pow(q)) / q


def weighted_iou(logits, target, w):
    p = torch.sigmoid(logits)
    inter = (p * target * w).sum((2, 3))
    union = ((p + target) * w).sum((2, 3)) - inter
    return (1 - (inter + 1) / (union + 1)).mean()


def arbitration_weights(pseudo, alp, lam=1.0):
    """Pixel weight for the AMSP pseudo-label from its agreement with the ALP map.

    w = 1 where the two sources agree; where they disagree w = 1 - lam * |2a - 1|,
    so only *confident* ALP disagreement removes trust (ALP is coarse, so its
    low-confidence band around boundaries barely changes the weight).
    Returns (w, 1 - w).
    """
    agree = ((pseudo > 0.5) == (alp > 0.5)).float()
    w = (1 - lam * (2 * alp - 1).abs() * (1 - agree)).clamp(0, 1)
    return w, 1 - w


def dsa_loss(logits, pseudo, alp=None, teacher=None, q=0.5, lam=1.0,
             teacher_tau=0.8, teacher_beta=1.0):
    """Dual-Source Arbitrated loss.

    * pixels where AMSP and ALP agree: GCE + IoU against the AMSP mask (weight w)
    * pixels where ALP confidently disagrees: the AMSP label is down-weighted and,
      if an EMA teacher is given and confident, its hard label is used instead
    With alp=None this reduces to GCE + IoU on the pseudo-mask (the ablation baseline).
    """
    if alp is None:
        w = torch.ones_like(pseudo)
        u = torch.zeros_like(pseudo)
    else:
        w, u = arbitration_weights(pseudo, alp, lam)
    hard = (pseudo > 0.5).float()
    l_main = (w * gce_binary(logits, hard, q)).sum() / w.sum().clamp_min(1.0)
    l_iou = weighted_iou(logits, hard, w)
    loss = l_main + l_iou
    stats = {"dsa_w_mean": w.mean().detach(), "dsa_main": l_main.detach(), "dsa_iou": l_iou.detach()}
    if teacher is not None and teacher_beta > 0:
        conf = torch.maximum(teacher, 1 - teacher)
        m = u * (conf >= teacher_tau).float()
        t_hard = (teacher > 0.5).float()
        l_t = (m * F.binary_cross_entropy_with_logits(logits, t_hard, reduction="none")).sum() \
            / m.sum().clamp_min(1.0)
        loss = loss + teacher_beta * l_t
        stats["dsa_teacher"] = l_t.detach()
        stats["dsa_teacher_frac"] = m.mean().detach()
    return loss, stats


def feature_affinity_coherence(prob, feat, radius=2, tau=0.1, image=None, sigma_rgb=0.1):
    """Pairwise coherence with a foundation-feature kernel.

    L = sum_{i, j in window} K_ij |p_i - p_j| / sum K_ij,  K_ij = exp((cos(f_i, f_j) - 1) / tau)

    Same form as the local-saliency-coherence loss (Yu et al., AAAI 2021) and
    CRNet's context-affinity loss, but the kernel is on frozen ViT features
    instead of colour: colour similarity is exactly what camouflage defeats.
    Pass ``image`` (B,3,h,w, same size as prob) to use an RGB kernel instead
    (kept for the ablation that tests this argument).

    prob : (B,1,h,w) probabilities at the feature resolution
    feat : (B,C,h,w) L2-normalised features (detached)
    """
    B, _, h, w = prob.shape
    num = prob.sum() * 0.0
    den = prob.new_zeros(())
    for dy in range(0, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx <= 0:
                continue  # each unordered pair once
            ya, yb = slice(0, h - dy), slice(dy, h)
            xa, xb = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
            if image is None:
                cos = (feat[:, :, ya, xa] * feat[:, :, yb, xb]).sum(1, keepdim=True)
                k = torch.exp((cos - 1.0) / tau)
            else:
                d2 = (image[:, :, ya, xa] - image[:, :, yb, xb]).pow(2).sum(1, keepdim=True)
                k = torch.exp(-d2 / (2 * sigma_rgb ** 2))
            num = num + (k * (prob[:, :, ya, xa] - prob[:, :, yb, xb]).abs()).sum()
            den = den + k.sum()
    return num / den.clamp_min(EPS)


def uncertainty_aware(logits):
    """UAL (ZoomNet, CVPR 2022): pushes predictions away from 0.5. 1 - |2p - 1|^2."""
    p = torch.sigmoid(logits)
    return (1 - (2 * p - 1).abs().pow(2)).mean()


def up(logits, size):
    return logits if logits.shape[-2:] == tuple(size) else \
        F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


class FARLoss(torch.nn.Module):
    """Total training loss. Every term can be switched off for ablations (weight 0)."""

    def __init__(self, w_scrib=1.0, w_dsa=1.0, w_fac=0.3, w_ual=0.0, aux=(0.25, 0.25, 0.5),
                 q=0.5, lam=1.0, teacher_tau=0.8, teacher_beta=1.0, fac_radius=2, fac_tau=0.1,
                 fac_kernel="feature"):
        super().__init__()
        self.w_scrib, self.w_dsa, self.w_fac, self.w_ual = w_scrib, w_dsa, w_fac, w_ual
        self.aux = aux
        self.q, self.lam = q, lam
        self.teacher_tau, self.teacher_beta = teacher_tau, teacher_beta
        self.fac_radius, self.fac_tau, self.fac_kernel = fac_radius, fac_tau, fac_kernel

    def forward(self, out, scrib, pseudo, alp=None, teacher=None, image=None, teacher_ramp=1.0, reg_ramp=1.0):
        size = scrib.shape[-2:]
        final = out["final"].float()
        log = {}
        # scribble pixels override the pseudo-mask (they are the clean labels)
        pseudo = torch.where(scrib == 1, torch.ones_like(pseudo), pseudo)
        pseudo = torch.where(scrib == 2, torch.zeros_like(pseudo), pseudo)

        l_scrib = partial_bce(final, scrib)
        l_dsa, st = dsa_loss(final, pseudo, alp, teacher, self.q, self.lam,
                             self.teacher_tau, self.teacher_beta * teacher_ramp)
        log.update(st)
        total = self.w_scrib * l_scrib + self.w_dsa * l_dsa
        log["scrib"], log["dsa"] = l_scrib.detach(), l_dsa.detach()

        # deep supervision on the coarser heads (no teacher term there)
        for wa, lg in zip(self.aux, out["logits"][:-1]):
            if wa > 0:
                lg = up(lg.float(), size)
                la, _ = dsa_loss(lg, pseudo, alp, None, self.q, self.lam)
                total = total + wa * (self.w_dsa * la + self.w_scrib * partial_bce(lg, scrib))

        if self.w_fac > 0:
            fh = out["feat"].shape[-2:]
            prob = F.adaptive_avg_pool2d(torch.sigmoid(final), fh)
            img = F.adaptive_avg_pool2d(image, fh) if self.fac_kernel == "rgb" else None
            l_fac = feature_affinity_coherence(prob, out["feat"], self.fac_radius, self.fac_tau, img)
            total = total + self.w_fac * reg_ramp * l_fac
            log["fac"] = l_fac.detach()
        if self.w_ual > 0:
            l_ual = uncertainty_aware(final)
            total = total + self.w_ual * reg_ramp * l_ual
            log["ual"] = l_ual.detach()
        log["total"] = total.detach()
        return total, log
