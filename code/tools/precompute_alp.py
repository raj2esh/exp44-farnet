#!/usr/bin/env python
"""Precompute Affinity-Label-Propagation maps for the training set, and run the go/no-go audit.

  python tools/precompute_alp.py --img_dir D/Imgs --scribble_dir D/Scribble --out D/ALP \
      [--pseudo_dir D/AMSP --gt_dir D/GT]      # GT is used ONLY for the diagnostic summary

GT-free check (always): half of each class's scribble tokens are hidden, labels are propagated
from the rest, and accuracy is measured on the hidden tokens. Tune k / tau / alpha on this number,
not on GT.
Diagnostic (only with --pseudo_dir and --gt_dir): does ALP disagreement find AMSP errors?
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exp44.alp import affinity_label_propagation, seeds_from_scribble  # noqa: E402
from exp44.data import list_stems  # noqa: E402
from exp44.encoder import FoundationEncoder  # noqa: E402
from exp44.losses import arbitration_weights  # noqa: E402


def split_seeds(seed, gen):
    """Hide the seed tokens on one side of a random line through the seed centroid."""
    ys, xs = torch.nonzero(seed > 0, as_tuple=True)
    if ys.numel() < 2:
        return seed, torch.zeros_like(seed, dtype=torch.bool)
    ang = torch.rand(1, generator=gen).item() * 3.14159
    proj = (ys.float() - ys.float().mean()) * np.sin(ang) + (xs.float() - xs.float().mean()) * np.cos(ang)
    hide = proj > proj.median()
    if hide.all() or not hide.any():
        return seed, torch.zeros_like(seed, dtype=torch.bool)
    hidden = torch.zeros_like(seed, dtype=torch.bool)
    hidden[ys[hide], xs[hide]] = True
    return seed * (~hidden).float(), hidden


def auroc_from_hist(pos, neg):
    """AUROC of a score from histograms of positives and negatives (higher score = positive)."""
    pos, neg = pos.astype(np.float64), neg.astype(np.float64)
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    cneg = np.cumsum(neg) - neg
    return float(((cneg + 0.5 * neg) * pos).sum() / (pos.sum() * neg.sum()))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--img_dir", required=True); p.add_argument("--scribble_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pseudo_dir", default=None); p.add_argument("--gt_dir", default=None)
    p.add_argument("--encoder", default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--size", type=int, default=896)
    p.add_argument("--k", type=int, default=32); p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--alpha", type=float, default=0.95); p.add_argument("--iters", type=int, default=50)
    p.add_argument("--spatial_sigma", type=float, default=None)
    p.add_argument("--scribble_fg", type=int, default=1); p.add_argument("--scribble_bg", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    device = torch.device(a.device)
    enc = FoundationEncoder(a.encoder, not a.no_pretrained, lora_r=0).to(device).eval()
    size = a.size - a.size % enc.patch
    mean = torch.tensor(enc.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(enc.std, device=device).view(1, 3, 1, 1)
    os.makedirs(a.out, exist_ok=True)
    files = list_stems(a.img_dir)
    stems = [s for s in sorted(files) if os.path.exists(os.path.join(a.scribble_dir, s + ".png"))]
    if a.limit:
        stems = stems[:a.limit]
    kw = dict(k=a.k, tau=a.tau, alpha=a.alpha, iters=a.iters, spatial_sigma=a.spatial_sigma)
    gen = torch.Generator().manual_seed(0)
    ho_hit = {"fg": 0, "bg": 0}; ho_n = {"fg": 0, "bg": 0}
    diag = a.pseudo_dir is not None and a.gt_dir is not None
    bins = 256
    h_err, h_ok = np.zeros(bins), np.zeros(bins)
    iou_amsp, iou_alp, skipped = [], [], 0
    c = dict(err_agree=0, n_agree=0, err_flag=0, n_flag=0, err_all=0, n_all=0)
    for s in stems:
        im = Image.open(os.path.join(a.img_dir, files[s])).convert("RGB")
        W0, H0 = im.size
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float()[None].to(device) / 255.0
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        sc = torch.from_numpy(np.array(Image.open(os.path.join(a.scribble_dir, s + ".png")).convert("L"))).to(device)
        with torch.no_grad():
            feat = enc.frozen_features((x - mean) / std)[-1][0].float()
            fg, bg = seeds_from_scribble(sc, feat.shape[-2:], a.scribble_fg, a.scribble_bg)
            if fg.sum() <= 0 or bg.sum() <= 0:
                skipped += 1
                prob = torch.full(feat.shape[-2:], 0.5, device=device)
            else:
                prob, _ = affinity_label_propagation(feat, fg, bg, **kw)
                # GT-free held-out scribble check
                fg2, hf = split_seeds(fg.cpu(), gen); bg2, hb = split_seeds(bg.cpu(), gen)
                if hf.any() and hb.any():
                    p2, _ = affinity_label_propagation(feat, fg2.to(device), bg2.to(device), **kw)
                    p2 = p2.cpu()
                    ho_hit["fg"] += (p2[hf] > 0.5).sum().item(); ho_n["fg"] += hf.sum().item()
                    ho_hit["bg"] += (p2[hb] <= 0.5).sum().item(); ho_n["bg"] += hb.sum().item()
            full = F.interpolate(prob[None, None], size=(H0, W0), mode="bilinear", align_corners=False)[0, 0].cpu()
        Image.fromarray((full.clamp(0, 1) * 255).round().byte().numpy()).save(os.path.join(a.out, s + ".png"))
        if diag:
            ps = torch.from_numpy(np.array(Image.open(os.path.join(a.pseudo_dir, s + ".png")).convert("L").resize((W0, H0)))).float() / 255
            gt = torch.from_numpy(np.array(Image.open(os.path.join(a.gt_dir, s + ".png")).convert("L").resize((W0, H0), Image.NEAREST))) > 127
            ph, ah = ps > 0.5, full > 0.5
            iou = lambda m: ((m & gt).sum().item() + 1) / ((m | gt).sum().item() + 1)
            iou_amsp.append(iou(ph)); iou_alp.append(iou(ah))
            err = ph != gt
            w, u = arbitration_weights(ps, full)
            flag = w < 0.5
            c["err_all"] += err.sum().item(); c["n_all"] += err.numel()
            c["err_flag"] += (err & flag).sum().item(); c["n_flag"] += flag.sum().item()
            agree = ph == ah
            c["err_agree"] += (err & agree).sum().item(); c["n_agree"] += agree.sum().item()
            idx = (u.clamp(0, 1) * (bins - 1)).round().long().flatten()
            h_err += np.bincount(idx[err.flatten()].numpy(), minlength=bins)
            h_ok += np.bincount(idx[~err.flatten()].numpy(), minlength=bins)
    summ = {"images": len(stems), "skipped_no_seed": skipped, "size": size, "params": kw,
            "heldout_scribble_acc_fg": ho_hit["fg"] / max(ho_n["fg"], 1),
            "heldout_scribble_acc_bg": ho_hit["bg"] / max(ho_n["bg"], 1)}
    summ["heldout_scribble_bal_acc"] = 0.5 * (summ["heldout_scribble_acc_fg"] + summ["heldout_scribble_acc_bg"])
    if diag:
        e = lambda k1, k2: c[k1] / max(c[k2], 1)
        summ["DIAGNOSTIC_uses_GT"] = {
            "mIoU_AMSP_vs_GT": float(np.mean(iou_amsp)), "mIoU_ALP_vs_GT": float(np.mean(iou_alp)),
            "AMSP_error_rate_all": e("err_all", "n_all"),
            "AMSP_error_rate_where_sources_agree": e("err_agree", "n_agree"),
            "AMSP_error_rate_where_ALP_confidently_disagrees": e("err_flag", "n_flag"),
            "share_of_pixels_flagged": e("n_flag", "n_all"),
            "share_of_AMSP_errors_flagged": e("err_flag", "err_all"),
            "AUROC_disagreement_detects_AMSP_error": auroc_from_hist(h_err, h_ok)}
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(os.path.join(a.out, "_alp_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
