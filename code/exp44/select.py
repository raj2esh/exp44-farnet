"""Checkpoint selection from weak labels only.

Exp.42's best checkpoint was chosen on CAMO-test MAE; the from-scratch B0 runs
without that selection were about 0.014-0.023 Sm lower. This module scores a
model on a held-out slice of the TRAINING images using only their scribbles and
pseudo-masks, so no test image and no full GT mask is involved.

Whether this proxy tracks test Sm is an empirical question: log both and report
the rank correlation. The fixed last-epoch EMA checkpoint remains the primary result.
"""
import torch


@torch.no_grad()
def weak_validation(model, loader, device, amp_dtype=None):
    fg_hit = fg_n = bg_hit = bg_n = 0.0
    inter = union = 0.0
    n_img = 0
    model.eval()
    for batch in loader:
        img = batch["image"].to(device)
        scrib = batch["scribble"].to(device)
        pseudo = batch["pseudo"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model.predict(img) > 0.5
        fg, bg = scrib == 1, scrib == 2
        fg_hit += (pred & fg).sum().item(); fg_n += fg.sum().item()
        bg_hit += (~pred & bg).sum().item(); bg_n += bg.sum().item()
        ph = pseudo > 0.5
        i = (pred & ph).flatten(1).sum(1).float()
        u = (pred | ph).flatten(1).sum(1).float()
        inter += ((i + 1) / (u + 1)).sum().item()
        n_img += img.shape[0]
    bal = 0.5 * (fg_hit / max(fg_n, 1) + bg_hit / max(bg_n, 1))
    piou = inter / max(n_img, 1)
    return {"scrib_bal_acc": bal, "pseudo_iou": piou, "score": 0.5 * bal + 0.5 * piou}
