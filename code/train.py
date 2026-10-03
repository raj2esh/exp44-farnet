#!/usr/bin/env python
"""Train FAR-Net (Exp.44) with scribbles + pseudo-masks. No test image and no GT mask is read.

Example:
  python train.py --img_dir D/Imgs --scribble_dir D/Scribble --pseudo_dir D/AMSP \
      --alp_dir D/ALP --out runs/exp44_s0 --seed 0
Ablations: --no_alp  --w_fac 0  --w_zoom 0  --rho 0  --q 0  --lora_r 0  --fac_kernel rgb
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from exp44 import FARNet
from exp44.data import WSCODTrain, list_stems, split_holdout
from exp44.losses import FARLoss
from exp44.optim import EMA, SharpnessAware, build_optimizer, warmup_cosine
from exp44.select import weak_validation
from exp44.zoom import object_boxes, zoom_loss_from_targets, zoom_targets


@torch.no_grad()
def camo_val_mae(model, root, size, device, amp_dtype):
    """[user rule] Train.py val()-style MAE on CAMO-test (EMA weights swapped in by the caller)."""
    import torch.nn.functional as F
    from PIL import Image
    from exp44.data import TestSet
    ds = TestSet(os.path.join(root, "Imgs"), size, model.encoder.mean, model.encoder.std)
    model.eval()
    tot = 0.0
    for i in range(len(ds)):
        b = ds[i]
        gt = np.asarray(Image.open(os.path.join(root, "GT", b["name"] + ".png")).convert("L"), np.float32)
        gt /= (gt.max() + 1e-8)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pr = model.predict(b["image"][None].to(device)).float()
        res = F.interpolate(pr, size=gt.shape, mode="bilinear", align_corners=False).squeeze().cpu().numpy()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        tot += np.abs(res - gt).mean()
    model.train()
    return tot / len(ds)


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--img_dir", required=True); p.add_argument("--scribble_dir", required=True)
    p.add_argument("--pseudo_dir", required=True); p.add_argument("--alp_dir", default=None)
    p.add_argument("--no_alp", action="store_true", help="ignore ALP maps (baseline: plain pseudo-mask loss)")
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--size", type=int, default=672)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--lr_lora", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=8); p.add_argument("--lora_alpha", type=float, default=16.0)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--rho", type=float, default=0.05, help="sharpness-aware radius; 0 disables (halves step cost)")
    p.add_argument("--q", type=float, default=0.5, help="GCE exponent; 0 = BCE")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--w_fac", type=float, default=0.3); p.add_argument("--fac_kernel", default="feature", choices=["feature", "rgb"])
    p.add_argument("--w_zoom", type=float, default=0.5); p.add_argument("--w_ual", type=float, default=0.0)
    p.add_argument("--teacher_beta", type=float, default=1.0); p.add_argument("--teacher_tau", type=float, default=0.8)
    p.add_argument("--teacher_start", type=float, default=3.0, help="epoch at which EMA-teacher terms (relabel, zoom) switch on")
    p.add_argument("--ramp_epochs", type=float, default=3.0)
    p.add_argument("--holdout_pct", type=int, default=10)
    p.add_argument("--scribble_fg", type=int, default=1); p.add_argument("--scribble_bg", type=int, default=2)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--max_steps", type=int, default=0, help="stop early (timing / smoke test)")
    p.add_argument("--resume", default=None)
    p.add_argument("--camo_val_root", default=None,
                   help="[user rule] CAMO test dir with Imgs/ and GT/: per-epoch EMA MAE -> ema_camobest.pth (Exp.42 protocol)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(a.device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not a.no_amp) else None

    model = FARNet(a.encoder, not a.no_pretrained, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
                   grad_checkpointing=a.grad_ckpt).to(device)
    if a.size % model.patch:
        raise SystemExit(f"--size must be a multiple of the patch size {model.patch}")
    mean, std = model.encoder.mean, model.encoder.std
    alp_dir = None if a.no_alp else a.alp_dir
    tr_ids, ho_ids = split_holdout(list(list_stems(a.img_dir)), a.holdout_pct, seed=0)
    kw = dict(size=a.size, mean=mean, std=std, fg_value=a.scribble_fg, bg_value=a.scribble_bg)
    ds_tr = WSCODTrain(a.img_dir, a.scribble_dir, a.pseudo_dir, alp_dir, train=True, stems=tr_ids, **kw)
    ds_ho = WSCODTrain(a.img_dir, a.scribble_dir, a.pseudo_dir, None, train=False, stems=ho_ids, **kw) if ho_ids else None
    print("scribble values in first files:", ds_tr.check_scribble_values())
    g = torch.Generator(); g.manual_seed(a.seed)
    dl_tr = DataLoader(ds_tr, a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                       pin_memory=device.type == "cuda", generator=g,
                       worker_init_fn=lambda w: random.seed(a.seed * 1000 + w))
    dl_ho = DataLoader(ds_ho, a.batch, shuffle=False, num_workers=a.workers) if ds_ho and len(ds_ho) else None

    steps_per_epoch = len(dl_tr)
    total = a.epochs * steps_per_epoch
    opt = build_optimizer(model, a.lr, a.lr_lora, a.wd)
    sched = warmup_cosine(opt, int(a.warmup_epochs * steps_per_epoch), total)
    ema = EMA(model, a.ema)
    sa = SharpnessAware(model.trainable_parameters(), a.rho) if a.rho > 0 else None
    loss_fn = FARLoss(w_fac=a.w_fac, w_ual=a.w_ual, q=a.q, lam=a.lam, teacher_tau=a.teacher_tau,
                      teacher_beta=a.teacher_beta, fac_kernel=a.fac_kernel)
    start, step, best = 0, 0, -1.0
    camo_best = 1.0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu")
        model.load_trainable_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, step, best = ck["epoch"], ck["step"], ck.get("best", -1.0)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    n_tr = sum(p.numel() for p in model.trainable_parameters())
    print(f"train {len(ds_tr)} | held-out {len(ds_ho) if ds_ho else 0} | trainable params {n_tr/1e6:.2f}M | alp={'on' if alp_dir else 'off'}")
    log_path = os.path.join(a.out, "log.csv")

    def autocast():
        return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None)

    def teacher_fn(x):
        with ema.swap(model), autocast():
            return model.predict(x)

    for epoch in range(start, a.epochs):
        model.train()
        t0, agg, n = time.time(), {}, 0
        for batch in dl_tr:
            img = batch["image"].to(device, non_blocking=True)
            scrib = batch["scribble"].to(device); pseudo = batch["pseudo"].to(device)
            alp = batch["alp"].to(device) if "alp" in batch else None
            ep = step / steps_per_epoch
            ramp = min(1.0, max(0.0, (ep - a.teacher_start) / max(a.ramp_epochs, 1e-6)))  # teacher terms
            reg_ramp = min(1.0, (ep + 1e-9) / max(a.ramp_epochs, 1e-6))                     # affinity / UAL terms
            use_teacher = ep >= a.teacher_start
            teacher = teacher_fn(img) if (use_teacher and alp is not None and a.teacher_beta > 0) else None
            ztargets = []
            if use_teacher and a.w_zoom > 0:
                ref = torch.maximum(pseudo, (scrib == 1).float())
                ztargets = zoom_targets(img, object_boxes(ref), teacher_fn)

            def closure():
                with autocast():
                    out = model(img)
                loss, lg = loss_fn(out, scrib, pseudo, alp, teacher, img, teacher_ramp=ramp, reg_ramp=reg_ramp)
                if ztargets:
                    lz = zoom_loss_from_targets(out["final"], ztargets)
                    loss = loss + a.w_zoom * ramp * lz
                    lg["zoom"] = lz.detach()
                return loss, lg

            opt.zero_grad(set_to_none=True)
            loss, lg = closure()
            loss.backward()
            if sa is not None:
                sa.perturb()
                opt.zero_grad(set_to_none=True)
                closure()[0].backward()
                sa.restore()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            opt.step(); sched.step(); ema.update(model)
            step += 1; n += 1
            for k, v in lg.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {step}")
            if a.max_steps and step >= a.max_steps:
                break
        row = {"epoch": epoch + 1, "step": step, "lr": opt.param_groups[0]["lr"],
               "sec": round(time.time() - t0, 1), **{k: v / max(n, 1) for k, v in agg.items()}}
        if dl_ho is not None:
            with ema.swap(model):
                wv = weak_validation(model, dl_ho, device, amp_dtype)
            row.update({f"weak_{k}": v for k, v in wv.items()})
        ema_sd = {k: v.cpu() for k, v in ema.shadow.items()}
        if a.camo_val_root:
            with ema.swap(model):
                row["camo_mae"] = camo_val_mae(model, a.camo_val_root, a.size, device, amp_dtype)
            if row["camo_mae"] < camo_best:
                camo_best = row["camo_mae"]
                torch.save({"model": ema_sd, "epoch": epoch + 1, "camo_mae": camo_best, "args": vars(a)},
                           os.path.join(a.out, "ema_camobest.pth"))
        if dl_ho is not None and row["weak_score"] > best:
            best = row["weak_score"]
            torch.save({"model": ema_sd, "epoch": epoch + 1, "args": vars(a)}, os.path.join(a.out, "ema_weakbest.pth"))
        if (epoch + 1) % a.save_every == 0 or epoch + 1 == a.epochs:
            torch.save({"model": ema_sd, "epoch": epoch + 1, "args": vars(a)}, os.path.join(a.out, f"ema_ep{epoch+1:03d}.pth"))
        torch.save({"model": model.trainable_state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch + 1, "step": step, "best": best, "args": vars(a)},
                   os.path.join(a.out, "ckpt_last.pth"))
        with open(os.path.join(a.out, "log.jsonl"), "a") as fj:  # [RJ] unambiguous per-epoch log (log.csv shifts columns)
            fj.write(json.dumps({k: (float(v) if not isinstance(v, (int, str)) else v) for k, v in row.items()}) + "\n")
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    torch.save({"model": {k: v.cpu() for k, v in ema.shadow.items()}, "epoch": a.epochs, "args": vars(a)},
               os.path.join(a.out, "ema_last.pth"))


if __name__ == "__main__":
    main()
