"""CPU tests for Exp.44. Run:  python tests/test_exp44.py   (or pytest -q)

They check wiring and maths on random / synthetic data with a randomly initialised small ViT.
They do NOT measure accuracy on camouflage data.
"""
import math
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from exp44 import FARNet  # noqa: E402
from exp44.alp import affinity_label_propagation  # noqa: E402
from exp44.data import WSCODTrain, split_holdout  # noqa: E402
from exp44.lora import lora_disabled  # noqa: E402
from exp44.losses import (FARLoss, arbitration_weights, dsa_loss, feature_affinity_coherence,  # noqa: E402
                          gce_binary, partial_bce)
from exp44.optim import EMA, SharpnessAware, build_optimizer, warmup_cosine  # noqa: E402
from exp44.zoom import object_boxes, zoom_loss_from_targets, zoom_targets  # noqa: E402

SMALL = "vit_small_patch16_dinov3"


def unmute_layerscale(m):
    """Randomly initialised DINOv3 ViTs have LayerScale = 1e-5, which hides every attention
    change (LoRA included). Pretrained weights do not have this; set it to 1 for the tests."""
    with torch.no_grad():
        for blk in m.encoder.vit.blocks:
            for g in ("gamma_1", "gamma_2"):                 # timm Eva blocks (DINOv3)
                if getattr(blk, g, None) is not None:
                    getattr(blk, g).fill_(1.0)
            for ls in ("ls1", "ls2"):                        # timm VisionTransformer blocks (DINOv2)
                if hasattr(getattr(blk, ls, None), "gamma"):
                    getattr(blk, ls).gamma.fill_(1.0)
    return m


def small_model(**kw):
    torch.manual_seed(0)
    return unmute_layerscale(FARNet(encoder=SMALL, pretrained=False, **kw))


def test_model_shapes_and_freezing():
    m = small_model()
    x = torch.randn(2, 3, 96, 128)
    o = m(x)
    assert [tuple(l.shape[-2:]) for l in o["logits"]] == [(6, 8), (12, 16), (24, 32), (48, 64)]
    assert o["final"].shape == (2, 1, 96, 128) and o["feat"].shape == (2, 384, 6, 8)
    o["final"].mean().backward()
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert any("parametrizations" in n for n in names) and any(n.startswith("decoder") for n in names)
    assert not any(n.endswith("original") for n in names), "backbone weights must stay frozen"


def test_lora_is_identity_at_init_and_active_after():
    for name in (SMALL, "vit_small_patch14_reg4_dinov2"):
        torch.manual_seed(0)
        m = unmute_layerscale(FARNet(encoder=name, pretrained=False))
        p = m.encoder.patch
        x = torch.randn(1, 3, 6 * p, 6 * p)
        with torch.no_grad():
            a = m.encoder(x)[-1]
            assert torch.allclose(a, m.encoder.frozen_features(x)[-1]), "LoRA must start as identity"
            for l in m.encoder.loras:
                l.B.normal_(0, 0.05)
            b = m.encoder(x)[-1]
            assert (a - b).abs().max() > 1e-4, f"LoRA has no effect on {name}"
            with lora_disabled(m.encoder.loras):
                c = m.encoder(x)[-1]
            assert torch.allclose(a, c), "lora_disabled must give the pretrained features"


def test_partial_bce_and_gce():
    lg = torch.randn(2, 1, 8, 8, requires_grad=True)
    sc = torch.zeros(2, 1, 8, 8, dtype=torch.long)
    assert partial_bce(lg, sc).item() == 0.0
    sc[0, 0, 0, :] = 1
    sc[1, 0, 7, :] = 2
    partial_bce(lg, sc).backward()
    g = lg.grad != 0
    assert g[0, 0, 0].all() and g[1, 0, 7].all() and g.sum() == 16, "gradient only on scribble pixels"
    y = (torch.rand(2, 1, 8, 8) > 0.5).float()
    lg = lg.detach()
    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
    assert torch.allclose(gce_binary(lg, y, 1e-4), bce, atol=1e-3), "GCE -> BCE as q -> 0"
    p = torch.sigmoid(lg)
    pt = y * p + (1 - y) * (1 - p)
    assert torch.allclose(gce_binary(lg, y, 1.0), 1 - pt, atol=1e-5), "GCE = MAE at q = 1"
    # robustness property: GCE penalises a confidently-wrong pixel far less than BCE
    wrong = torch.tensor([[[[8.0]]]])
    assert gce_binary(wrong, torch.zeros(1, 1, 1, 1), 0.5).item() < 2.1 < F.binary_cross_entropy_with_logits(wrong, torch.zeros(1, 1, 1, 1)).item()


def test_arbitration_and_dsa():
    pseudo = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 2, 2)
    alp = torch.tensor([0.95, 0.02, 0.45, 0.99]).view(1, 1, 2, 2)
    w, u = arbitration_weights(pseudo, alp)
    assert torch.allclose(w.flatten(), torch.tensor([1.0, 0.04, 1.0, 0.02]), atol=1e-5)
    lg = torch.zeros(1, 1, 2, 2, requires_grad=True)
    teacher = torch.tensor([0.9, 0.1, 0.5, 0.6]).view(1, 1, 2, 2)
    loss, st = dsa_loss(lg, pseudo, alp, teacher, q=0.5)
    assert torch.isfinite(loss) and "dsa_teacher" in st
    # teacher term is active only where ALP disagrees AND the teacher is confident: pixel 1 only
    conf = torch.maximum(teacher, 1 - teacher) >= 0.8
    assert ((u > 0.5) & conf).flatten().tolist() == [False, True, False, False]
    base, _ = dsa_loss(lg, pseudo, None, None, q=0.5)
    assert torch.isfinite(base)


def test_feature_affinity_coherence():
    B, C, h, w = 1, 16, 8, 8
    torch.manual_seed(0)
    a, b = F.normalize(torch.randn(C), dim=0), F.normalize(torch.randn(C), dim=0)
    feat = torch.zeros(B, C, h, w)
    feat[:, :, :, :4] = a.view(1, C, 1, 1)
    feat[:, :, :, 4:] = b.view(1, C, 1, 1)
    const = torch.full((B, 1, h, w), 0.7)
    assert feature_affinity_coherence(const, feat).item() < 1e-7
    aligned = torch.zeros(B, 1, h, w); aligned[..., :4] = 1.0          # follows the feature regions
    crossed = torch.zeros(B, 1, h, w); crossed[:, :, :4, :] = 1.0      # cuts across them
    la, lc = feature_affinity_coherence(aligned, feat).item(), feature_affinity_coherence(crossed, feat).item()
    assert la < 0.2 * lc, (la, lc)
    img = torch.rand(B, 3, h, w)
    assert torch.isfinite(feature_affinity_coherence(aligned, feat, image=img))


def test_alp_two_clusters():
    torch.manual_seed(0)
    C, h, w = 32, 12, 12
    a, b = torch.randn(C), torch.randn(C)
    feat = torch.zeros(C, h, w)
    feat[:, :, :5] = a.view(C, 1, 1)
    feat[:, :, 5:] = b.view(C, 1, 1)
    feat = feat + 0.3 * torch.randn_like(feat)
    fg = torch.zeros(h, w); fg[6, 2] = 1.0                       # one foreground seed token
    bg = torch.zeros(h, w); bg[1, 6:12] = 1.0; bg[10, 6:12] = 1  # long background scribble
    prob, reach = affinity_label_propagation(feat, fg, bg, k=8)
    gt = torch.zeros(h, w, dtype=torch.bool); gt[:, :5] = True
    acc = ((prob > 0.5) == gt).float().mean().item()
    assert acc > 0.97, acc
    assert reach.min() >= 0 and reach.max() <= 1.0 + 1e-6


def test_zoom_boxes_and_loss():
    H, W = 96, 128
    ref = torch.zeros(3, 1, H, W)
    ref[0, 0, 40:52, 60:76] = 1          # small object -> zoom
    ref[1, 0, 5:90, 5:120] = 1           # large object -> no zoom
    boxes = object_boxes(ref)            # sample 2 has no foreground
    assert boxes[1] is None and boxes[2] is None and boxes[0] is not None
    x0, y0, x1, y1 = boxes[0]
    assert x0 <= 60 and y0 <= 40 and x1 >= 76 and y1 >= 52 and 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    assert abs((x1 - x0) / (y1 - y0) - W / H) < 0.1, "crop keeps the image aspect ratio"
    img = torch.randn(3, 3, H, W)
    fixed = torch.rand(1, 1, H, W) * 0.9 + 0.05
    tg = zoom_targets(img, boxes, lambda c: fixed.expand(c.shape[0], -1, -1, -1))
    assert len(tg) == 1 and tg[0][2].shape[-2:] == (y1 - y0, x1 - x0)
    lg = torch.zeros(3, 1, H, W, requires_grad=True)
    zoom_loss_from_targets(lg, tg).backward()
    assert lg.grad[0, 0, y0:y1, x0:x1].abs().sum() > 0 and lg.grad[1].abs().sum() == 0
    assert lg.grad[0, 0, :y0].abs().sum() == 0, "no gradient outside the crop"
    # the minimiser of the loss is the teacher itself
    lg2 = torch.zeros(3, 1, H, W)
    lg2[0, :, y0:y1, x0:x1] = torch.logit(tg[0][2][0])
    lg2.requires_grad_(True)
    zoom_loss_from_targets(lg2, tg).backward()
    assert lg2.grad.abs().max() < 1e-6


def test_optim_ema_sharpness():
    m = small_model()
    opt = build_optimizer(m, 5e-4, 2e-4, 1e-4)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(m.trainable_parameters()), "every trainable param in exactly one group"
    assert opt.param_groups[2]["lr"] == 2e-4 and opt.param_groups[2]["weight_decay"] == 0.0
    sch = warmup_cosine(opt, 10, 100, 0.01)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"]); opt.step(); sch.step()
    assert lrs[0] < lrs[9] and abs(lrs[9] - 5e-4) < 1e-9 and lrs[-1] < 0.02 * 5e-4 + 1e-6
    assert all(lrs[i] >= lrs[i + 1] for i in range(10, 99)), "single decay, no restarts"
    ema = EMA(m, 0.9)
    before = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for p in m.trainable_parameters():
            p.add_(1.0)
    ema.update(m)
    cur = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    with ema.swap(m):
        n0 = next(iter(before))
        inside = dict(m.named_parameters())[n0].detach().clone()
        assert not torch.allclose(inside, cur[n0]) and not torch.allclose(inside, before[n0])
    assert all(torch.equal(p, cur[n]) for n, p in m.named_parameters() if p.requires_grad), "swap must restore"
    sa = SharpnessAware(m.trainable_parameters(), 0.05)
    m(torch.randn(1, 3, 64, 64))["final"].mean().backward()
    sa.perturb()
    moved = math.sqrt(sum(((p - cur[n]) ** 2).sum().item() for n, p in m.named_parameters() if p.requires_grad))
    assert abs(moved - 0.05) < 1e-3, moved
    sa.restore()
    assert all(torch.allclose(p, cur[n], atol=1e-6) for n, p in m.named_parameters() if p.requires_grad)


def make_synthetic(root, n=12, size=96, noisy=True, seed=0):
    """Images with one bright rectangle; scribbles; a pseudo-mask with a planted error."""
    rng = np.random.RandomState(seed)
    for d in ("Imgs", "Scribble", "AMSP", "GT"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    for i in range(n):
        img = (rng.rand(size, size, 3) * 40 + 60).astype(np.uint8)
        y, x = rng.randint(10, size - 50), rng.randint(10, size - 50)
        hh, ww = rng.randint(24, 40), rng.randint(24, 40)
        img[y:y + hh, x:x + ww] = (rng.rand(hh, ww, 3) * 40 + 180).astype(np.uint8)
        gt = np.zeros((size, size), np.uint8); gt[y:y + hh, x:x + ww] = 255
        sc = np.zeros((size, size), np.uint8)
        sc[y + hh // 2 - 1:y + hh // 2 + 2, x + 4:x + ww - 4] = 1
        sc[2:5, 4:size - 4] = 2
        sc[size - 5:size - 2, 4:size - 4] = 2
        ps = gt.copy()
        if noisy:
            ps[y:y + hh // 2, x:x + ww] = 0          # pseudo-mask misses the top half of the object
        for d, arr in (("Imgs", img), ("Scribble", sc), ("AMSP", ps), ("GT", gt)):
            Image.fromarray(arr).save(os.path.join(root, d, f"im{i:03d}.png"))


def test_dataset_and_split():
    with tempfile.TemporaryDirectory() as r:
        make_synthetic(r)
        ds = WSCODTrain(f"{r}/Imgs", f"{r}/Scribble", f"{r}/AMSP", size=64, train=True)
        assert ds.check_scribble_values() == [0, 1, 2]
        b = ds[0]
        assert b["image"].shape == (3, 64, 64) and b["scribble"].shape == (1, 64, 64) and b["pseudo"].shape == (1, 64, 64)
        assert b["scribble"].dtype == torch.long and set(b["scribble"].unique().tolist()) <= {0, 1, 2}
        ev = WSCODTrain(f"{r}/Imgs", f"{r}/Scribble", f"{r}/AMSP", size=64, train=False)[0]
        assert (ev["scribble"] == 1).any() and (ev["scribble"] == 2).any()
        stems = [f"s{i}" for i in range(1000)]
        tr, ho = split_holdout(stems, 10, 0)
        assert not set(tr) & set(ho) and len(tr) + len(ho) == 1000 and 60 < len(ho) < 140
        assert split_holdout(stems, 10, 0) == (tr, ho)
        try:
            WSCODTrain(f"{r}/Imgs", f"{r}/Scribble", f"{r}/AMSP", size=64, fg_value=255).check_scribble_values()
            raise AssertionError("wrong scribble encoding must be rejected")
        except RuntimeError:
            pass


def test_end_to_end_train_and_predict():
    import precompute_alp
    import predict
    import train
    with tempfile.TemporaryDirectory() as r:
        make_synthetic(r, n=16)
        precompute_alp.main(["--img_dir", f"{r}/Imgs", "--scribble_dir", f"{r}/Scribble", "--out", f"{r}/ALP",
                             "--pseudo_dir", f"{r}/AMSP", "--gt_dir", f"{r}/GT", "--encoder", SMALL,
                             "--no_pretrained", "--size", "96", "--k", "8", "--device", "cpu"])
        assert len([f for f in os.listdir(f"{r}/ALP") if f.endswith(".png")]) == 16
        common = ["--img_dir", f"{r}/Imgs", "--scribble_dir", f"{r}/Scribble", "--pseudo_dir", f"{r}/AMSP",
                  "--encoder", SMALL, "--no_pretrained", "--size", "96", "--batch", "4", "--workers", "0",
                  "--device", "cpu", "--holdout_pct", "25", "--save_every", "1", "--lr", "2e-3"]
        # full method: ALP + teacher relabel + zoom + sharpness-aware, teacher switched on from the start
        train.main(common + ["--alp_dir", f"{r}/ALP", "--out", f"{r}/run", "--epochs", "2",
                             "--teacher_start", "0", "--ramp_epochs", "0.5", "--warmup_epochs", "0.2"])
        for f in ("ema_last.pth", "ckpt_last.pth", "log.csv", "ema_ep002.pth", "ema_weakbest.pth"):
            assert os.path.exists(f"{r}/run/{f}"), f
        head = open(f"{r}/run/log.csv").readline()
        assert "zoom" in head and "dsa_teacher" in head and "weak_score" in head, head
        # resume works
        train.main(common + ["--alp_dir", f"{r}/ALP", "--out", f"{r}/run", "--epochs", "3", "--teacher_start", "0",
                             "--resume", f"{r}/run/ckpt_last.pth"])
        assert os.path.exists(f"{r}/run/ema_ep003.pth")
        # ablation path: no ALP, no zoom, no SAM-optimiser, BCE
        train.main(common + ["--no_alp", "--w_zoom", "0", "--rho", "0", "--q", "0", "--w_fac", "0",
                             "--out", f"{r}/base", "--epochs", "1"])
        predict.main(["--ckpt", f"{r}/run/ema_last.pth", "--img_dir", f"{r}/Imgs", "--out", f"{r}/pred",
                      "--gt_dir", f"{r}/GT", "--no_pretrained", "--device", "cpu", "--flip", "--workers", "0"])
        pr = np.array(Image.open(f"{r}/pred/im000.png"))
        assert pr.shape == (96, 96) and pr.dtype == np.uint8


def test_training_reduces_loss_and_learns():
    """Wiring sanity: on an easy synthetic task with CLEAN pseudo-masks the loop must learn."""
    with tempfile.TemporaryDirectory() as r:
        make_synthetic(r, n=16, noisy=False)
        torch.manual_seed(0)
        m = small_model()
        ds = WSCODTrain(f"{r}/Imgs", f"{r}/Scribble", f"{r}/AMSP", size=96, train=False)
        batch = [ds[i] for i in range(8)]
        img = torch.stack([b["image"] for b in batch]); sc = torch.stack([b["scribble"] for b in batch])
        ps = torch.stack([b["pseudo"] for b in batch])
        opt = build_optimizer(m, 3e-3, 1e-3, 0.0)
        lf = FARLoss()
        iou = lambda: (((m.predict(img) > 0.5) & (ps > 0.5)).sum() / ((m.predict(img) > 0.5) | (ps > 0.5)).sum().clamp_min(1)).item()
        first = None
        for _ in range(40):
            opt.zero_grad()
            loss, _ = lf(m(img), sc, ps, image=img)
            loss.backward(); opt.step()
            first = first if first is not None else loss.item()
        assert loss.item() < 0.5 * first, (first, loss.item())
        assert iou() > 0.8, iou()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"{len(fns)} tests passed")
