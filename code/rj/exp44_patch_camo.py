"""Add CAMO-test MAE model selection to Exp.44 train.py (standing user rule, 2026-10-02: every WSCOD training run
saves a best checkpoint by per-epoch CAMO-test MAE, like Exp.42/AMSP). Additive only: ema_last.pth (the design's
primary result) and ema_weakbest.pth are unchanged; a third file ema_camobest.pth is written.
MAE follows Train.py val(): EMA model, prediction resized to the GT size, per-image min-max normalisation,
mean |pred - gt/gt.max()|. (Exp.44's predict() applies sigmoid before the resize; Train.py upsamples logits first.)
Run once on the cluster copy: python exp44_patch_camo.py /scratch/t25089/RJ/exp44_farnet/code/train.py"""
import shutil
import sys

p = sys.argv[1]
s = open(p).read()
assert 'camo_val_root' not in s, 'already patched'
shutil.copy(p, p + '.orig')


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


rep('''    p.add_argument("--resume", default=None)''',
    '''    p.add_argument("--resume", default=None)
    p.add_argument("--camo_val_root", default=None,
                   help="[user rule] CAMO test dir with Imgs/ and GT/: per-epoch EMA MAE -> ema_camobest.pth (Exp.42 protocol)")''')
rep('''from exp44.zoom import object_boxes, zoom_loss_from_targets, zoom_targets
''', '''from exp44.zoom import object_boxes, zoom_loss_from_targets, zoom_targets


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
''')
rep('''    start, step, best = 0, 0, -1.0
''', '''    start, step, best = 0, 0, -1.0
    camo_best = 1.0
''')
rep('''        ema_sd = {k: v.cpu() for k, v in ema.shadow.items()}
''', '''        ema_sd = {k: v.cpu() for k, v in ema.shadow.items()}
        if a.camo_val_root:
            with ema.swap(model):
                row["camo_mae"] = camo_val_mae(model, a.camo_val_root, a.size, device, amp_dtype)
            if row["camo_mae"] < camo_best:
                camo_best = row["camo_mae"]
                torch.save({"model": ema_sd, "epoch": epoch + 1, "camo_mae": camo_best, "args": vars(a)},
                           os.path.join(a.out, "ema_camobest.pth"))
''')
open(p, 'w').write(s)
print('patched', p, '(original kept as train.py.orig)')
