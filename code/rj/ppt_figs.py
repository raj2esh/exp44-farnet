"""One-off figure extraction for the Exp.44 presentation (read-only w.r.t. experiments; writes under exp44_farnet/ppt_figs)."""
import csv, os, sys, json
import numpy as np, cv2, torch, torch.nn.functional as F
from PIL import Image
OUT = '/scratch/t25089/RJ/exp44_farnet/ppt_figs'; os.makedirs(OUT, exist_ok=True)
E = '/scratch/t25089/RJ/exp44_farnet'; SR = '/scratch/t25089/RJ/SAM-RNet-exp42-amsp'
D = '/scratch/t25089/RJ/data/TrainDataset'; T = '/scratch/t25089/RJ/data/TestDataset'
sys.path.insert(0, f'{E}/code'); sys.path.insert(0, SR)
from exp44 import FARNet
from exp44.data import TestSet
from exp44.losses import arbitration_weights
from exp44.zoom import object_boxes
dev = torch.device('cuda')

def rd(p): return {r['fname']: r for r in csv.DictReader(open(p))}
# ---------- 1. size / component analysis on all test images ----------
rows = []
for ds in ['CAMO', 'COD10K', 'NC4K']:
    P = {k: rd(p) for k, p in [('B5', f'{E}/results/per_image_B5_full_last_{ds}.csv'), ('B1', f'{E}/results/per_image_B1_last_{ds}.csv'),
                               ('E42', f'{SR}/results/phaseB0/eval/per_image_Exp42_best_{ds}.csv'),
                               ('B0', f'{SR}/results/phaseB0/eval/per_image_B0s0_e200_ema_{ds}.csv')]}
    for fn in P['B5']:
        g = cv2.imread(f'{T}/{ds}/GT/{fn.rsplit(".",1)[0]}.png', 0) > 127
        n, _ = cv2.connectedComponents(g.astype(np.uint8))
        rows.append(dict(ds=ds, fname=fn, area=g.mean(), ncomp=n - 1, **{f'{k}_Sm': P[k][fn]['base_Sm'] for k in P},
                         **{f'{k}_MAE': P[k][fn]['base_MAE'] for k in P}))
with open(f'{OUT}/per_image_size.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('size table', len(rows), flush=True)

# ---------- 2. pick qualitative examples ----------
def fl(r, k): return float(r[k])
sel = {}
for ds, nimp in [('COD10K', 3), ('CAMO', 2), ('NC4K', 2)]:
    rr = [r for r in rows if r['ds'] == ds]
    imp = sorted(rr, key=lambda r: fl(r, 'B5_Sm') - fl(r, 'E42_Sm'), reverse=True)[:nimp]
    fail = sorted(rr, key=lambda r: fl(r, 'B5_Sm'))[:3]
    sel[ds] = [('gain', r['fname']) for r in imp] + [('fail', r['fname']) for r in fail]
json.dump(sel, open(f'{OUT}/selection.json', 'w'), indent=1)

# ---------- 3. models ----------
def load44(run):
    ck = torch.load(f'{E}/runs/{run}/ema_last.pth', map_location='cpu', weights_only=False); a = ck['args']
    m = FARNet(a['encoder'], True, lora_r=a['lora_r'], lora_alpha=a['lora_alpha']).to(dev); m.load_trainable_state_dict(ck['model']); return m.eval()
B5 = load44('B5_full'); B1 = load44('B1_plain')
from custom_arch_pvt import CustomSAMRNetPVT
from torchvision import transforms
def load42(p):
    m = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(dev)
    sd = torch.load(f'{SR}/{p}', map_location=dev, weights_only=False)
    m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=True); return m.eval()
E42 = load42('snapshots/SAM_RNet_Exp42/Net_epoch_best.pth'); B0 = load42('snapshots/B0/seed0/Net_epoch_200_ema.pth')
tf42 = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
mean = torch.tensor(B5.encoder.mean).view(1, 3, 1, 1).to(dev); std = torch.tensor(B5.encoder.std).view(1, 3, 1, 1).to(dev)

def prep44(pil):
    x = torch.from_numpy(np.array(pil)).permute(2, 0, 1).float()[None] / 255.
    x = F.interpolate(x, size=(672, 672), mode='bilinear', align_corners=False, antialias=True).clamp(0, 1).to(dev)
    return (x - mean) / std
def p44(m, pil):
    W, H = pil.size
    with torch.no_grad(): p = m.predict(prep44(pil))
    return F.interpolate(p, size=(H, W), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
def p42(m, pil):
    W, H = pil.size
    with torch.no_grad(): p = torch.sigmoid(m(tf42(pil)[None].to(dev))[4])
    return F.interpolate(p, size=(H, W), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
def save(a, path, maxw=512):
    a = np.asarray(a); a = (a * 255).clip(0, 255).astype(np.uint8) if a.dtype != np.uint8 else a
    im = Image.fromarray(a); 
    if im.width > maxw: im = im.resize((maxw, int(im.height * maxw / im.width)))
    im.save(path)

meta = []
for ds, items in sel.items():
    for kind, fn in items:
        st = fn.rsplit('.', 1)[0]; d = f'{OUT}/qual/{ds}_{st}'; os.makedirs(d, exist_ok=True)
        pil = Image.open(f'{T}/{ds}/Imgs/{fn}' if os.path.exists(f'{T}/{ds}/Imgs/{fn}') else f'{T}/{ds}/Imgs/{st}.jpg').convert('RGB')
        g = np.array(Image.open(f'{T}/{ds}/GT/{st}.png').convert('L'))
        save(np.array(pil), f'{d}/img.png'); save(g, f'{d}/gt.png')
        for name, fn_ in [('B5', lambda: p44(B5, pil)), ('B1', lambda: p44(B1, pil)), ('E42', lambda: p42(E42, pil)), ('B0', lambda: p42(B0, pil))]:
            save(fn_(), f'{d}/{name}.png')
        r = next(x for x in rows if x['ds'] == ds and x['fname'] == fn)
        meta.append(dict(dir=os.path.basename(d), kind=kind, **{k: r[k] for k in r}))
json.dump(meta, open(f'{OUT}/qual_meta.json', 'w'), indent=1)
print('qual done', flush=True)

# ---------- 4. training-side pseudo-label examples ----------
stems = sorted(os.path.splitext(f)[0] for f in os.listdir(f'{D}/Imgs'))
stats = []
rng = np.random.RandomState(0)
for s in rng.choice(stems, 400, replace=False):
    g = np.array(Image.open(f'{D}/GT/{s}.png').convert('L')) > 127
    m = np.array(Image.open(f'{D}/AMSP_Mask/{s}.png').convert('L').resize(g.shape[::-1])) > 127
    stats.append((s, ((m & g).sum() + 1) / ((m | g).sum() + 1), g.mean()))
stats.sort(key=lambda x: x[1])
pick = [('bad', x[0]) for x in stats[:3]] + [('med', stats[len(stats) // 2][0])] + [('good', x[0]) for x in stats[-2:]]
smalls = [x for x in stats if 0.005 < x[2] < 0.04 and x[1] > 0.7][:1]
pick += [('small', x[0]) for x in smalls]
tmeta = []
for kind, s in pick:
    d = f'{OUT}/train/{s}'; os.makedirs(d, exist_ok=True)
    pil = Image.open(f'{D}/Imgs/{s}.jpg').convert('RGB'); W, H = pil.size
    sc = np.array(Image.open(f'{D}/Scribble/{s}.png').convert('L'))
    ov = np.array(pil).copy(); k = np.ones((5, 5), np.uint8)
    ov[cv2.dilate((sc == 1).astype(np.uint8), k) > 0] = [255, 40, 40]; ov[cv2.dilate((sc == 2).astype(np.uint8), k) > 0] = [40, 120, 255]
    am = np.array(Image.open(f'{D}/AMSP_Mask/{s}.png').convert('L').resize((W, H))) / 255.
    alp = np.array(Image.open(f'{D}/ALP_exp44/{s}.png').convert('L').resize((W, H))) / 255.
    g = np.array(Image.open(f'{D}/GT/{s}.png').convert('L').resize((W, H))) / 255.
    w, _ = arbitration_weights(torch.tensor(am), torch.tensor(alp)); w = w.numpy()
    err = ((am > 0.5) != (g > 0.5))
    save(np.array(pil), f'{d}/img.png'); save(ov, f'{d}/scribble.png'); save(am, f'{d}/amsp.png'); save(alp, f'{d}/alp.png'); save(g, f'{d}/gt.png'); save(w, f'{d}/w.png')
    e = np.zeros((H, W, 3), np.uint8); e[err] = [255, 60, 60]; e[(w < 0.5)] = e[(w < 0.5)] // 2 + np.array([0, 120, 0], np.uint8); save(e, f'{d}/err_flag.png')
    save(p44(B5, pil), f'{d}/B5.png')
    iou = next(x[1] for x in stats if x[0] == s)
    tmeta.append(dict(stem=s, kind=kind, amsp_iou=float(iou), flagged_frac=float((w < 0.5).mean()), err_frac=float(err.mean()),
                      err_flagged=float((err & (w < 0.5)).sum() / max(err.sum(), 1)), sc_fg=int((sc == 1).sum()), sc_bg=int((sc == 2).sum())))
    if kind == 'small':
        ref = torch.tensor(am)[None, None].float()
        x = prep44(pil); x672 = F.interpolate(ref, size=(672, 672), mode='nearest')
        b = object_boxes(x672)[0]
        if b is not None:
            x0, y0, x1, y1 = b
            img672 = np.array(pil.resize((672, 672)))
            bx = img672.copy(); cv2.rectangle(bx, (x0, y0), (x1, y1), (255, 220, 0), 4); save(bx, f'{d}/zoom_box.png')
            crop = F.interpolate(x[:, :, y0:y1, x0:x1], size=(672, 672), mode='bilinear', align_corners=False)
            with torch.no_grad(): tz = B5.predict(crop)[0, 0].cpu().numpy()
            save(img672[y0:y1, x0:x1], f'{d}/zoom_crop.png'); save(tz, f'{d}/zoom_teacher.png')
            tmeta[-1]['zoom_box'] = b
json.dump(tmeta, open(f'{OUT}/train_meta.json', 'w'), indent=1)
print('train done', flush=True)

# ---------- 5. shapes, layer-mix weights, PCA ----------
shp = {}
x = prep44(Image.open(f'{D}/Imgs/{pick[-1][1]}.jpg').convert('RGB'))
with torch.no_grad():
    feats = B5.encoder(x); shp['taps(blocks)'] = B5.encoder.taps; shp['tap_feats'] = [list(f.shape) for f in feats]
    mx = B5.mix(feats); shp['layermix'] = list(mx.shape)
    p16, p8, p4 = B5.pyramid(mx); shp['pyramid'] = [list(t.shape) for t in (p16, p8, p4)]
    stm = B5.stem(x); shp['stem'] = {k: list(v.shape) for k, v in stm.items()}
    lg = B5.decoder(p16, p8, p4, stm); shp['logits'] = [list(t.shape) for t in lg]
    shp['layermix_softmax_B5'] = B5.mix.w.softmax(0).tolist(); shp['layermix_softmax_B1'] = B1.mix.w.softmax(0).tolist()
    shp['n_trainable'] = sum(p.numel() for p in B5.parameters() if p.requires_grad)
    shp['n_total'] = sum(p.numel() for p in B5.parameters())
    shp['n_lora'] = sum(p.numel() for p in B5.encoder.lora_parameters())
    shp['per_module'] = {n: sum(p.numel() for p in m.parameters() if p.requires_grad) for n, m in [('mix', B5.mix), ('pyramid', B5.pyramid), ('stem', B5.stem), ('decoder', B5.decoder)]}
    ff = B5.encoder.frozen_features(x); fl_ = feats
    for tag, fs in [('frozen', ff), ('lora', fl_)]:
        for i, f in enumerate(fs):
            a = f[0].float().flatten(1).t(); a = a - a.mean(0)
            U, Sv, V = torch.pca_lowrank(a, q=3); pc = (a @ V[:, :3]).reshape(f.shape[2], f.shape[3], 3).cpu().numpy()
            pc = (pc - pc.min((0, 1))) / (np.ptp(pc, (0, 1)) + 1e-8); save(cv2.resize(pc, (336, 336), interpolation=cv2.INTER_NEAREST), f'{OUT}/pca_{tag}_tap{i}.png')
    save(np.array(Image.open(f'{D}/Imgs/{pick[-1][1]}.jpg').convert('RGB').resize((336, 336))), f'{OUT}/pca_img.png')
    for i, l in enumerate(lg): save(cv2.resize(torch.sigmoid(l)[0, 0].float().cpu().numpy(), (336, 336), interpolation=cv2.INTER_NEAREST), f'{OUT}/logit_s{i}.png')
json.dump(shp, open(f'{OUT}/shapes.json', 'w'), indent=1)
print(json.dumps(shp, indent=1))
