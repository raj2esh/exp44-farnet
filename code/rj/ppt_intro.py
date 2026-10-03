"""CPU-only: intro images (contrast-ranked), scribble coverage stats, dataset counts."""
import os, json, numpy as np, cv2
from PIL import Image
OUT = '/scratch/t25089/RJ/exp44_farnet/ppt_figs/intro'; os.makedirs(OUT, exist_ok=True)
T = '/scratch/t25089/RJ/data/TestDataset'; D = '/scratch/t25089/RJ/data/TrainDataset'
res = []
for ds in ['CAMO', 'COD10K']:
    fs = sorted(os.listdir(f'{T}/{ds}/Imgs'))
    for f in fs[::max(1, len(fs) // 250)]:
        st = f.rsplit('.', 1)[0]
        im = cv2.imread(f'{T}/{ds}/Imgs/{f}'); g = cv2.imread(f'{T}/{ds}/GT/{st}.png', 0)
        if im is None or g is None: continue
        g = g > 127
        if g.mean() < 0.05 or g.mean() > 0.5: continue
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
        ring = cv2.dilate(g.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool) & ~g
        dE = np.linalg.norm(lab[g].mean(0) - lab[ring].mean(0))
        res.append((dE, ds, f, st, float(g.mean())))
res.sort()
pick = res[:6] + res[-3:]
meta = []
for dE, ds, f, st, a in pick:
    im = Image.open(f'{T}/{ds}/Imgs/{f}').convert('RGB'); g = Image.open(f'{T}/{ds}/GT/{st}.png').convert('L')
    w = 640; h = int(im.height * w / im.width)
    im.resize((w, h)).save(f'{OUT}/{ds}_{st}.jpg', quality=92); g.resize((w, h)).save(f'{OUT}/{ds}_{st}_gt.png')
    meta.append(dict(ds=ds, stem=st, deltaE=float(dE), area=a))
cov = []; nfg = []; nbg = []
fs = sorted(os.listdir(f'{D}/Scribble'))
for f in fs:
    s = np.array(Image.open(f'{D}/Scribble/{f}'))
    cov.append(((s == 1) | (s == 2)).mean()); nfg.append((s == 1).mean()); nbg.append((s == 2).mean())
stats = dict(n_scribbles=len(fs), coverage_mean=float(np.mean(cov)), coverage_median=float(np.median(cov)),
             fg_mean=float(np.mean(nfg)), bg_mean=float(np.mean(nbg)),
             n_train_imgs=len(os.listdir(f'{D}/Imgs')), n_camo_train=len([x for x in os.listdir(f'{D}/Imgs') if x.startswith('camo') or x.startswith('CAMO')]),
             tests={ds: len(os.listdir(f'{T}/{ds}/Imgs')) for ds in ['CAMO', 'COD10K', 'NC4K']})
json.dump(dict(pick=meta, scribble=stats), open(f'{OUT}/intro_meta.json', 'w'), indent=1)
print(json.dumps(stats, indent=1)); print(meta)
