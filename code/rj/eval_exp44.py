"""Evaluate an Exp.44 checkpoint on one test set with the SAME metric code as every other WSCOD table
(analysis/phaseB0/b0_common.metric_job: T1 Sm / wFm / MAE / Em + plain F curve). Inference = Exp.44 predict()
at the training size, probability resized bilinearly to the image size (no flip, no zoom).
  python rj/eval_exp44.py --ckpt runs/B1_plain/ema_last.pth --tag B1_last --dataset CAMO --out results   (from code/)
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--dataset', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=6)
args = ap.parse_args()
TEST = '/scratch/t25089/RJ/data/TestDataset'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rj_job import job  # noqa: E402  (stdlib-only; metrics imported inside workers)
pool = Pool(args.workers)

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exp44 import FARNet  # noqa: E402
from exp44.data import TestSet  # noqa: E402

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)  # own checkpoint (contains args dict)
ca = ck['args']
device = torch.device('cuda')
model = FARNet(ca['encoder'], True, lora_r=ca['lora_r'], lora_alpha=ca['lora_alpha']).to(device)
model.load_trainable_state_dict(ck['model'])
model.eval()
ds = TestSet(f'{TEST}/{args.dataset}/Imgs', ca['size'], model.encoder.mean, model.encoder.std)
n = len(ds) if not args.limit else min(args.limit, len(ds))
rows, curves, jobs = [], [], []


def collect(j):
    r, c = j.get()
    rows.append(r)
    curves.append((r['fname'], c['base']))


t0 = time.time()
for i in range(n):
    b = ds[i]
    H, W = b['hw'].tolist()
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        pr = model.predict(b['image'][None].to(device)).float()
    prob = F.interpolate(pr, size=(H, W), mode='bilinear', align_corners=False).squeeze().cpu().numpy()
    gt = cv2.imread(f'{TEST}/{args.dataset}/GT/{b["name"]}.png', cv2.IMREAD_GRAYSCALE)
    jobs.append(pool.apply_async(job, (b['name'] + os.path.splitext(ds.files[b['name']])[1], gt, {'base': prob})))
    while len(jobs) > 4 * args.workers:
        collect(jobs.pop(0))
    if (i + 1) % 500 == 0:
        print(f'  [{args.tag} {args.dataset}] {i + 1}/{n} ({time.time() - t0:.0f}s)', flush=True)
pool.close()
for j in jobs:
    collect(j)
pool.join()
rows.sort(key=lambda r: r['fname']); curves.sort(key=lambda x: x[0])
os.makedirs(args.out, exist_ok=True)
with open(f'{args.out}/per_image_{args.tag}_{args.dataset}.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['dataset'] + list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow({'dataset': args.dataset, **r})
np.savez(f'{args.out}/fcurve_{args.tag}_{args.dataset}.npz', fnames=np.array([c[0] for c in curves]),
         base=np.stack([c[1] for c in curves]))
print(f'[{args.tag} {args.dataset}] done {len(rows)} images, epoch {ck.get("epoch")} ({time.time() - t0:.0f}s)', flush=True)
