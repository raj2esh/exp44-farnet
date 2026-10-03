"""Full report on Exp.44 B4_fac, B5_full, B4_rgb (30-epoch runs): settings, per-epoch CAMO-test MAE / weak score,
evaluation of all 3 checkpoints on CAMO / COD10K / NC4K, references (honest B0, Exp.42 best, B3_dsa), and paired-bootstrap
contrasts with the design's rules. Output: results/REPORT_B4_B5_B4rgb.md (regenerate any time; unfinished runs shown as such).
"""
import csv
import json
import os
import re
import sys
import numpy as np
sys.path.insert(0, '/scratch/t25089/RJ/SAM-RNet-exp42-amsp/analysis/phase05')
from p05_common import bootstrap_contrast  # noqa: E402

E = '/scratch/t25089/RJ/exp44_farnet'
R = f'{E}/results'
B0E = '/scratch/t25089/RJ/SAM-RNet-exp42-amsp/results/phaseB0/eval'
RUNS = ['B4_fac', 'B5_full', 'B4_rgb']
DS = ['CAMO', 'COD10K', 'NC4K']
M4 = ['Sm', 'wFm', 'MAE', 'Em']
CK = ['last', 'weakbest', 'camobest']
L = ['# Exp.44 — full report: B4_fac, B5_full, B4_rgb (30 epochs)\n',
     'All three: frozen DINOv3 ViT-L/16 + LoRA r=8, 672 px, batch 8, AdamW, 1 warm-up epoch + single cosine, EMA 0.999, '
     'seed 0, trained on the Exp.42 data (4038 images; 3638 train / 400 weak-label hold-out), weakly supervised '
     '(scribbles + AMSP masks + ALP; no GT). Base inference, T1 metrics. Checkpoints: last = fixed epoch-30 EMA (design '
     'primary); weakbest = best held-out weak-label score (no GT); camobest = best CAMO-test MAE (user rule; its CAMO '
     'numbers are selection-biased). Paired bootstrap 10,000 resamples, seed 0.\n']


def epochs(name):
    out = []
    p = f'{R}/{name}.log'
    if os.path.exists(p):
        for l in open(p):
            if l.startswith('epoch='):
                out.append({k: float(v) for k, v in re.findall(r'(\w+)=([0-9.eE+-]+)', l)})
    return out


def load(path):
    return {r['fname']: r for r in csv.DictReader(open(path))} if os.path.exists(path) else None


def done(name):
    p = f'{R}/run_{name}.log'
    return os.path.exists(p) and f'{name}_DONE' in open(p).read()


# ---- 1. settings ----
L += ['## 1. Settings\n', '```', f"{'Run':<9} {'ALP/DSA':<8} {'GCE q':<6} {'SAM rho':<8} {'FAC w':<6} {'FAC kernel':<11} {'zoom w':<7} {'status'}"]
for r in RUNS:
    p = f'{E}/runs/{r}/args.json'
    if os.path.exists(p):
        a = json.load(open(p))
        st = 'DONE' if done(r) else f'training ({len(epochs(r))}/30 epochs logged)'
        L.append(f"{r:<9} {'on' if a.get('alp_dir') and not a.get('no_alp') else 'off':<8} {a['q']:<6} {a['rho']:<8} "
                 f"{a['w_fac']:<6} {a['fac_kernel']:<11} {a['w_zoom']:<7} {st}")
L += ['```', 'B3_dsa (reference) = ALP/DSA on, q 0.5, rho 0.05, FAC 0, zoom 0. B4_fac adds FAC (feature kernel); B5_full adds '
      'zoom distillation on top of B4_fac; B4_rgb = B4_fac with an RGB kernel.\n']

# ---- 2. training curves ----
L += ['## 2. Training: per-epoch CAMO-test MAE (EMA) and weak-label score\n', '```',
      f"{'epoch':>5} " + ' '.join(f"{r + ' MAE':>13} {r + ' weak':>13}" for r in RUNS)]
eps = {r: {int(d['epoch']): d for d in epochs(r)} for r in RUNS}
for e in range(1, 31):
    cells = []
    for r in RUNS:
        d = eps[r].get(e)
        cells.append(f"{d['camo_mae']:>13.4f} {d['weak_score']:>13.4f}" if d else f"{'—':>13} {'—':>13}")
    L.append(f'{e:>5} ' + ' '.join(cells))
L += ['```\n', '```', f"{'Run':<9} {'best CAMO MAE':>13} {'@epoch':>6} {'best weak':>10} {'@epoch':>6} {'last-5 contains best MAE?':>26} {'s/epoch':>8}"]
for r in RUNS:
    ev = list(eps[r].values())
    if not ev:
        continue
    bm = min(ev, key=lambda d: d['camo_mae']); bw = max(ev, key=lambda d: d['weak_score'])
    n = int(max(eps[r]))
    L.append(f"{r:<9} {bm['camo_mae']:>13.4f} {int(bm['epoch']):>6} {bw['weak_score']:>10.4f} {int(bw['epoch']):>6} "
             f"{('yes -> e100 queued' if bm['epoch'] >= 26 else 'no') if n == 30 else '(running)':>26} {np.mean([d['sec'] for d in ev]):>8.0f}")
L.append('```\n')

# ---- 3. evaluation ----
L += ['## 3. Evaluation on the three test sets\n', '```',
      f"{'Model':<20} {'Dataset':<8} {'N':>5} {'Sm':>7} {'wFm':>7} {'MAE':>7} {'Em':>7} {'Max F':>7} {'Mean F':>7}"]


def row(tag, path_pi, path_fc, ds):
    rows = load(path_pi)
    if rows is None:
        return None
    v = [np.mean([float(x[f'base_{m}']) for x in rows.values()]) for m in M4]
    c = np.load(path_fc)
    c = (c['base'] if 'base' in c.files else c[c.files[-1]]).mean(0)
    return f"{tag:<20} {ds:<8} {len(rows):>5} " + ' '.join(f'{x:>7.4f}' for x in v) + f" {c.max():>7.4f} {c.mean():>7.4f}"


for ds in DS:
    refs = [('Exp.42 best (test-sel.)', f'{B0E}/per_image_Exp42_best_{ds}.csv', f'{B0E}/fcurve_Exp42_best_{ds}.npz'),
            ('B3_dsa last', f'{R}/per_image_B3_dsa_last_{ds}.csv', f'{R}/fcurve_B3_dsa_last_{ds}.npz')]
    for tag, pi, fc in refs:
        x = row(tag, pi, fc, ds)
        if x:
            L.append(x)
    seeds = [load(f'{B0E}/per_image_B0s{s}_e200_ema_{ds}.csv') for s in (0, 1, 2)]
    if all(seeds):
        v = [np.mean([np.mean([float(x[f'base_{m}']) for x in sd.values()]) for sd in seeds]) for m in M4]
        L.append(f"{'B0 honest (3 seeds)':<20} {ds:<8} {len(seeds[0]):>5} " + ' '.join(f'{x:>7.4f}' for x in v))
    for r in RUNS:
        for k in CK:
            x = row(f'{r}_{k}', f'{R}/per_image_{r}_{k}_{ds}.csv', f'{R}/fcurve_{r}_{k}_{ds}.npz', ds)
            L.append(x if x else f"{r + '_' + k:<20} {ds:<8}  (not evaluated yet)")
    L.append('')
L.append('```\n')
L += ['Checkpoint epochs: ' + '; '.join(
    f"{r}: last=30, weakbest={int(max(eps[r].values(), key=lambda d: d['weak_score'])['epoch'])}, "
    f"camobest={int(min(eps[r].values(), key=lambda d: d['camo_mae'])['epoch'])}" for r in RUNS if len(eps[r]) == 30) + '\n']

# ---- 4. contrasts ----
L += ['## 4. Paired bootstrap contrasts (fixed last-epoch EMA checkpoints)\n', '```',
      f"{'Dataset':<8} {'Contrast':<30} {'Metric':<6} {'N':>5} {'Δ Mean':>8}   {'95% CI':<20}   Excl 0?"]
verdict = {}
pairs = [('B4_fac', 'B3_dsa', 'design rule: keep FAC if >= +0.003 Sm on 2/3'),
         ('B5_full', 'B4_fac', 'H-C: zoom gain concentrated on COD10K'),
         ('B4_fac', 'B4_rgb', 'H-B: feature kernel > RGB kernel, CI excl 0'),
         ('B4_fac', 'B0', 'vs honest B0'), ('B5_full', 'B0', 'vs honest B0'), ('B4_rgb', 'B0', 'vs honest B0'),
         ('B4_fac', 'Exp42', 'vs Exp.42 best'), ('B5_full', 'Exp42', 'vs Exp.42 best'), ('B4_rgb', 'Exp42', 'vs Exp.42 best')]
for a, b, why in pairs:
    for ds in DS:
        A = load(f'{R}/per_image_{a}_last_{ds}.csv')
        if A is None:
            continue
        if b == 'B0':
            seeds = [load(f'{B0E}/per_image_B0s{s}_e200_ema_{ds}.csv') for s in (0, 1, 2)]
            if not all(seeds):
                continue
            keys = sorted(set(A) & set(seeds[0]))
            bv = {m: [np.mean([float(sd[k][f'base_{m}']) for sd in seeds]) for k in keys] for m in M4}
        else:
            B = load(f'{B0E}/per_image_Exp42_best_{ds}.csv') if b == 'Exp42' else load(f'{R}/per_image_{b}_last_{ds}.csv')
            if B is None:
                continue
            keys = sorted(set(A) & set(B))
            bv = {m: [float(B[k][f'base_{m}']) for k in keys] for m in M4}
        for m in M4:
            mean, lo, hi, ex = bootstrap_contrast([float(A[k][f'base_{m}']) for k in keys], bv[m])
            L.append(f"{ds:<8} {a + ' − ' + b:<30} {m:<6} {len(keys):>5} {mean:+.4f}   [{lo:+.4f}, {hi:+.4f}]   {ex}")
            if m == 'Sm':
                verdict[(a, b, ds)] = (mean, lo, hi)
L += ['```\n', '## 5. Verdicts\n', '```']
for a, b, why in pairs[:3]:
    got = {ds: verdict.get((a, b, ds)) for ds in DS}
    if not any(got.values()):
        L.append(f'{a} vs {b}: not available yet ({why})')
        continue
    s = ' | '.join(f"{ds} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]" for ds, v in got.items() if v)
    if a == 'B4_fac' and b == 'B3_dsa':
        hits = [ds for ds, v in got.items() if v and v[0] >= 0.003 and v[1] > 0]
        res = 'KEEP' if len(hits) >= 2 else 'no gain'
    elif b == 'B4_fac':
        sig = [ds for ds, v in got.items() if v and v[1] > 0]
        res = f'significant Sm gain on {sig if sig else "none"}' + (' (concentrated on COD10K)' if sig == ['COD10K'] else '')
    else:
        sig = [ds for ds, v in got.items() if v and v[1] > 0]
        res = f'feature > RGB with CI > 0 on {sig if sig else "none"}'
    L.append(f'{a} vs {b} ({why}): Sm {s} -> {res}')
L.append('```')
open(f'{R}/REPORT_B4_B5_B4rgb.md', 'w').write('\n'.join(L) + '\n')
print('wrote', f'{R}/REPORT_B4_B5_B4rgb.md')
