"""Exp.44 report -> results/TABLES.md. B1 rule (exp44 design §5): B1 must beat honest B0 by >= 0.020 Sm on 2 of 3 sets,
else the encoder premise fails and the plan stops. Honest B0 = per-image mean over seeds 0/1/2 of the epoch-200 EMA
(results/phaseB0/eval, base inference). Also vs Exp.42 best (test-selected). Paired bootstrap 10k, seed 0."""
import csv
import glob
import os
import sys
import numpy as np
sys.path.insert(0, '/scratch/t25089/RJ/SAM-RNet-exp42-amsp/analysis/phase05')
from p05_common import bootstrap_contrast  # noqa: E402
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'results')
R = os.path.abspath(R)
B0E = '/scratch/t25089/RJ/SAM-RNet-exp42-amsp/results/phaseB0/eval'
DS = ['CAMO', 'COD10K', 'NC4K']; M4 = ['Sm', 'wFm', 'MAE', 'Em']


def load(path):
    if not os.path.exists(path) and '/per_image_B1_plain_last_' in path:  # B1_plain was evaluated under tag 'B1_last'
        path = path.replace('/per_image_B1_plain_last_', '/per_image_B1_last_')
    return {r['fname']: r for r in csv.DictReader(open(path))} if os.path.exists(path) else None


tags = sorted({os.path.basename(p)[len('per_image_'):].rsplit('_', 1)[0] for p in glob.glob(f'{R}/per_image_*_*.csv')})
L = ['# Exp.44 FAR-Net tables\n', 'Inference: predict() at the training size, prob resized to image size; T1 metrics. '
     'Tags: *_last = fixed last-epoch EMA (design primary), *_weakbest = weak-label selected, *_camobest = CAMO-test-MAE '
     'selected (user rule; CAMO numbers selection-biased).\n', '```',
     f"{'Model':<16} {'Dataset':<8} {'N':>5} " + ' '.join(f'{m:>7}' for m in M4) + f" {'Max F':>7} {'Mean F':>7}"]
for t in tags:
    for ds in DS:
        rows = load(f'{R}/per_image_{t}_{ds}.csv')
        if rows is None:
            continue
        c = np.load(f'{R}/fcurve_{t}_{ds}.npz')['base'].mean(0)
        L.append(f"{t:<16} {ds:<8} {len(rows):>5} " + ' '.join(f"{np.mean([float(r['base_' + m]) for r in rows.values()]):>7.4f}" for m in M4)
                 + f" {c.max():>7.4f} {c.mean():>7.4f}")
L += ['```\n', '## Paired bootstrap vs honest B0 (seed-mean, ep200 EMA) and vs Exp.42 best\n', '```',
      f"{'Dataset':<8} {'Contrast':<34} {'Metric':<6} {'N':>5} {'Δ Mean':>8}   {'95% CI':<20}   Excl 0?"]
rule = {}
for t in tags:
    for ds in DS:
        a = load(f'{R}/per_image_{t}_{ds}.csv')
        seeds = [load(f'{B0E}/per_image_B0s{s}_e200_ema_{ds}.csv') for s in (0, 1, 2)]
        e42 = load(f'{B0E}/per_image_Exp42_best_{ds}.csv')
        if a is None:
            continue
        for name, ref in [('B0 (3-seed mean)', None), ('Exp.42 best', e42)]:
            if ref is None and any(x is None for x in seeds):
                continue
            keys = sorted(set(a) & (set(seeds[0]) if ref is None else set(ref)))
            for m in M4:
                av = [float(a[k]['base_' + m]) for k in keys]
                bv = ([np.mean([float(x[k]['base_' + m]) for x in seeds]) for k in keys] if ref is None
                      else [float(ref[k]['base_' + m]) for k in keys])
                mean, lo, hi, ex = bootstrap_contrast(av, bv)
                L.append(f"{ds:<8} {t + ' − ' + name:<34} {m:<6} {len(keys):>5} {mean:+.4f}   [{lo:+.4f}, {hi:+.4f}]   {ex}")
                if ref is None and m == 'Sm':
                    rule[(t, ds)] = mean >= 0.020 and lo > 0
L += ['```\n', 'B1 rule (design §5): beat honest B0 by >= 0.020 Sm (CI > 0) on >= 2 of 3 sets:', '```']
for t in tags:
    hits = [ds for ds in DS if rule.get((t, ds))]
    L.append(f"{t:<16} meets on {hits if hits else 'none'} -> {'PASS' if len(hits) >= 2 else 'FAIL'}")
L.append('```')

# ---- rung-to-rung ablation contrasts (design §5 rule: keep a piece if >= +0.003 Sm on >= 2 of 3 sets, CI > 0) ----
RUNGS = [('B2_robust', 'B1_plain'), ('B3_dsa', 'B2_robust'), ('B4_fac', 'B3_dsa'), ('B5_full', 'B4_fac'),
         ('B4_fac', 'B4_rgb'), ('B1_plain', 'B1_vitb')]
RUNGS += [(t[:-len('_last')], t[:-len('_e100_last')]) for t in tags if t.endswith('_e100_last')]
L += ['\n## Rung-to-rung contrasts (fixed last-epoch EMA checkpoints; paired bootstrap 10k, seed 0)\n', '```',
      f"{'Dataset':<8} {'Contrast':<30} {'Metric':<6} {'N':>5} {'Δ Mean':>8}   {'95% CI':<20}   Excl 0?"]
keep = {}
for a_, b_ in RUNGS:
    for ds in DS:
        A = load(f'{R}/per_image_{a_}_last_{ds}.csv'); B = load(f'{R}/per_image_{b_}_last_{ds}.csv')
        if A is None or B is None:
            continue
        keys = sorted(set(A) & set(B))
        for m in M4:
            mean, lo, hi, ex = bootstrap_contrast([float(A[k]['base_' + m]) for k in keys], [float(B[k]['base_' + m]) for k in keys])
            L.append(f"{ds:<8} {a_ + ' − ' + b_:<30} {m:<6} {len(keys):>5} {mean:+.4f}   [{lo:+.4f}, {hi:+.4f}]   {ex}")
            if m == 'Sm':
                keep[(a_, b_, ds)] = mean >= 0.003 and lo > 0
L += ['```\n', 'Keep rule (>= +0.003 Sm, CI > 0, on >= 2 of 3 sets):', '```']
for a_, b_ in RUNGS:
    n = sum((a_, b_, ds) in keep for ds in DS)
    if n:
        hits = [ds for ds in DS if keep.get((a_, b_, ds))]
        L.append(f"{a_ + ' vs ' + b_:<32} meets on {hits if hits else 'none'} of {n} -> {'KEEP' if len(hits) >= 2 else 'no gain'}")
L.append('```')
# ---- seed spread (fixed last-epoch EMA), for runs with _s<k> replicates ----
import re
fams = sorted({re.sub(r'_s\d+_last$', '', t) for t in tags if re.search(r'_s\d+_last$', t)})
if fams:
    L += ['\n## Seed spread (last-epoch EMA Sm; seed 0 = the original run)\n', '```']
    for f_ in fams:
        for ds in DS:
            vals = []
            for tg in [f_ + '_last'] + [f'{f_}_s{k}_last' for k in (1, 2, 3, 4)]:
                rr = load(f'{R}/per_image_{tg}_{ds}.csv')
                if rr is not None:
                    vals.append(np.mean([float(r['base_Sm']) for r in rr.values()]))
            if len(vals) > 1:
                L.append(f"{f_:<14} {ds:<8} n={len(vals)} Sm mean {np.mean(vals):.4f} sd {np.std(vals, ddof=1):.4f} range {max(vals) - min(vals):.4f}")
    L.append('```')
for f in sorted(glob.glob(f'{R}/../data/_alp_summary.json')) + sorted(glob.glob('/scratch/t25089/RJ/data/TrainDataset/ALP_exp44/_alp_summary.json')):
    L += ['\n## A1 ALP audit (_alp_summary.json)\n', '```', open(f).read().rstrip(), '```']
open(f'{R}/TABLES.md', 'w').write('\n'.join(L) + '\n')
print('wrote', f'{R}/TABLES.md')
