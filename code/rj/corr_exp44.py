"""Rank correlation between per-epoch selection signals (weak_score: held-out training scribbles + pseudo-mask IoU, no GT;
camo_mae: CAMO-test MAE) and test Sm of the periodic EMA checkpoints. Output results/corr/CORR_<run>.md"""
import csv
import glob
import os
import re
import sys
import numpy as np
from scipy.stats import spearmanr
name = sys.argv[1]
R = '/scratch/t25089/RJ/exp44_farnet/results'
C = f'{R}/corr'
ep = {}
for l in open(f'{R}/{name}.log'):
    if l.startswith('epoch='):
        d = dict(re.findall(r'(\w+)=([0-9.eE+-]+)', l))
        ep[int(d['epoch'])] = d
rows = []
for p in sorted(glob.glob(f'{C}/per_image_{name}_ep*_CAMO.csv')):
    e = int(re.search(r'_ep(\d+)_CAMO', p).group(1))
    sm = {}
    for ds in ('CAMO', 'COD10K', 'NC4K'):
        q = p.replace('_CAMO.csv', f'_{ds}.csv')
        if os.path.exists(q):
            r = list(csv.DictReader(open(q)))
            sm[ds] = np.mean([float(x['base_Sm']) for x in r])
    if len(sm) == 3 and e in ep:
        rows.append((e, float(ep[e].get('weak_score', 'nan')), float(ep[e].get('camo_mae', 'nan')), sm['CAMO'], sm['COD10K'], sm['NC4K']))
L = [f'# {name}: selection signals vs test Sm of periodic EMA checkpoints\n', '```',
     f"{'epoch':>5} {'weak_score':>10} {'camo_mae':>9} {'Sm CAMO':>8} {'Sm COD10K':>9} {'Sm NC4K':>8}"]
for r in rows:
    L.append(f'{r[0]:>5} {r[1]:>10.4f} {r[2]:>9.4f} {r[3]:>8.4f} {r[4]:>9.4f} {r[5]:>8.4f}')
L.append('```\n')
if len(rows) >= 3:
    a = np.array(rows)
    L += ['Spearman rank correlation (n = %d checkpoints):' % len(rows), '```']
    for j, ds in ((3, 'CAMO'), (4, 'COD10K'), (5, 'NC4K')):
        rw = spearmanr(a[:, 1], a[:, j]).correlation
        rc = spearmanr(-a[:, 2], a[:, j]).correlation
        L.append(f'{ds:<7} weak_score vs Sm: {rw:+.3f}   (-camo_mae) vs Sm: {rc:+.3f}')
    L.append('```')
open(f'{C}/CORR_{name}.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
