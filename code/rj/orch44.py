"""
Overnight orchestrator (user, 2026-10-03: "if even reaching epoch 30 results get improving then start for 100 epoch;
do it automatically"). Runs every 60 s in tmux 'orch' on the cluster. Never touches jobs it did not start.

Rules
- 100-epoch extension: when a 30-epoch Exp.44 run finishes (results/run_<name>.log has '<name>_DONE'), read its per-epoch
  stdout (results/<name>.log 'epoch=.. camo_mae=..'). If its best CAMO-test MAE is in epochs 26-30 ("still improving at
  epoch 30") -> queue '<name>_e100' = same args + --epochs 100 (top priority). Decision logged in orch/decisions.txt.
- GPU is idle if it has NO compute process at all (single check; user: run immediately), and no job was launched on
  it by this orchestrator < 10 min ago (startup guard).
- Priority: P0 e100 extensions > P1 X5 audit (once all 5 X5 folds printed '[X5] saved') > P2 ladder (B5_full, B4_rgb,
  B1_vitb) > P3 seeds (B1_plain_s1/_s2, then 2 seeds of the leader = best mean last-epoch Sm over the 3 sets among
  finished B2..B5 runs at dequeue time) > P4 checkpoint/weak-score correlation evals of finished 30-epoch runs.
"""
import json
import os
import re
import subprocess
import time
import glob

E = '/scratch/t25089/RJ/exp44_farnet'
RS = f'{E}/results'
SR = '/scratch/t25089/RJ/SAM-RNet-exp42-amsp'
O = f'{RS}/orch'
os.makedirs(O, exist_ok=True)
ALP = '--alp_dir /scratch/t25089/RJ/data/TrainDataset/ALP_exp44'
ARGS = {
    'B1_plain': '--no_alp --q 0 --rho 0 --w_fac 0 --w_zoom 0',
    'B2_robust': '--no_alp --w_fac 0 --w_zoom 0',
    'B3_dsa': f'{ALP} --w_fac 0 --w_zoom 0',
    'B4_fac': f'{ALP} --w_zoom 0',
    'B5_full': ALP,
    'B4_rgb': f'{ALP} --fac_kernel rgb --w_zoom 0',
    'B1_vitb': '--no_alp --q 0 --rho 0 --w_fac 0 --w_zoom 0 --encoder vit_base_patch16_dinov3.lvd1689m',
}
STATE = f'{O}/state.json'
st = json.load(open(STATE)) if os.path.exists(STATE) else {
    'queue': [['P2', 'B5_full', 'train'], ['P2', 'B4_rgb', 'train'], ['P2', 'B1_vitb', 'train'],
              ['P3', 'B1_plain_s1', 'train'], ['P3', 'B1_plain_s2', 'train'],
              ['P3', 'LEADER_s1', 'seedleader'], ['P3', 'LEADER_s2', 'seedleader']],
    'decided': [], 'started': {}, 'x5_audit': 'pending'}


def log(msg):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())} UTC  {msg}'
    open(f'{O}/orch.log', 'a').write(line + '\n')
    print(line, flush=True)


def save():
    json.dump(st, open(STATE, 'w'), indent=1)


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def done(name):
    p = f'{RS}/run_{name}.log'
    return os.path.exists(p) and f'{name}_DONE' in open(p).read()


def epochs(name):
    p = f'{RS}/{name}.log'
    out = []
    if os.path.exists(p):
        for l in open(p):
            if l.startswith('epoch='):
                d = dict(re.findall(r'(\w+)=([0-9.eE+-]+)', l))
                out.append(d)
    return out


def mean_last_sm(name):
    import csv
    v = []
    for ds in ('CAMO', 'COD10K', 'NC4K'):
        p = f'{RS}/per_image_{name}_last_{ds}.csv'
        if not os.path.exists(p):
            return None
        rows = list(csv.DictReader(open(p)))
        v.append(sum(float(r['base_Sm']) for r in rows) / len(rows))
    return sum(v) / 3


def idle_gpus():
    busy = set(sh("nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader").split())
    idle = []
    for line in sh("nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader").strip().splitlines():
        i, b = [x.strip() for x in line.split(',')]
        if b not in busy:
            idle.append(int(i))
    return idle


def launch(name, kind, gpu):
    sess = 'o_' + re.sub(r'[^A-Za-z0-9_]', '_', name)
    if kind == 'train':
        base = re.sub(r'(_e100|_s\d+)$', '', name)
        extra = ARGS[base]
        if name.endswith('_e100'):
            extra += ' --epochs 100'
        m = re.search(r'_s(\d+)$', name)
        if m:
            extra += f' --seed {m.group(1)}'
        cmd = f'bash {E}/code/rj/run_one.sh {name} {gpu} {extra} > {RS}/run_{name}.log 2>&1'
    elif kind == 'x5audit':
        cmd = (f'cd {SR} && source ../env/bin/activate && CUDA_VISIBLE_DEVICES={gpu} python -u '
               f'analysis/expX/x5/x5_audit.py > {SR}/results/expX/X5/audit_run.log 2>&1')
    elif kind == 'corr':
        cmd = f'bash {E}/code/rj/run_corr.sh {name[len("CORR_"):]} {gpu} > {RS}/run_{name}.log 2>&1'
    else:
        raise ValueError(kind)
    subprocess.run(['tmux', 'new-session', '-d', '-s', sess, cmd])
    st['started'][name] = {'gpu': gpu, 'time': time.time(), 'session': sess}
    log(f'LAUNCH {name} ({kind}) on GPU {gpu} tmux {sess}')


seen = {}
log('orchestrator start')
while True:
    # 1. 100-epoch decisions for finished 30-epoch base runs
    for base in ARGS:
        if base in st['decided'] or not done(base):
            continue
        ep = epochs(base)
        if not ep:
            continue
        best = min(ep, key=lambda d: float(d['camo_mae']))
        be, n = int(best['epoch']), int(ep[-1]['epoch'])
        improving = be >= n - 4
        st['decided'].append(base)
        open(f'{O}/decisions.txt', 'a').write(
            f'{time.strftime("%Y-%m-%d %H:%M", time.gmtime())} {base}: best CAMO MAE {float(best["camo_mae"]):.4f} at epoch {be}/{n} '
            f'-> {"STILL IMPROVING -> queue " + base + "_e100" if improving else "plateaued/peaked earlier -> no extension"}\n')
        if improving:
            st['queue'].insert(0, ['P0', base + '_e100', 'train'])
        st['queue'].append(['P4', 'CORR_' + base, 'corr'])
        log(f'DECIDE {base}: best epoch {be}/{n} -> {"e100 queued" if improving else "no extension"}')
        save()
    # 2. X5 audit gate
    if st['x5_audit'] == 'pending':
        logs = [f'{SR}/results/expX/X5/train_fold{k}.log' for k in range(5)]
        if all(os.path.exists(p) and '[X5] saved' in open(p).read() for p in logs):
            st['queue'].insert(0 if not st['queue'] or st['queue'][0][0] != 'P0' else 1, ['P1', 'X5_audit', 'x5audit'])
            st['x5_audit'] = 'queued'
            log('X5 folds all finished -> X5 audit queued')
            save()
    # 3. assign idle GPUs
    now = time.time()
    recent = {v['gpu'] for v in st['started'].values() if now - v['time'] < 600}  # startup guard for my own launches
    idle = [g for g in idle_gpus() if g not in recent]
    for g in list(seen):
        if g not in idle:
            seen.pop(g)
    for g in idle:
        seen[g] = seen.get(g, 0) + 1
    ready = [g for g in idle if seen[g] >= 1]  # user 2026-10-02: launch immediately on an idle GPU
    st['queue'].sort(key=lambda q: q[0])  # stable: priority, then insertion order
    for g in ready:
        if not st['queue']:
            break
        pri, name, kind = st['queue'].pop(0)
        if kind == 'seedleader':
            cands = {b: mean_last_sm(b) for b in ('B2_robust', 'B3_dsa', 'B4_fac', 'B5_full')}
            cands = {b: v for b, v in cands.items() if v is not None}
            if not cands:
                st['queue'].append([pri, name, kind])  # no finished variant yet; retry later
                continue
            leader = max(cands, key=cands.get)
            name = f'{leader}_s{name[-1]}'
            log(f'LEADER for seeds = {leader} (mean last-epoch Sm {cands[leader]:.4f}; candidates {cands})')
            kind = 'train'
        launch(name, kind, g)
        seen[g] = -100
        save()
    save()
    if not st['queue'] and st['x5_audit'] != 'pending' and all(b in st['decided'] for b in ARGS) \
            and not any(q for q in st['queue']):
        log('queue empty and all decisions made; orchestrator sleeping (keeps checking for new decisions)')
    time.sleep(60)
