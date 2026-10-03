"""Exp.44 train.py: also write each epoch row to <out>/log.jsonl. The original log.csv writes its header from the first
epoch only, so rows of later epochs that add loss terms (teacher / zoom terms switch on at epoch 3) are column-shifted.
log.jsonl is unambiguous; log.csv is kept as is (additive change)."""
import sys
p = sys.argv[1]
s = open(p).read()
assert 'log.jsonl' not in s, 'already patched'
old = '''        new = not os.path.exists(log_path)
'''
new = '''        with open(os.path.join(a.out, "log.jsonl"), "a") as fj:  # [RJ] unambiguous per-epoch log (log.csv shifts columns)
            fj.write(json.dumps({k: (float(v) if not isinstance(v, (int, str)) else v) for k, v in row.items()}) + "\\n")
        new = not os.path.exists(log_path)
'''
assert s.count(old) == 1
s = s.replace(old, new)
open(p, 'w').write(s)
print('patched', p)
