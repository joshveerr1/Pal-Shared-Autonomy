"""Review check: is the simple blend below user-only because of the pooling rule or because it pools a single window?
Revised analysis, rho = 0.8, no shift. Writes out_rev/blend_check.json."""
import sys, os, glob, re, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _p in ('/home/claude/sim', '/home/claude/realrun'):
    if os.path.isdir(_p): sys.path.insert(0, _p)
import numpy as np, realdata, harness
from realdata import build
from harness import run_trial, utility
harness.SCORING = 'v2'; realdata.PREP = 'train_only'; harness.CORRECTED = False
ROOT = 'ninapro' if os.path.isdir('ninapro') else '/home/claude/ninapro'
SUBJ = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/*.mat'))] + [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/*.mat')) if '/DB3_s1/' not in p]
res = {}; t0 = time.time()
for db, path in SUBJ:
    sid = int(re.search(r'/S(\d+)_', path).group(1)); seed = (2 if db == 'DB2' else 3) * 1000 + sid
    S = build(db, path, 160, seed, shift=0.0)
    r = {}
    for name, L, pool in [('PAL0','PAL0','window'), ('PAL5','PAL5','window'), ('PAL3','PAL3','window'), ('BLEND_window','BLEND','window'), ('BLEND_logb','BLEND','logb')]:
        harness.BLEND_POOL = pool
        outs = [run_trial(L, tr, 0.8) for tr in S['trials']]
        r[name] = dict(U=float(np.mean([utility(o) for o in outs])), succ=float(np.mean([o['success'] for o in outs])),
                       harm=float(np.mean([o['harm'] for o in outs])), wrong=float(np.mean([o['reason'] == 'wrong_grasp' for o in outs])) if 'reason' in outs[0] else None,
                       reasons={k: int(sum(o['reason'] == k for o in outs)) for k in set(o['reason'] for o in outs)})
    harness.BLEND_POOL = 'window'
    res[f'{db}_S{sid}'] = r
    print(db, sid, {k: round(v['U'], 3) for k, v in r.items()}, f'{time.time()-t0:.0f}s', flush=True)
json.dump(res, open('out_rev/blend_check.json', 'w'), indent=1)
