"""Exploratory: R5 refined to check the confidence of the agent that holds selection (recognizer q for PAL-3/PAL-4 proposals).
Runs PAL-0, PAL-3, PAL-4, PAL-5 at rho = 0.8 for shift 0 and 0.6 (DB2, DB3) and the DB6 within/cross-day pair, with the same
trial seeds as the main run, and writes out/refined_r5.json with the advantage over user-only and the losses to shift and drift."""
import sys, os, re, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _p in ('/home/claude/sim', '/home/claude/realrun'):
    if os.path.isdir(_p): sys.path.insert(0, _p)
import numpy as np, pandas as pd
import harness
from realdata import build, live_channels
from harness import run_trial, utility
harness.CORRECTED = "q"
import argparse, realdata
ap = argparse.ArgumentParser(); ap.add_argument('--analysis', choices=['revised', 'archived'], default='revised'); A = ap.parse_args()
harness.SCORING = 'v2' if A.analysis == 'revised' else 'frozen'
realdata.PREP = 'train_only' if A.analysis == 'revised' else 'frozen'
RUN = 'out_rev' if A.analysis == 'revised' else 'out'
os.makedirs(RUN, exist_ok=True)
ROOT = 'ninapro' if os.path.isdir('ninapro') else '/home/claude/ninapro'
LV = ['PAL0', 'PAL3', 'PAL4', 'PAL5']
SUBJ = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/*.mat'))] + \
       [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/*.mat')) if '/DB3_s1/' not in p]
rows = []
for db, path in SUBJ:
    sid = int(re.search(r'/S(\d+)_', path).group(1)); seed = (2 if db == 'DB2' else 3) * 1000 + sid
    for sh in [0.0, 0.6]:
        S = build(db, path, 160, seed, shift=sh)
        for L in LV:
            rows.append(dict(db=db, subject=sid, cond=str(sh), level=L, U=float(np.mean([utility(run_trial(L, tr, 0.8)) for tr in S['trials']]))))
    print(db, sid, flush=True)
D6 = f'{ROOT}/db6'
for sid in [1, 2, 3, 4, 5]:
    d4, d5 = f'{D6}/S{sid}_D4_T1.mat', f'{D6}/S{sid}_D5_T1.mat'
    lv = live_channels('DB6', d4) & live_channels('DB6', d5) if A.analysis == 'archived' else None
    for cond, tr_f, te_f in [('within_day', d5, None), ('cross_day', d4, d5)]:
        S = build('DB6', tr_f, 160, 6000 + sid, test_path=te_f, live=lv, mask_path=d4)
        for L in LV:
            rows.append(dict(db='DB6', subject=sid, cond=cond, level=L, U=float(np.mean([utility(run_trial(L, tr, 0.8)) for tr in S['trials']]))))
    print('DB6', sid, flush=True)
df = pd.DataFrame(rows); df.to_csv(f'{RUN}/refined_r5_participant.csv', index=False)
R = {}
for db in ['DB2', 'DB3']:
    a = df[(df.db == db) & (df.cond == '0.0')].pivot(index='subject', columns='level', values='U')
    b = df[(df.db == db) & (df.cond == '0.6')].pivot(index='subject', columns='level', values='U')
    R[db] = dict(vs_user={L: float((a[L] - a.PAL0).mean()) for L in ['PAL3', 'PAL4']},
                 vs_user_pos={L: int(((a[L] - a.PAL0) > 0).sum()) for L in ['PAL3', 'PAL4']},
                 ctp={L: float((a[L] - np.maximum(a.PAL0, a.PAL5)).mean()) for L in ['PAL3', 'PAL4']},
                 shift_loss={L: float((a[L] - b[L]).mean()) for L in LV})
w = df[(df.db == 'DB6') & (df.cond == 'within_day')].pivot(index='subject', columns='level', values='U')
c = df[(df.db == 'DB6') & (df.cond == 'cross_day')].pivot(index='subject', columns='level', values='U')
R['DB6'] = dict(loss={L: float((w[L] - c[L]).mean()) for L in LV}, PAL3_cross_pos=int((c.PAL3 > 0).sum()))
json.dump(R, open(f'{RUN}/refined_r5.json', 'w'), indent=1)
print(json.dumps(R, indent=1))
