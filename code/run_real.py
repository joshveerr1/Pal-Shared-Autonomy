"""Main real-data run: every policy and condition on recorded Ninapro EMG.
All policy parameters frozen from harness_frozen_v1 (simulation stage) + the simple-blend baseline.

  python code/run_real.py                          # revised analysis, frozen policies           -> out_rev/
  python code/run_real.py --corrected              # revised analysis, rule-corrected policies   -> out_rev_corrected/
  python code/run_real.py --analysis archived      # archived analysis (frozen scoring/preprocessing) -> out/
  python code/run_real.py --analysis archived --corrected                                       -> out_corrected/
  options: --out DIR, --db6-only, --only-rho08 (rho = 0.8 and no shift only; used for the reproduction check)

revised = scoring v2 (one event-level endpoint for every policy and the oracle; harness.SCORING) + preprocessing fitted on
the training repetitions only (realdata.PREP = "train_only"). archived = the scoring and preprocessing of the submitted paper.
"""
import sys, os, json, time, glob, re, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _p in ('/home/claude/sim', '/home/claude/realrun'):
    if os.path.isdir(_p): sys.path.insert(0, _p)
import numpy as np, pandas as pd
import realdata, harness
from realdata import build, live_channels
from harness import run_trial, utility, LEVELS

ap = argparse.ArgumentParser()
ap.add_argument('--analysis', choices=['revised', 'archived'], default='revised')
ap.add_argument('--corrected', action='store_true')
ap.add_argument('--out')
ap.add_argument('--db6-only', action='store_true')
ap.add_argument('--only-rho08', action='store_true')
A = ap.parse_args()
harness.CORRECTED = A.corrected
harness.SCORING = 'v2' if A.analysis == 'revised' else 'frozen'
realdata.PREP = 'train_only' if A.analysis == 'revised' else 'frozen'
harness.BLEND_POOL = 'logb' if A.analysis == 'revised' else 'window'   # review: pool the blend over the leaky belief
OUT = A.out or {('revised', False): 'out_rev', ('revised', True): 'out_rev_corrected',
                ('archived', False): 'out', ('archived', True): 'out_corrected'}[(A.analysis, A.corrected)]
os.makedirs(OUT, exist_ok=True)
RHOS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
SHIFTS = [0.0, 0.2, 0.4, 0.6]
N_TRIALS = 160
ROOT = 'ninapro' if os.path.isdir('ninapro') else '/home/claude/ninapro'
SUBJ = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/*.mat'))] + \
       [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/*.mat')) if '/DB3_s1/' not in p]


def row(db, sid, sh, rho, L, k, tr, o):
    return dict(db=db, subject=sid, shift=sh, rho=rho, level=L, trial=k, obj=o['obj'],
                intended=tr['g'], U=utility(o), success=o['success'], harm=o['harm'], time=o['time'],
                overrides=o['overrides'], vetoes=o['vetoes'], misfire=int(o['misfire'] > 0),
                handover=o['handover'], reason=o['reason'], auth=o['auth'], padded=tr.get('padded', 0), n_pad=tr.get('n_pad', 0),
                disagree=o['disagree'], accepted=o['accepted'], auto_right=o['auto_right'])


rows, qcs, t0 = [], [], time.time()
for db, path in ([] if A.db6_only else SUBJ):
    sid = int(re.search(r'/S(\d+)_', path).group(1))
    seed = (2 if db == 'DB2' else 3) * 1000 + sid
    for sh in ([0.0] if A.only_rho08 else SHIFTS):
        S = build(db, path, N_TRIALS, seed, shift=sh)
        if sh == 0.0: qcs.append(dict(db=db, subject=sid, seed=seed, **S['qc']))
        else: qcs.append(dict(db=db, subject=sid, seed=seed, shift=sh, acc_heldout_grasps=S['qc']['acc_heldout_grasps']))
        rhos = RHOS if (sh == 0.0 and not A.only_rho08) else [0.8]
        for rho in rhos:
            for L in LEVELS:
                for k, tr in enumerate(S['trials']):
                    rows.append(row(db, sid, sh, rho, L, k, tr, run_trial(L, tr, rho)))
    print(db, sid, f'{time.time()-t0:.0f}s', flush=True)
# DB6: real cross-day drift. Within-day: train and test on day 5 (odd vs even reps). Cross-day: train day 4, test day 5.
# archived: channel mask from both whole recordings; revised: mask from the day-4 training repetitions in both conditions,
# amplitude scale from the training repetitions of the training recording, nothing estimated on the evaluated repetitions.
D6 = f'{ROOT}/db6'
for sid in ([] if A.only_rho08 else [1, 2, 3, 4, 5]):
    seed = 6000 + sid
    d4, d5 = f'{D6}/S{sid}_D4_T1.mat', f'{D6}/S{sid}_D5_T1.mat'
    lv = live_channels('DB6', d4) & live_channels('DB6', d5) if A.analysis == 'archived' else None
    for cond, tr_f, te_f in [('within_day', d5, None), ('cross_day', d4, d5)]:
        S = build('DB6', tr_f, N_TRIALS, seed, test_path=te_f, live=lv, mask_path=d4)
        qcs.append(dict(db='DB6', subject=sid, seed=seed, condition=cond, **S['qc']))
        for rho in RHOS:
            for L in LEVELS:
                for k, tr in enumerate(S['trials']):
                    rows.append(row('DB6', sid, cond, rho, L, k, tr, run_trial(L, tr, rho)))
    print('DB6', sid, f'{time.time()-t0:.0f}s', flush=True)
df, qc = pd.DataFrame(rows), pd.DataFrame(qcs)
if A.db6_only:
    old = pd.read_csv(f'{OUT}/trial_log_real.csv.gz', dtype={'shift': str}); oq = pd.read_csv(f'{OUT}/quality_checks.csv')
    df = pd.concat([old[old.db != 'DB6'], df], ignore_index=True); qc = pd.concat([oq[oq.db != 'DB6'], qc], ignore_index=True)
df.to_csv(f'{OUT}/trial_log_real.csv.gz', index=False, compression='gzip')
qc.to_csv(f'{OUT}/quality_checks.csv', index=False)
json.dump(dict(analysis=A.analysis, corrected=A.corrected, scoring=harness.SCORING, prep=realdata.PREP, n_trials=len(df)),
          open(f'{OUT}/run_config.json', 'w'), indent=1)
print('done', len(df))
