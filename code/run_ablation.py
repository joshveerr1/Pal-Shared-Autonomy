"""What drives the result: decomposition and arrival-gate tests at rho = 0.8, no shift, DB2 and DB3 (same trial seeds).

1. Decomposition of the revision: scoring v2 alone (archived preprocessing) and train-only preprocessing alone (archived
   scoring), for every policy. Together with the archived log (out/) and the revised log (out_rev/) this separates the
   effect of each correction.
2. Arrival gate (revised analysis, frozen policies): the simulated arrival cue fires at intent onset + offset windows
   (offset < 0 = false-early arrival during rest; > 0 = delayed arrival). PAL-3 is run at every offset; PAL2G is PAL-2 with
   only the PAL-3 arrival gate added, which isolates the initiation gate from PAL-3's other differences (threshold 1.5,
   recognizer selection, veto window).
Output: out_rev/ablation_trials.csv.gz
"""
import sys, os, re, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import realdata, harness
from realdata import build
from harness import run_trial, utility

N_TRIALS, RHO = 160, 0.8
ALL = ["PAL0", "BLEND", "PAL1", "PAL2", "PAL3", "PAL4", "PAL5", "Oracle"]
OFFSETS = [-3, -2, -1, 0, 1, 2]
ROOT = 'ninapro'
SUBJ = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/*.mat'))] + \
       [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/*.mat')) if '/DB3_s1/' not in p]
os.makedirs('out_rev', exist_ok=True)
rows, t0 = [], time.time()


def rec(config, db, sid, L, k, o, offset=0):
    rows.append(dict(config=config, db=db, subject=sid, level=L, trial=k, offset=offset, U=utility(o), success=o['success'],
                     harm=o['harm'], time=o['time'], misfire=int(o['misfire'] > 0), vetoes=o['vetoes'], reason=o['reason']))


for db, path in SUBJ:
    sid = int(re.search(r'/S(\d+)_', path).group(1))
    seed = (2 if db == 'DB2' else 3) * 1000 + sid
    # archived preprocessing, revised scoring
    realdata.PREP = 'frozen'; S = build(db, path, N_TRIALS, seed)
    harness.SCORING = 'v2'
    for L in ALL:
        for k, tr in enumerate(S['trials']):
            rec('scoring_only', db, sid, L, k, run_trial(L, tr, RHO))
    # revised preprocessing, archived scoring
    realdata.PREP = 'train_only'; S = build(db, path, N_TRIALS, seed)
    harness.SCORING = 'frozen'
    for L in ALL:
        for k, tr in enumerate(S['trials']):
            rec('prep_only', db, sid, L, k, run_trial(L, tr, RHO))
    # arrival gate, revised analysis
    harness.SCORING = 'v2'
    for off in OFFSETS:
        harness.ARRIVAL_OFFSET = off
        for L in ["PAL3", "PAL2G"]:
            for k, tr in enumerate(S['trials']):
                rec('arrival', db, sid, L, k, run_trial(L, tr, RHO), offset=off)
    harness.ARRIVAL_OFFSET = 0
    print(db, sid, f'{time.time()-t0:.0f}s', flush=True)
pd.DataFrame(rows).to_csv('out_rev/ablation_trials.csv.gz', index=False, compression='gzip')
print('done', len(rows))
