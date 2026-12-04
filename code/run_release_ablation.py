"""Decomposition of the scoring correction (rho = 0.8, no shift, revised preprocessing): v2 scoring with the release-window
failure switched off (a missed cue keeps the archived 1.6 s latency). Output: out_rev/ablation_release.csv.gz"""
import sys, os, re, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import realdata, harness
from realdata import build
from harness import run_trial, utility
realdata.PREP = 'train_only'; harness.SCORING = 'v2'; harness.RELEASE_WINDOW_FAILS = False
ROOT = 'ninapro'
SUBJ = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/*.mat'))] + \
       [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/*.mat')) if '/DB3_s1/' not in p]
rows = []
for db, path in SUBJ:
    sid = int(re.search(r'/S(\d+)_', path).group(1)); S = build(db, path, 160, (2 if db == 'DB2' else 3) * 1000 + sid)
    for L in ["PAL0", "BLEND", "PAL1", "PAL2", "PAL3", "PAL4", "PAL5", "Oracle"]:
        for k, tr in enumerate(S['trials']):
            o = run_trial(L, tr, 0.8)
            rows.append(dict(config='no_release_window', db=db, subject=sid, level=L, trial=k, U=utility(o), success=o['success'],
                             harm=o['harm'], time=o['time'], misfire=int(o['misfire'] > 0), reason=o['reason']))
    print(db, sid, flush=True)
pd.DataFrame(rows).to_csv('out_rev/ablation_release.csv.gz', index=False, compression='gzip'); print('done')
