"""Reproduction check (needs the Ninapro files): rerun the archived configuration at rho = 0.8 without shift and compare every
trial with logs/archived/trial_log_real.csv.gz.
  python code/run_real.py --analysis archived --only-rho08 --out out_repro
  python code/reproduction_check.py            # -> out_repro/reproduction_check.json"""
import json, os
import numpy as np, pandas as pd
a = pd.read_csv('logs/archived/trial_log_real.csv.gz', dtype={'shift': str})
r = pd.read_csv('out_repro/trial_log_real.csv.gz' if os.path.exists('out_repro/trial_log_real.csv.gz') else 'logs/reproduction/trial_log_real.csv.gz', dtype={'shift': str})
a = a[(a['shift'] == '0.0') & (a.rho == 0.8) & a.db.isin(['DB2', 'DB3'])]
m = a.merge(r, on=['db', 'subject', 'level', 'trial'], suffixes=('_a', '_r'))
res = {'n_trials': len(m)}
for c in ['U', 'success', 'harm', 'time', 'misfire', 'vetoes', 'overrides']:
    res[c + '_mismatch'] = int((np.abs(m[c + '_a'] - m[c + '_r']) > 1e-9).sum())
res['auth_relabelled'] = m[m.auth_a.astype(str) != m.auth_r.astype(str)].groupby('level').size().to_dict()
s = m.groupby(['db', 'subject', 'level']).U_r.mean().unstack()
res['PAL3_minus_PAL0'] = {db: round(float(v), 4) for db, v in (s.PAL3 - s.PAL0).groupby('db').mean().items()}
os.makedirs('out_repro', exist_ok=True); json.dump(res, open('out_repro/reproduction_check.json', 'w'), indent=1); print(res)
