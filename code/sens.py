"""One-at-a-time sensitivity analysis of the author-set parameters (rho = 0.8, no shift, DB2 and DB3).
Each parameter is set to a low and a high value with all others at their frozen values. The baseline run is checked
against the main trial log first. Outcomes: PAL-3 minus user-only utility, CTP of PAL-3, simple blend minus user-only."""
import sys, os, json, re, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import realdata, harness
from realdata import build
from harness import run_trial

N_TRIALS, RHO = 160, 0.8
LV = ["PAL0", "BLEND", "PAL1", "PAL2", "PAL3", "PAL4", "PAL5"]
ROOT = 'ninapro'
SUBJ = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/*.mat'))] + \
       [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/*.mat')) if '/DB3_s1/' not in p]
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('--analysis', choices=['revised', 'archived'], default='revised'); A = ap.parse_args()
harness.SCORING = 'v2' if A.analysis == 'revised' else 'frozen'
realdata.PREP = 'train_only' if A.analysis == 'revised' else 'frozen'
RUN = 'out_rev' if A.analysis == 'revised' else 'out'
LOGF = f'{RUN}/trial_log_real.csv.gz' if os.path.exists(f'{RUN}/trial_log_real.csv.gz') else \
    ('logs/revised' if A.analysis == 'revised' else 'logs/archived') + '/trial_log_real.csv.gz'
log = pd.read_csv(LOGF, dtype={'shift': str})
log = log[(log['shift'] == '0.0') & (log.rho == RHO)].set_index(['db', 'subject', 'level', 'trial']).U

# (name, label, frozen value, low, high, kind)  kind: run = run_trial kwarg, mod = harness constant, force = trial rebuild, post = evaluation only
PARAMS = [
    ('leak', 'λ (belief memory)', 0.8, 0.6, 0.9, 'run'),
    ('EPS_ROBUST', 'Outlier weight', 0.10, 0.05, 0.20, 'mod'),
    ('THR_USER', 'User-led evidence threshold', 3.0, 2.0, 4.0, 'mod'),
    ('THR_SUP', 'Supervised evidence threshold', 1.5, 1.0, 2.0, 'mod'),
    ('AMP_ON', 'PAL-0 amplitude threshold', 0.30, 0.20, 0.40, 'mod'),
    ('C_WAIT', 'Cost of holding C_FN', 0.10, 0.05, 0.20, 'mod'),
    ('ddm_v', 'Veto drift v (1/s)', 2.5, 1.5, 3.5, 'run'),
    ('DDM_TER', 'Veto non-decision time (s)', 0.15, 0.10, 0.30, 'mod'),
    ('KAPPA_WRONG', 'Recognizer confidence when wrong', 0.76, 0.70, 0.82, 'mod'),
    ('FORCE_GAIN', 'Force gains light/firm', '0.75/1.5', '0.65/1.7', '0.85/1.3', 'force'),
    ('LAMBDA_T', 'Utility weight of time (1/s)', 0.10, 0.05, 0.20, 'post'),
    ('HARM_SCALE', 'Harm scale', 1.0, 0.5, 2.0, 'post'),
]
KW_LOGIT = {0.70: 0.85, 0.82: 1.52, 0.76: 1.2}          # logit offsets giving these mean confidences when wrong
FG = {'0.65/1.7': (0.65, 1.7, 0.55), '0.85/1.3': (0.85, 1.3, 0.55), '0.75/1.5': (0.75, 1.5, 0.55)}


def run_all(trials, **kw):
    out = {}
    for L in LV:
        out[L] = [run_trial(L, tr, RHO, **kw) for tr in trials]
    return out


def util(o, lam=0.10, hs=1.0):
    return o['success'] - lam * o['time'] - hs * o['harm']


rows, mism = [], 0
for db, path in SUBJ:
    sid = int(re.search(r'/S(\d+)_', path).group(1)); seed = (2 if db == 'DB2' else 3) * 1000 + sid
    S = build(db, path, N_TRIALS, seed, shift=0.0)
    base = run_all(S['trials'])
    for L in LV:
        for k, o in enumerate(base[L]):
            if abs(util(o) - log.loc[(db, sid, L, k)]) > 1e-9: mism += 1
    def rec(name, val, res, lam=0.10, hs=1.0):
        for L in LV:
            rows.append(dict(db=db, subject=sid, param=name, value=str(val), level=L, U=float(np.mean([util(o, lam, hs) for o in res[L]]))))
    rec('frozen', 'frozen', base)
    for name, lab, v0, lo, hi, kind in PARAMS:
        for val in (lo, hi):
            if kind == 'post':
                rec(name, val, base, lam=val if name == 'LAMBDA_T' else 0.10, hs=val if name == 'HARM_SCALE' else 1.0)
            elif kind == 'run':
                rec(name, val, run_all(S['trials'], **{name: val}))
            elif kind == 'mod':
                old = getattr(harness, name)
                setattr(harness, name, KW_LOGIT[val] if name == 'KAPPA_WRONG' else val)
                try: rec(name, val, run_all(S['trials']))
                finally: setattr(harness, name, old)
            elif kind == 'force':
                realdata.FORCE_GAIN = FG[val]
                try: rec(name, val, run_all(build(db, path, N_TRIALS, seed, shift=0.0)['trials']))
                finally: realdata.FORCE_GAIN = FG['0.75/1.5']
    print(db, sid, len(rows), flush=True)

df = pd.DataFrame(rows); df.to_csv(f'{RUN}/sensitivity_participant.csv', index=False)
res = {'baseline_mismatches': mism, 'params': [], 'n_participants': {db: int(df[df.db == db].subject.nunique()) for db in ['DB2', 'DB3']}}
for name, lab, v0, lo, hi, kind in [('frozen', 'Frozen values', '', 'frozen', None, '')] + PARAMS:
    for val in ([lo] if name == 'frozen' else [lo, hi]):
        e = {'param': name, 'label': lab, 'frozen': str(v0), 'value': str(val)}
        for db in ['DB2', 'DB3']:
            P = df[(df.db == db) & (df.param == name) & (df.value == str(val))].pivot(index='subject', columns='level', values='U')
            d3 = P.PAL3 - P.PAL0; ctp = P.PAL3 - np.maximum(P.PAL0, P.PAL5); bl = P.BLEND - P.PAL0
            e[db] = dict(d3=float(d3.mean()), d3_pos=int((d3 > 0).sum()), ctp=float(ctp.mean()), ctp_pos=int((ctp > 0).sum()),
                         blend=float(bl.mean()), blend_pos=int((bl > 0).sum()), best=str(P[[c for c in LV if c != 'PAL5']].mean().idxmax()))
        res['params'].append(e)
json.dump(res, open(f'{RUN}/sensitivity.json', 'w'), indent=1)
print('baseline mismatches', mism)
for e in res['params']:
    print(f"{e['label'][:32]:32s} {e['value']:>9s}  DB2 d3 {e['DB2']['d3']:+.2f} ({e['DB2']['d3_pos']}) ctp {e['DB2']['ctp']:+.2f} ({e['DB2']['ctp_pos']}) bl {e['DB2']['blend']:+.2f}"
          f" | DB3 d3 {e['DB3']['d3']:+.2f} ({e['DB3']['d3_pos']}) ctp {e['DB3']['ctp']:+.2f} ({e['DB3']['ctp_pos']}) bl {e['DB3']['blend']:+.2f}")
