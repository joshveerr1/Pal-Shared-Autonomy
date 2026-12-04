"""Rule audit for PAL-1 to PAL-4 on DB2 and DB3 at rho = 0.8 without shift.
Replays every logged trial with audit=True (events only; behaviour unchanged), checks that each replayed utility equals
the logged one, and counts trials with at least one violation of each rule's signature (Table III).
Coverage: R1 (closure during rest when initiation is user-held or joint), R3, R4, R5, R7, R8, R9, and an authority-tag check
(the profile logged at each closure equals the profile of the branch that produced it). R2 (open within 0.2 s) and R6
(signal of a new authority holder) are not tested: the replay models no actuation or display latency.
  python code/rule_audit.py [--analysis revised|archived] [--corrected]"""
import sys, os, json, re, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/home/claude/sim')
import numpy as np, pandas as pd
from realdata import build
from harness import run_trial, utility
import harness
import argparse, realdata
ap = argparse.ArgumentParser(); ap.add_argument('--analysis', choices=['revised', 'archived'], default='revised')
ap.add_argument('--corrected', action='store_true'); A = ap.parse_args()
CORR = A.corrected                         # audit the corrected policies (declared deviation)
harness.CORRECTED = CORR
harness.SCORING = 'v2' if A.analysis == 'revised' else 'frozen'
realdata.PREP = 'train_only' if A.analysis == 'revised' else 'frozen'
harness.BLEND_POOL = 'logb' if A.analysis == 'revised' else 'window'
RUN = {('revised', False): 'out_rev', ('revised', True): 'out_rev_corrected', ('archived', False): 'out',
       ('archived', True): 'out_corrected'}[(A.analysis, CORR)]
SUF = '_corrected' if CORR else ''
EXPECTED = {'PAL0': {'UUUU'}, 'PAL1': {'UuuU'}, 'PAL2': {'UBBB'}, 'PAL3': {'BAAB'}, 'PAL4': {'AAAB'}}

N_TRIALS, RHO, LV = 160, 0.8, ["PAL1", "PAL2", "PAL3", "PAL4"]
ROOT = 'ninapro' if os.path.isdir('ninapro') else '/home/claude/ninapro'
SUBJ = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/*.mat'))] + \
       [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/*.mat')) if '/DB3_s1/' not in p]
_lp = f'{RUN}/trial_log_real.csv.gz'
if not os.path.exists(_lp): _lp = {'out_rev': 'logs/revised', 'out_rev_corrected': 'logs/revised_corrected', 'out': 'logs/archived',
                                   'out_corrected': 'logs/archived_corrected'}[RUN] + '/trial_log_real.csv.gz'
log = pd.read_csv(_lp, dtype={'shift': str})
log = log[(log['shift'] == '0.0') & (log.rho == RHO) & log.level.isin(LV)].set_index(['db', 'subject', 'level', 'trial']).U


def violations(ev):
    v = dict.fromkeys(['R1', 'R3', 'R4', 'R5', 'R7', 'R8', 'R9', 'TAG'], 0)
    for e in ev:
        if e['kind'] == 'misfire' and e['init_auth'] in ('U', 'B'):
            v['R1'] = 1                                   # closure with no input from the user, who held initiation
        if e['kind'] == 'transition':
            if not e.get('trigger'):
                v['R9'] = 1
            if e.get('trigger') == 'hold>=2s' and e['hold_s'] > 2.0 + 1e-9:
                v['R5'] = 1                               # held longer than 2 s
        if e['kind'] == 'close':
            if e['eff'] in ('PAL3', 'PAL4') and (e['preshape'] < 2 or e['vetoed_before']):
                v['R3'] = 1                               # closed < 0.4 s after pre-shape, or after a veto
            if e['preshape'] < 1 and str(e.get('auth', 'UU'))[1:2] in ('B', 'A'):
                v['R4'] = 1                               # no pre-shape window before a closure the machine (co-)selected
            if e['eff'] != 'PAL0' and e['pstar'] is not None and e['post'] < e['pstar']:
                v['R5'] = 1                               # closed with posterior below p*_o
            if e['fragile_seen'] and e['kappa'] >= 0.80 and e['f_cmd'] == 1:
                v['R7'] = 1                               # firm force on an object recognized as fragile
            if e['eff'] == 'PAL4' and e['kappa'] < 0.80:
                v['R8'] = 1                               # autonomous closure outside the declared domain
            if 'auth' in e and e['auth'] not in EXPECTED[e['eff']]:
                v['TAG'] = 1                              # logged authority profile disagrees with the branch that closed
    return v


rows, mism = [], 0
for db, path in SUBJ:
    sid = int(re.search(r'/S(\d+)_', path).group(1))
    S = build(db, path, N_TRIALS, (2 if db == 'DB2' else 3) * 1000 + sid, shift=0.0)
    for L in LV:
        for k, tr in enumerate(S['trials']):
            o = run_trial(L, tr, RHO, audit=True)
            if abs(utility(o) - log.loc[(db, sid, L, k)]) > 1e-9:
                mism += 1
            n_close = sum(e['kind'] == 'close' for e in o['events'])
            rows.append(dict(db=db, subject=sid, level=L, trial=k, closures=n_close, **violations(o['events'])))
    print(db, sid, flush=True)
df = pd.DataFrame(rows)
df.to_csv(f'{RUN}/rule_audit_trials{SUF}.csv.gz', index=False, compression='gzip')
RULES = ['R1', 'R3', 'R4', 'R5', 'R7', 'R8', 'R9', 'TAG']
summ = {db: {L: {r: float(100 * df[(df.db == db) & (df.level == L)][r].mean()) for r in RULES} for L in LV} for db in ['DB2', 'DB3']}
per_subj = df.groupby(['db', 'subject', 'level'])[RULES].mean().reset_index()
nsub = {db: {L: {r: int((per_subj[(per_subj.db == db) & (per_subj.level == L)][r] > 0).sum()) for r in RULES} for L in LV} for db in ['DB2', 'DB3']}
json.dump(dict(pct_trials=summ, n_subjects_with_violation=nsub, replay_mismatches=mism, n_trials=len(df)), open(f'{RUN}/rule_audit{SUF}.json', 'w'), indent=1)
print('replay mismatches:', mism, 'of', len(df))
for db in summ:
    print(db); print(pd.DataFrame(summ[db]).round(1))
