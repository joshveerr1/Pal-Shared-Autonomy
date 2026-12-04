"""Summaries for Section V-B: which correction changed the headline comparison, and what the arrival gate does.
Reads out/ (archived), out_rev/ (revised), out_rev/ablation_trials.csv.gz; writes out_rev/ablation_summary.json."""
import json, os
import numpy as np, pandas as pd

RNG = np.random.default_rng(20261120)
LOGS = {'out': 'logs/archived', 'out_rev': 'logs/revised'}


def lp(d):
    return f'{d}/trial_log_real.csv.gz' if os.path.exists(f'{d}/trial_log_real.csv.gz') else f'{LOGS[d]}/trial_log_real.csv.gz'


def boot(x, B=10000):
    x = np.asarray(x, float); b = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def head(trials):
    p = trials.groupby(['db', 'subject', 'level']).U.mean().unstack()
    out = {}
    for db in ['DB2', 'DB3']:
        q = p.loc[db]; d = q.PAL3 - q.PAL0; c = q.PAL3 - np.maximum(q.PAL0, q.PAL5)
        out[db] = dict(pal3_vs_user=float(d.mean()), pal3_vs_user_ci=boot(d), pal3_vs_user_pos=int((d > 0).sum()),
                       ctp=float(c.mean()), ctp_ci=boot(c), ctp_pos=int((c > 0).sum()),
                       pal5_vs_user=float((q.PAL5 - q.PAL0).mean()), user_only=float(q.PAL0.mean()), oracle=float(q.Oracle.mean()))
    return out


def sel(log):
    return log[(log['shift'].astype(str) == '0.0') & (log.rho == 0.8) & log.db.isin(['DB2', 'DB3'])]


arch = sel(pd.read_csv(lp('out'), dtype={'shift': str}))
rev = sel(pd.read_csv(lp('out_rev'), dtype={'shift': str}))
ab = pd.read_csv('out_rev/ablation_trials.csv.gz' if os.path.exists('out_rev/ablation_trials.csv.gz') else 'logs/revised/ablation_trials.csv.gz')
os.makedirs('out_rev', exist_ok=True)
R = {'archived': head(arch), 'scoring_only': head(ab[ab.config == 'scoring_only']),
     'prep_only': head(ab[ab.config == 'prep_only']), 'revised': head(rev)}
# wrong-force and missed-release successes in the archived log (rho .8, no shift): success with harm > 0 and no misfire
w = arch[(arch.success == 1) & (arch.harm > 0) & (arch.misfire == 0)]
R['archived_force_successes'] = {'PAL5': {db: int(((w.level == 'PAL5') & (w.db == db)).sum()) for db in ['DB2', 'DB3']}}
R['reasons_revised'] = {db: {L: rev[(rev.db == db) & (rev.level == L)].reason.value_counts(normalize=True).round(4).to_dict()
                             for L in ['PAL0', 'PAL3', 'PAL5']} for db in ['DB2', 'DB3']}
R['success_rates'] = {k: {db: {L: float(t[(t.db == db) & (t.level == L)].success.mean()) for L in ['PAL0', 'PAL3', 'PAL5', 'Oracle']}
                          for db in ['DB2', 'DB3']} for k, t in [('archived', arch), ('revised', rev)]}
R['oracle_time'] = {'archived': float(arch[arch.level == 'Oracle'].time.mean()), 'revised': float(rev[rev.level == 'Oracle'].time.mean())}
R['min_success_time_revised'] = float(rev[rev.success == 1].time.min())
# arrival gate
a = ab[ab.config == 'arrival']
arr = {}
for db in ['DB2', 'DB3']:
    arr[db] = {}
    for L in ['PAL3', 'PAL2G']:
        arr[db][L] = {}
        for off in sorted(a.offset.unique()):
            x = a[(a.db == db) & (a.level == L) & (a.offset == off)]
            ps = x.groupby('subject').agg(U=('U', 'mean'), misfire=('misfire', 'mean'))
            arr[db][L][str(off)] = dict(U=float(ps.U.mean()), misfire=float(ps.misfire.mean()), U_ci=boot(ps.U))
    # PAL-2 with and without the gate (offset 0): the gate alone
    g = a[(a.db == db) & (a.level == 'PAL2G') & (a.offset == 0)].groupby('subject').U.mean()
    u = rev[(rev.db == db) & (rev.level == 'PAL2')].groupby('subject').U.mean()
    m2 = rev[(rev.db == db) & (rev.level == 'PAL2')].groupby('subject').misfire.mean()
    d = (g - u)
    arr[db]['gate_effect_PAL2'] = dict(diff=float(d.mean()), ci=boot(d), n_pos=int((d > 0).sum()), misfire_ungated=float(m2.mean()))
R['arrival'] = arr
json.dump(R, open('out_rev/ablation_summary.json', 'w'), indent=1)
print(json.dumps({k: R[k] for k in ['archived', 'scoring_only', 'prep_only', 'revised']}, indent=0)[:3000])
print(json.dumps(R['arrival'], indent=0)[:2500])
