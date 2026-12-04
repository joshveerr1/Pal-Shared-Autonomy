"""Frozen versus corrected policies (declared deviation after the rule audit).
Reads both trial logs, builds participant-level means, and writes out/corrected.json with, per group at rho = 0.8 and no shift:
utility advantage over user-only (mean, bootstrap 95% CI, participants positive, Wilcoxon p), complementarity (CTP),
change from frozen (corrected minus frozen), misfire, harm, completion time; plus the crossover of PAL-3 over the rho sweep,
the electrode-shift loss, and the DB6 cross-day loss for the corrected policies."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RNG = np.random.default_rng(20261120)
LV = ['PAL0', 'BLEND', 'PAL1', 'PAL2', 'PAL3', 'PAL4', 'PAL5']


def part(path):
    df = pd.read_csv(path, dtype={'shift': str})
    s = df.groupby(['db', 'subject', 'shift', 'rho', 'level']).agg(U=('U', 'mean'), success=('success', 'mean'), harm=('harm', 'mean'),
                                                                   misfire=('misfire', lambda x: (x > 0).mean()), time=('time', 'mean')).reset_index()
    ts = df[df.success == 1].groupby(['db', 'subject', 'shift', 'rho', 'level']).time.mean().rename('time_succ').reset_index()
    s = s.merge(ts, how='left')
    return s


def boot(x, B=10000):
    x = np.asarray(x); b = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def wp(d):
    d = np.asarray(d)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


import argparse
ap = argparse.ArgumentParser(); ap.add_argument('--analysis', choices=['revised', 'archived'], default='revised'); A = ap.parse_args()
FR, CO = ('out_rev', 'out_rev_corrected') if A.analysis == 'revised' else ('out', 'out_corrected')
LOGS = {'out_rev': 'logs/revised', 'out_rev_corrected': 'logs/revised_corrected', 'out': 'logs/archived', 'out_corrected': 'logs/archived_corrected'}
def _p(d): return f'{d}/trial_log_real.csv.gz' if os.path.exists(f'{d}/trial_log_real.csv.gz') else f'{LOGS[d]}/trial_log_real.csv.gz'
os.makedirs(FR, exist_ok=True)
F = part(_p(FR))
C = part(_p(CO))
R = {}
for db in ['DB2', 'DB3']:
    def piv(S, rho=0.8, sh='0.0', v='U'):
        return S[(S.db == db) & (S['shift'] == sh) & (S.rho == rho)].pivot(index='subject', columns='level', values=v)
    pf, pc = piv(F), piv(C)
    out = {'n': int(len(pc))}
    for L in ['PAL1', 'PAL2', 'PAL3', 'PAL4']:
        d = pc[L] - pc.PAL0; ctp = pc[L] - np.maximum(pc.PAL0, pc.PAL5); ch = pc[L] - pf[L]
        out[L] = dict(vs_user=float(d.mean()), vs_user_ci=boot(d), vs_user_pos=int((d > 0).sum()), vs_user_p=wp(d),
                      ctp=float(ctp.mean()), ctp_ci=boot(ctp), ctp_pos=int((ctp > 0).sum()),
                      change=float(ch.mean()), change_ci=boot(ch), change_pos=int((ch > 0).sum()), change_p=wp(ch),
                      frozen_vs_user=float((pf[L] - pf.PAL0).mean()),
                      misfire_c=float(piv(C, v='misfire')[L].mean()), misfire_f=float(piv(F, v='misfire')[L].mean()),
                      harm_c=float(piv(C, v='harm')[L].mean()), harm_f=float(piv(F, v='harm')[L].mean()),
                      time_c=float(piv(C, v='time_succ')[L].mean()), time_f=float(piv(F, v='time_succ')[L].mean()),
                      success_c=float(piv(C, v='success')[L].mean()), success_f=float(piv(F, v='success')[L].mean()))
    # baselines unchanged by construction: check
    out['baselines_identical'] = bool(np.allclose(pc[['PAL0', 'BLEND', 'PAL5']].values, pf[['PAL0', 'BLEND', 'PAL5']].values))
    # rho sweep: PAL-3 minus user-only for corrected policies
    sw = {}
    for rho in sorted(C.rho.unique()):
        q = piv(C, rho=rho); sw[str(rho)] = dict(PAL3=float((q.PAL3 - q.PAL0).mean()), PAL3_pos=int(((q.PAL3 - q.PAL0) > 0).sum()),
                                                 PAL2=float((q.PAL2 - q.PAL0).mean()))
    out['rho_sweep'] = sw
    # electrode shift: loss from 0 to 0.6
    loss = {L: float((piv(C, sh='0.0')[L] - piv(C, sh='0.6')[L]).mean()) for L in LV}
    out['shift_loss_06'] = loss
    ul = (piv(C, sh='0.0')[['PAL0', 'PAL1', 'PAL2']] - piv(C, sh='0.6')[['PAL0', 'PAL1', 'PAL2']]).mean(axis=1)
    al = (piv(C, sh='0.0')[['PAL3', 'PAL4']] - piv(C, sh='0.6')[['PAL3', 'PAL4']]).mean(axis=1)
    out['H5'] = dict(diff=float((ul - al).mean()), ci=boot(ul - al), p=wp(ul - al), pos=int(((ul - al) > 0).sum()))
    R[db] = out
# DB6 cross-day loss (within minus cross), corrected
d6 = C[(C.db == 'DB6') & (C.rho == 0.8)]
w = d6[d6['shift'] == 'within_day'].pivot(index='subject', columns='level', values='U')
c = d6[d6['shift'] == 'cross_day'].pivot(index='subject', columns='level', values='U')
L6 = w - c
R['DB6'] = dict(loss={L: float(L6[L].mean()) for L in LV}, n=int(len(L6)),
                PAL3_cross_pos=int((c.PAL3 > 0).sum()))
json.dump(R, open(f'{FR}/corrected.json', 'w'), indent=1)
for db in ['DB2', 'DB3']:
    print(db, 'baselines identical:', R[db]['baselines_identical'])
    for L in ['PAL1', 'PAL2', 'PAL3', 'PAL4']:
        e = R[db][L]
        print(f"  {L}: vs user {e['vs_user']:+.2f} {np.round(e['vs_user_ci'],2)} ({e['vs_user_pos']}/10) [frozen {e['frozen_vs_user']:+.2f}] "
              f"change {e['change']:+.2f} {np.round(e['change_ci'],2)} p={e['change_p']:.3f}; CTP {e['ctp']:+.2f} ({e['ctp_pos']}); "
              f"misfire {e['misfire_f']:.2f}->{e['misfire_c']:.2f} harm {e['harm_f']:.2f}->{e['harm_c']:.2f} time {e['time_f']:.2f}->{e['time_c']:.2f}")
    print('  rho sweep PAL3', {k: round(v['PAL3'], 2) for k, v in R[db]['rho_sweep'].items()}, 'H5', round(R[db]['H5']['diff'], 2))
print('DB6 loss', {k: round(v, 2) for k, v in R['DB6']['loss'].items()})
