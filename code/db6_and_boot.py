import sys
RUN = sys.argv[1] if len(sys.argv) > 1 else "out_rev"   # run directory (out = archived, out_rev = revised)
import json, numpy as np, pandas as pd
s = pd.read_csv(f'{RUN}/participant_level.csv', dtype={'shift': str}); R = json.load(open(f'{RUN}/results_real.json'))
q = pd.read_csv(f'{RUN}/quality_checks.csv')
d6 = s[(s.db=='DB6')&(s.rho==0.8)]
tab = d6.pivot_table(index=['subject','shift'], columns='level', values='U')
print(tab.round(2))
R['DB6'] = {'utility': {f"S{k[0]}_{k[1]}": {L: float(v) for L,v in row.items()} for k,row in tab.iterrows()},
            'acc': {f"S{int(r.subject)}_{r.condition}": dict(all=float(r.acc_heldout), grasps=float(r.acc_heldout_grasps)) for _,r in q[q.db=='DB6'].iterrows()}}
loss = {L: float((tab.xs('within_day', level=1)[L] - tab.xs('cross_day', level=1)[L]).mean()) for L in tab.columns}
R['DB6']['loss'] = loss; print('loss', {k:round(v,2) for k,v in loss.items()}); print(R['DB6']['acc'])
from scipy.stats import wilcoxon
L6 = tab.xs('within_day', level=1) - tab.xs('cross_day', level=1)   # per-subject loss (positive = worse across days)
R['DB6']['n'] = int(len(L6))
R['DB6']['loss_sd'] = {L: float(L6[L].std(ddof=1)) for L in L6.columns}
R['DB6']['loss_by_subject'] = {f"S{i}": {L: float(L6.loc[i, L]) for L in L6.columns} for i in L6.index}
qa = q[q.db=='DB6']
R['DB6']['acc_mean'] = {c: dict(mean=float(qa[qa.condition==c].acc_heldout_grasps.mean()), sd=float(qa[qa.condition==c].acc_heldout_grasps.std(ddof=1)))
                        for c in ['within_day','cross_day']}
acc_w = qa[qa.condition=='within_day'].set_index('subject').acc_heldout_grasps; acc_c = qa[qa.condition=='cross_day'].set_index('subject').acc_heldout_grasps
R['DB6']['acc_drop_n'] = int(((acc_w - acc_c) > 0).sum())
ul = L6[['PAL0','PAL1','PAL2']].mean(axis=1); al = L6[['PAL3','PAL4']].mean(axis=1); dd = ul - al
rng6 = np.random.default_rng(20261120)
bs6 = [dd.iloc[rng6.integers(0, len(dd), len(dd))].mean() for _ in range(10000)]
w6 = wilcoxon(dd)
R['DB6']['H5'] = dict(diff=float(dd.mean()), ci=[float(np.percentile(bs6, 2.5)), float(np.percentile(bs6, 97.5))], n_pos=int((dd > 0).sum()),
                      p=float(w6.pvalue))
d03 = L6['PAL0'] - L6['PAL3']; w03 = wilcoxon(d03)
R['DB6']['PAL0_vs_PAL3_loss'] = dict(diff=float(d03.mean()), n_pos=int((d03 > 0).sum()), p=float(w03.pvalue))
# utility relative to user-only within each DB6 condition
for c in ['within_day','cross_day']:
    T = tab.xs(c, level=1)
    R['DB6'][f'vs_user_{c}'] = {L: dict(diff=float((T[L]-T.PAL0).mean()), n_pos=int(((T[L]-T.PAL0) > 0).sum())) for L in T.columns}
print('DB6 H5', R['DB6']['H5'], R['DB6']['PAL0_vs_PAL3_loss'], R['DB6']['acc_mean'])
# bootstrap crossover for DB2 (autonomy-led minus user-led)
rng = np.random.default_rng(20261120)
for db in ['DB2','DB3']:
    sw = s[(s.db==db)&(s['shift']=='0.0')]
    per = {rho: sw[sw.rho==rho].pivot(index='subject', columns='level', values='U') for rho in sorted(sw.rho.unique())}
    D = pd.DataFrame({rho: np.maximum(p.PAL3,p.PAL4)-np.maximum(p.PAL1,p.PAL2) for rho,p in per.items()})
    def cross(m):
        """First rho at which autonomy-led overtakes user-led (linear interpolation); NaN if no sign change is observed in
        rho = 0.5-1.0 (revision: the archived code returned the boundary 0.5, which reads as an estimate)."""
        r=list(m.index)
        if m.iloc[0]>=0: return np.nan                          # autonomy-led already ahead at the lowest rho tested
        for a,b in zip(r[:-1],r[1:]):
            if m[a]<0<=m[b]: return a+(b-a)*(-m[a])/(m[b]-m[a])
        return np.nan                                           # user-led ahead throughout
    Dm = D.mean(); est = cross(Dm); bs=np.array([cross(D.iloc[rng.integers(0,len(D),len(D))].mean()) for _ in range(5000)])
    obs = ~np.isnan(bs)
    status = 'observed' if not np.isnan(est) else ('unobserved: autonomy-led ahead at every rho tested' if Dm.iloc[0] >= 0
                                                    else 'unobserved: user-led ahead at every rho tested')
    R[db]['rho_c'] = dict(est=None if np.isnan(est) else float(est), status=status, boot_frac_observed=float(obs.mean()),
                          lo=float(np.percentile(bs[obs],2.5)) if obs.sum() > 100 else None,
                          hi=float(np.percentile(bs[obs],97.5)) if obs.sum() > 100 else None,
                          auto_minus_userled={str(k): float(v) for k, v in Dm.items()})
    print(db, R[db]['rho_c'])
json.dump(R, open(f'{RUN}/results_real.json','w'), indent=1)
