import sys
RUN = sys.argv[1] if len(sys.argv) > 1 else "out_rev"   # run directory (out = archived, out_rev = revised)
import json, numpy as np, pandas as pd
from scipy import stats
df = pd.read_csv(f'{RUN}/trial_log_real.csv.gz', dtype={'shift': str})
df['shift'] = df['shift'].replace({'0':'0.0'})
LV = ['PAL0','BLEND','PAL1','PAL2','PAL3','PAL4','PAL5','Oracle']
subj = df.groupby(['db','subject','shift','rho','level']).agg(U=('U','mean'), success=('success','mean'), harm=('harm','mean'),
        time=('time', lambda x: np.nan), overrides=('overrides','mean'), vetoes=('vetoes','mean'), misfire=('misfire','mean'),
        handover=('handover','mean')).reset_index()
ts = df[df.success==1].groupby(['db','subject','shift','rho','level']).time.mean().rename('time_succ')
subj = subj.drop(columns='time').merge(ts.reset_index(), how='left')
subj['interventions'] = subj.overrides + subj.vetoes
subj.to_csv(f'{RUN}/participant_level.csv', index=False)
subj = subj[subj.db != 'DB6']
rng = np.random.default_rng(20261120)
def boot_ci(x, B=10000):
    x = np.asarray(x); m = rng.choice(x, (B, len(x))).mean(1); return float(np.percentile(m,2.5)), float(np.percentile(m,97.5))
def tci(x):
    x=np.asarray(x); n=len(x); h=stats.t.ppf(0.975,n-1)*x.std(ddof=1)/np.sqrt(n); return float(x.mean()-h), float(x.mean()+h)
def wil(a,b):
    d=a-b; st=stats.wilcoxon(a,b); dd=d[d!=0]; rk=stats.rankdata(np.abs(dd)); rrb=(rk[dd>0].sum()-rk[dd<0].sum())/rk.sum()
    return dict(diff=float(d.mean()), ci=boot_ci(d), W=float(st.statistic), p=float(st.pvalue), r=float(rrb), n=int(len(d)), n_pos=int((d>0).sum()))
R = {}
for db in ['DB2','DB3']:
    x = subj[(subj.db==db)&(subj['shift']=='0.0')&(subj.rho==0.8)]
    piv = x.pivot(index='subject', columns='level', values='U')[LV]
    best_single = np.maximum(piv.PAL0, piv.PAL5)
    r = dict(n=len(piv), mean={L: float(piv[L].mean()) for L in LV}, ci={L: tci(piv[L]) for L in LV},
             participants={L: {int(k): float(v) for k,v in piv[L].items()} for L in LV},
             friedman=dict(zip(['chi2','p'], map(float, stats.friedmanchisquare(*[piv[L] for L in LV[:-1]])))))
    comps = {L: wil(piv[L].values, piv.PAL0.values) for L in ['BLEND','PAL1','PAL2','PAL3','PAL4','PAL5']}
    ps = sorted((v['p'],L) for L,v in comps.items()); m=len(ps); run=0
    for i,(p,L) in enumerate(ps): run=max(run,min(1,(m-i)*p)); comps[L]['p_holm']=run
    r['vs_user'] = comps
    r['ctp'] = {L: dict(mean=float((piv[L]-best_single).mean()), ci=boot_ci(piv[L]-best_single), n_pos=int(((piv[L]-best_single)>0).sum())) for L in ['BLEND','PAL1','PAL2','PAL3','PAL4']}
    r['cp'] = float((piv.Oracle-best_single).mean())
    r['metrics'] = {L: {k: float(x[x.level==L][k].mean()) for k in ['success','harm','time_succ','interventions','misfire','handover']} for L in LV}
    # rho sweep: point where each level falls below user-only (mean paired difference)
    sw = subj[(subj.db==db)&(subj['shift']=='0.0')]
    m = sw.pivot_table(index='rho', columns='level', values='U')
    cross = {}
    for L in ['BLEND','PAL1','PAL2','PAL3','PAL4','PAL5']:
        d = (m[L]-m.PAL0); rh=list(d.index); val=None
        if (d>0).all(): val='above user-only at all rho tested'
        elif (d<0).all(): val='below user-only at all rho tested'
        else:
            for a,b in zip(rh[:-1],rh[1:]):
                if (d[a]<0)!=(d[b]<0): val=float(a+(b-a)*(-d[a])/(d[b]-d[a]))
        cross[L]=dict(rho_cross=val, diff={str(k):float(v) for k,v in d.items()})
    r['rho_sweep'] = cross
    r['rho_curve'] = {L: {str(k): float(v) for k,v in m[L].items()} for L in LV}
    # shift sweep at rho .8
    sh = subj[(subj.db==db)&(subj.rho==0.8)&(subj['shift']!='within_day')&(subj['shift']!='cross_day')].pivot_table(index='shift', columns='level', values='U')
    r['shift_curve'] = {L: {str(k): float(v) for k,v in sh[L].items()} for L in LV}
    shc={}
    for L in ['PAL1','PAL2','PAL3','PAL4']:
        d=(sh[L]-sh.PAL0); shc[L]={str(k):float(v) for k,v in d.items()}
    r['shift_vs_user']=shc
    # reliance (PAL3) on disagreement trials
    t = df[(df.db==db)&(df['shift']=='0.0')&(df.rho==0.8)&(df.level=='PAL3')&(df.disagree==1)]
    r['DRG'] = dict(acc_right=float(t[t.auto_right==1].accepted.mean()), acc_wrong=float(t[t.auto_right==0].accepted.mean()))
    R[db]=r
json.dump(R, open(f'{RUN}/results_real.json','w'), indent=1)
for db in R:
    r=R[db]; print('\n==',db,'n',r['n'],'friedman',r['friedman'])
    for L in LV: print(f"  {L:6s} U {r['mean'][L]:.3f} CI [{r['ci'][L][0]:.3f},{r['ci'][L][1]:.3f}] succ {r['metrics'][L]['success']:.2f} harm {r['metrics'][L]['harm']:.2f} t {r['metrics'][L]['time_succ']:.2f} int {r['metrics'][L]['interventions']:.2f}")
    for L,v in r['vs_user'].items(): print(f"  vs user {L}: {v['diff']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] W={v['W']:.0f} p={v['p']:.4f} holm={v['p_holm']:.4f} r={v['r']:.2f} pos {v['n_pos']}/{v['n']}")
    for L,v in r['ctp'].items(): print(f"  CTP {L}: {v['mean']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] pos {v['n_pos']}  CP {r['cp']:.3f}")
    for L,v in r['rho_sweep'].items(): print('  rho', L, v['rho_cross'], {k:round(x,2) for k,x in v['diff'].items()})
    for L,v in r['shift_vs_user'].items(): print('  shift', L, {k:round(x,2) for k,x in v.items()})
    print('  DRG', r['DRG'])
