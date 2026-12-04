import sys
RUN = sys.argv[1] if len(sys.argv) > 1 else "out_rev"   # run directory (out = archived, out_rev = revised)
import json, numpy as np, pandas as pd
from scipy import stats
s = pd.read_csv(f'{RUN}/participant_level.csv', dtype={'shift': str}); s = s[s.db != 'DB6']; R = json.load(open(f'{RUN}/results_real.json'))
rng = np.random.default_rng(7)
def wil(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); ok=~(np.isnan(a)|np.isnan(b)); a,b=a[ok],b[ok]   # pairs with both values
    d=a-b; st=stats.wilcoxon(a,b); dd=d[d!=0]; rk=stats.rankdata(np.abs(dd)); r=(rk[dd>0].sum()-rk[dd<0].sum())/rk.sum()
    m=rng.choice(d,(10000,len(d))).mean(1)
    return dict(diff=float(d.mean()), ci=[float(np.percentile(m,2.5)), float(np.percentile(m,97.5))], W=float(st.statistic), p=float(st.pvalue), r=float(r), n=int(len(d)))
for db in ['DB2','DB3']:
    x = s[(s.db==db)&(s['shift']=='0.0')&(s.rho==0.8)]
    g = lambda L,k: x[x.level==L].sort_values('subject')[k].values
    R[db]['H4_harm'] = wil(g('PAL1','harm'), g('PAL0','harm'))
    R[db]['H4_time'] = wil(g('PAL1','time_succ'), g('PAL0','time_succ'))
    # H2: autonomy-led minus user-led per rho (participant-level max of means per group)
    sw = s[(s.db==db)&(s['shift']=='0.0')]
    out={}
    for rho in sorted(sw.rho.unique()):
        p = sw[sw.rho==rho].pivot(index='subject', columns='level', values='U')
        d = np.maximum(p.PAL3,p.PAL4) - np.maximum(p.PAL1,p.PAL2)
        out[str(rho)] = dict(mean=float(d.mean()), n_pos=int((d>0).sum()))
    R[db]['H2_auto_minus_userled'] = out
    # H5: utility loss from shift 0 -> 0.6 at rho .8
    sh = s[(s.db==db)&(s.rho==0.8)]
    loss={}
    for L in ['PAL0','BLEND','PAL1','PAL2','PAL3','PAL4','PAL5']:
        a = sh[(sh.level==L)&(sh['shift']=='0.0')].sort_values('subject').U.values
        b = sh[(sh.level==L)&(sh['shift']=='0.6')].sort_values('subject').U.values
        loss[L] = float((a-b).mean())
    R[db]['shift_loss_06'] = loss
    ul = np.array([ (sh[(sh.level==L)&(sh['shift']=='0.0')].sort_values('subject').U.values - sh[(sh.level==L)&(sh['shift']=='0.6')].sort_values('subject').U.values) for L in ['PAL0','PAL1','PAL2']]).mean(0)
    al = np.array([ (sh[(sh.level==L)&(sh['shift']=='0.0')].sort_values('subject').U.values - sh[(sh.level==L)&(sh['shift']=='0.6')].sort_values('subject').U.values) for L in ['PAL3','PAL4']]).mean(0)
    R[db]['H5'] = wil(ul, al)
    print(db, 'H4 harm', R[db]['H4_harm'], '\n   H4 time', R[db]['H4_time'], '\n   H2', out, '\n   shift loss', {k:round(v,3) for k,v in loss.items()}, '\n   H5', R[db]['H5'])
json.dump(R, open(f'{RUN}/results_real.json','w'), indent=1)
