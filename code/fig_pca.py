import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = 'ninapro'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'out_rev'; os.makedirs(OUT, exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from realdata import load_subject, GRASP_IDS, fit_prep, SPLIT   # revised: mask and scale from training repetitions
from sklearn.decomposition import PCA
COL = ["#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300"]
NAMES = ['Large diam.','Power sphere','Fixed hook','Tripod','Prism. pinch','Lateral']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6})
fig, axs = plt.subplots(1,3, figsize=(3.45,1.75))
panels = [('DB2',f'{ROOT}/db2/S1_E2_A1.mat','(a) DB2 S1'),('DB3',f'{ROOT}/db3/DB3_s2/S2_E2_A1.mat','(b) DB3 s2')]
for ax,(db,p,t) in zip(axs[:2], panels):
    segs,_ = load_subject(db,p,prep=fit_prep(db,p,SPLIT[db][0])); g = GRASP_IDS[db]
    X = np.vstack([s['X'] for s in segs if s['lab'] in g]); y = np.concatenate([[g.index(s['lab'])]*len(s['X']) for s in segs if s['lab'] in g])
    Z = PCA(2).fit_transform((X-X.mean(0))/X.std(0))
    for k in range(6): ax.scatter(Z[y==k,0], Z[y==k,1], s=1.5, color=COL[k], alpha=0.6, lw=0, label=NAMES[k])
    ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('PC1'); 
axs[0].set_ylabel('PC2')
# DB6 drift: same grasps, day 4 vs day 5, projected on day-4 PCA
g = GRASP_IDS['DB6']; ax = axs[2]
from realdata import live_channels
f4,f5=f'{ROOT}/db6/S1_D4_T1.mat',f'{ROOT}/db6/S1_D5_T1.mat'; pr=fit_prep('DB6',f4,SPLIT['DB6'][0])
s4,_ = load_subject('DB6',f4,prep=pr); s5,_ = load_subject('DB6',f5,prep=pr)
def XY(segs): 
    X=np.vstack([s['X'] for s in segs if s['lab'] in g]); y=np.concatenate([[g.index(s['lab'])]*len(s['X']) for s in segs if s['lab'] in g]); return X,y
X4,y4 = XY(s4); X5,y5 = XY(s5); mu,sd = X4.mean(0),X4.std(0); P = PCA(2).fit((X4-mu)/sd)
Z4 = P.transform((X4-mu)/sd); Z5 = P.transform((X5-mu)/sd)
for k in [0,3]:
    ax.scatter(Z4[y4==k,0],Z4[y4==k,1], s=1.5, color=COL[k], alpha=0.6, lw=0)
    ax.scatter(Z5[y5==k,0],Z5[y5==k,1], s=3, facecolor='none', edgecolor=COL[k], lw=0.3, alpha=0.6)
ax.set_title('(c) DB6 S1', fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('PC1')
h,l = axs[0].get_legend_handles_labels()
fig.legend([plt.Line2D([],[],marker='o',ls='',color=c,ms=4) for c in COL], NAMES, loc='lower center', ncol=3, frameon=False, fontsize=8, handletextpad=0.1, columnspacing=0.6)
fig.tight_layout(rect=(0,0.17,1,1), w_pad=0.3); fig.savefig(f'{OUT}/figD_pca.png', dpi=300); print('ok')
