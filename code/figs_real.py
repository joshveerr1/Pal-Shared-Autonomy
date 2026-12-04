"""Figures 1-3 from participant-level data.

  python code/figs_real.py                       # newest run: out_rev/ if it exists, else logs/revised/
  python code/figs_real.py --data DIR --out DIR  # any run directory that holds participant_level.csv

Writes figA_participants.png (Fig. 1), figB_rho_sweep.png (Fig. 2), figC_shift.png (Fig. 3) and fig_data.json (every plotted
mean and interval, so captions can be checked against the run that produced the figure)."""
import os, json, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--data'); ap.add_argument('--out')
A = ap.parse_args()
DATA = A.data or next(d for d in ['out_rev', 'logs/revised', 'out', 'logs'] if os.path.exists(f'{d}/participant_level.csv'))
OUT = A.out or (DATA if os.access(DATA, os.W_OK) and not DATA.startswith('logs') else 'out_figs')
os.makedirs(OUT, exist_ok=True)
s = pd.read_csv(f'{DATA}/participant_level.csv', dtype={'shift': str}); s = s[s.db != 'DB6']
print('figures from', DATA, '->', OUT)
LV = ['PAL0', 'BLEND', 'PAL1', 'PAL2', 'PAL3', 'PAL4', 'PAL5']
COL = {'PAL0': "#2a78d6", 'BLEND': "#52514e", 'PAL1': "#eb6834", 'PAL2': "#1baf7a", 'PAL3': "#eda100", 'PAL4': "#e87ba4",
       'PAL5': "#008300", 'Oracle': "#1f1e1d"}
MK = {'PAL0': 'o', 'BLEND': 'P', 'PAL1': 's', 'PAL2': '^', 'PAL3': 'D', 'PAL4': 'v', 'PAL5': 'X', 'Oracle': '*'}
NM = {'PAL0': 'PAL-0 (user)', 'BLEND': 'Simple blend', 'PAL1': 'PAL-1', 'PAL2': 'PAL-2', 'PAL3': 'PAL-3', 'PAL4': 'PAL-4',
      'PAL5': 'PAL-5 (auto)', 'Oracle': 'Oracle'}
SH = {'PAL0': 'U', 'BLEND': 'Bl', 'PAL1': '1', 'PAL2': '2', 'PAL3': '3', 'PAL4': '4', 'PAL5': 'A', 'Oracle': 'O'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'axes.edgecolor': '#52514e',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e'})
TT = {'DB2': 'Intact (DB2, n = 10)', 'DB3': 'Transradial (DB3, n = 10)'}
FD = {'source': DATA}


def tci(x):
    x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return float(x.mean()), float(h)


# Fig 1: participant level at rho = .8, every policy and the oracle
LVO = LV + ['Oracle']
fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.95), sharey=True)
for ax, db in zip(axs, ['DB2', 'DB3']):
    x = s[(s.db == db) & (s['shift'] == '0.0') & (s.rho == 0.8)]
    piv = x.pivot(index='subject', columns='level', values='U')
    for i in range(len(piv)):
        ax.plot(range(len(LV)), piv.iloc[i][LV].values, color='#c9c8c3', lw=0.5, zorder=1)
    FD[f'fig1_{db}'] = {}
    for j, L in enumerate(LVO):
        m, h = tci(piv[L]); FD[f'fig1_{db}'][L] = [m, h]
        ax.scatter(np.full(len(piv), j), piv[L], s=6, color=COL[L], alpha=0.55, zorder=2, lw=0)
        ax.errorbar(j + 0.22, m, yerr=h, fmt=MK[L], color=COL[L], ms=4, lw=1.1, capsize=1.5, zorder=3)
    ax.axhline(0, color='#d0cfca', lw=0.5)
    ax.set_xticks(range(len(LVO))); ax.set_xticklabels([SH[L] for L in LVO]); ax.set_title(TT[db], fontsize=8)
    ax.grid(axis='y', color='#e6e5e0', lw=0.4); ax.set_xlabel('Policy')
axs[0].set_ylabel('Team utility per object')
fig.tight_layout(w_pad=0.4); fig.savefig(f'{OUT}/figA_participants.png', dpi=300); plt.close(fig)

# Fig 2: rho sweep, difference from user-only (oracle minus user-only on the same axis)
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True)
for ax, db in zip(axs, ['DB2', 'DB3']):
    x = s[(s.db == db) & (s['shift'] == '0.0')]
    rr = sorted(x.rho.unique()); FD[f'fig2_{db}'] = {}
    for L in LV[1:] + ['Oracle']:
        ms, hs = [], []
        for rho in rr:
            p = x[x.rho == rho].pivot(index='subject', columns='level', values='U'); m, h = tci(p[L] - p.PAL0); ms.append(m); hs.append(h)
        ms, hs = np.array(ms), np.array(hs); FD[f'fig2_{db}'][L] = {str(r): [float(a), float(b)] for r, a, b in zip(rr, ms, hs)}
        ls = '--' if L == 'BLEND' else (':' if L == 'Oracle' else '-')
        ax.plot(rr, ms, color=COL[L], marker=MK[L], ms=2.8, lw=1.1, ls=ls, label=NM[L] if L != 'Oracle' else 'Oracle − user')
        ax.fill_between(rr, ms - hs, ms + hs, color=COL[L], alpha=0.12, lw=0)
    ax.axhline(0, color='#2a78d6', lw=0.9, label='PAL-0 (user), zero')
    ax.set_title(TT[db], fontsize=8); ax.set_xlabel('Context reliability ρ'); ax.grid(axis='y', color='#e6e5e0', lw=0.4)
axs[0].set_ylabel('Utility minus user-only')
h, l = axs[0].get_legend_handles_labels(); h, l = h[-1:] + h[:-1], l[-1:] + l[:-1]
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=6.3, handlelength=1.6, columnspacing=0.7, handletextpad=0.4)
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.4); fig.savefig(f'{OUT}/figB_rho_sweep.png', dpi=300); plt.close(fig)

# Fig 3: shift sweep, absolute utility (oracle included)
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True)
for ax, db in zip(axs, ['DB2', 'DB3']):
    x = s[(s.db == db) & (s.rho == 0.8) & ~s['shift'].isin(['within_day', 'cross_day'])]
    shs = sorted(x['shift'].unique(), key=float); sh = [float(v) for v in shs]; FD[f'fig3_{db}'] = {}
    for L in LV + ['Oracle']:
        ms, hs = [], []
        for d in shs:
            m, h = tci(x[(x['shift'] == d) & (x.level == L)].U); ms.append(m); hs.append(h)
        ms, hs = np.array(ms), np.array(hs); FD[f'fig3_{db}'][L] = {d: [float(a), float(b)] for d, a, b in zip(shs, ms, hs)}
        ls = '--' if L == 'BLEND' else (':' if L == 'Oracle' else '-')
        ax.plot(sh, ms, color=COL[L], marker=MK[L], ms=2.8, lw=1.1, ls=ls, label=NM[L])
        ax.fill_between(sh, ms - hs, ms + hs, color=COL[L], alpha=0.10, lw=0)
    ax.set_title(TT[db], fontsize=8); ax.set_xlabel('Electrode shift δ'); ax.grid(axis='y', color='#e6e5e0', lw=0.4); ax.set_xticks(sh)
axs[0].set_ylabel('Team utility per object')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=6.3, handlelength=1.6, columnspacing=0.7, handletextpad=0.4)
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.4); fig.savefig(f'{OUT}/figC_shift.png', dpi=300); plt.close(fig)
json.dump(FD, open(f'{OUT}/fig_data.json', 'w'), indent=1)
print('ok')
