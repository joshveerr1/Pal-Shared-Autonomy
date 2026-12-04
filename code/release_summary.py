"""PAL-3 complementarity with the release-window failure switched off (decomposition of the scoring correction)."""
import json, numpy as np, pandas as pd
import os
a = pd.read_csv('out_rev/ablation_release.csv.gz' if os.path.exists('out_rev/ablation_release.csv.gz') else 'logs/revised/ablation_release.csv.gz')
os.makedirs('out_rev', exist_ok=True)
p = a.groupby(['db', 'subject', 'level']).U.mean().unstack()
R = {}
for db in ['DB2', 'DB3']:
    q = p.loc[db]; c = q.PAL3 - np.maximum(q.PAL0, q.PAL5)
    R[db] = dict(ctp_no_release=float(c.mean()), ctp_no_release_pos=int((c > 0).sum()),
                 pal3_vs_user_no_release=float((q.PAL3 - q.PAL0).mean()), pal5_vs_user_no_release=float((q.PAL5 - q.PAL0).mean()))
json.dump(R, open('out_rev/release_summary.json', 'w'), indent=1); print(R)
