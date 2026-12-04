"""File-level provenance and quality checks for every Ninapro file used: SHA-256, size, channels, duration,
saturation (clipping), power-line interference, and label completeness (repetitions per task grasp, relabelling)."""
import sys, os, glob, re, hashlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.signal import welch
from realdata import GRASP_IDS

ROOT = 'ninapro'
FS = 2000
files = [('DB2', p) for p in sorted(glob.glob(f'{ROOT}/db2/S*_E2_A1.mat'))] + \
        [('DB3', p) for p in sorted(glob.glob(f'{ROOT}/db3/*/S*_E2_A1.mat'))] + \
        [('DB6', p) for p in sorted(glob.glob(f'{ROOT}/db6/S[1-5]_D[45]_T1.mat'))]
rows = []
for db, p in files:
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    d = loadmat(p, variable_names=['emg', 'stimulus', 'restimulus', 'rerepetition'])
    e = d['emg'].astype(np.float64); rs = d['restimulus'].ravel().astype(int); rr = d['rerepetition'].ravel().astype(int)
    st = d['stimulus'].ravel().astype(int) if 'stimulus' in d else None
    sd = e.std(0); live = sd > 0.05 * np.median(sd)
    # saturation: share of samples within 0.5 % of the channel's largest absolute value (plateaus at the rail)
    mx = np.abs(e).max(0) + 1e-12
    clip = (np.abs(e) >= 0.995 * mx).mean(0)[live].max() * 100
    # power line: 50 Hz band power against neighbouring bands, per live channel (dB)
    seg = e[: min(len(e), FS * 120)][:, live]
    f, P = welch(seg, fs=FS, nperseg=FS, axis=0)
    band = lambda lo, hi: P[(f >= lo) & (f <= hi)].mean(0)
    pl = 10 * np.log10(band(49, 51) / (0.5 * (band(44, 48) + band(52, 56))))
    # motion artifact: raw power below 20 Hz relative to the 20-450 Hz EMG band (dB), and transient bursts:
    # share of 200 ms windows whose RMS exceeds 5x the channel's 95th-percentile window RMS
    lf = 10 * np.log10(P[(f >= 1) & (f < 20)].sum(0) / P[(f >= 20) & (f <= 450)].sum(0))
    from scipy.signal import butter, sosfiltfilt
    bp = sosfiltfilt(butter(4, [20, 450], btype='band', fs=FS, output='sos'), e[:, live], axis=0)
    nw = len(bp) // 400
    rms = np.sqrt((bp[: nw * 400].reshape(nw, 400, -1) ** 2).mean(1))
    burst = float(((rms > 5 * np.percentile(rms, 95, axis=0)).mean(0)).max() * 100)
    reps_needed = 12 if db == 'DB6' else 6
    reps = [len(set(rr[(rs == g) & (rr > 0)])) for g in GRASP_IDS[db]]
    rows.append(dict(db=db, file=os.path.relpath(p, ROOT), sha256=h, size_mb=round(os.path.getsize(p) / 2**20, 1), channels=e.shape[1],
                     live=int(live.sum()), minutes=round(len(e) / FS / 60, 1), nan=int(np.isnan(e).sum()), clip_pct_max=round(clip, 4),
                     powerline_db_max=round(float(pl.max()), 1), lowfreq_db_max=round(float(lf.max()), 1), burst_pct_max=round(burst, 3), task_grasps_complete=int(sum(r >= reps_needed for r in reps)),
                     reps_min=int(min(reps)), relabel_agree_pct=round(100 * float((st == rs).mean()), 1) if st is not None else None))
    print(rows[-1]['file'], rows[-1]['clip_pct_max'], rows[-1]['powerline_db_max'], reps, flush=True)
q = pd.DataFrame(rows)
q.to_csv('out/file_manifest_qc.csv', index=False)
used = q[~((q.db == 'DB3') & q.file.str.contains('DB3_s1/'))]
summ = dict(n_files=len(q), clip_max=float(used.clip_pct_max.max()), pl_max=float(used.powerline_db_max.max()),
            pl_over_6db=int((used.powerline_db_max > 6).sum()), pl_files_over_6db=used[used.powerline_db_max > 6].file.tolist(),
            grasps_incomplete=used[used.task_grasps_complete < 6].file.tolist(),
            lowfreq_max=float(used.lowfreq_db_max.max()), lowfreq_median=float(used.lowfreq_db_max.median()),
            burst_max=float(used.burst_pct_max.max()), burst_files_over_01=used[used.burst_pct_max > 0.1].file.tolist(),
            relabel_agree_min=float(used.relabel_agree_pct.min()), relabel_agree_mean=float(used.relabel_agree_pct.mean()),
            relabel_by_db={db: float(used[used.db == db].relabel_agree_pct.mean()) for db in ['DB2', 'DB3', 'DB6']})
json.dump(summ, open('out/file_qc_summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
