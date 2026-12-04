"""
EMG layer of the shared-autonomy harness.

Two sources feed the same decoder:
  1. load_ninapro(...)  -- real Ninapro DB2/DB3/DB6 .mat files (emg, restimulus, rerepetition),
                           windowed at 200 ms, Hudgins time-domain (TD) features.
  2. SurrogateSubject   -- a synergy-based generator of raw 12-channel sEMG (2 kHz) whose
                           repetition-level variability is calibrated so that the same TD-LDA
                           decoder reproduces the published 50-movement accuracies of
                           Ninapro DB2 (75.3 %, intact) and DB3 (46.3 %, transradial), and whose
                           electrode-shift parameter reproduces the ~27-point cross-session
                           drop reported for DB6.

Everything downstream (decoder, posteriors, policies, metrics) is identical for both sources.
"""
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

FS = 2000          # Hz, Delsys Trigno in DB2/DB3/DB6
WIN = 400          # 200 ms window
N_CH = 12
SOS = butter(4, [20, 450], btype="bandpass", fs=FS, output="sos")

# ----------------------------------------------------------------------------- features
def td_features(x, thr=0.01):
    """Hudgins TD features per channel. x: (n_win, n_ch, WIN) -> (n_win, 4*n_ch)."""
    mav = np.mean(np.abs(x), axis=2)
    wl = np.sum(np.abs(np.diff(x, axis=2)), axis=2)
    a, b = x[:, :, :-1], x[:, :, 1:]
    zc = np.sum((a * b < 0) & (np.abs(a - b) >= thr), axis=2) / WIN
    d1 = x[:, :, 1:-1] - x[:, :, :-2]
    d2 = x[:, :, 1:-1] - x[:, :, 2:]
    ssc = np.sum((d1 * d2 > 0) & ((np.abs(d1) >= thr) | (np.abs(d2) >= thr)), axis=2) / WIN
    return np.concatenate([np.log(mav + 1e-6), np.log(wl + 1e-6), zc, ssc], axis=1), mav


# ----------------------------------------------------------------------------- Ninapro loader
def load_ninapro(mat_path, movements=None, win=WIN, step=WIN):
    """Window a Ninapro .mat file. Returns X (features), y (movement label), rep, mav.
    Requires scipy.io.loadmat; keys follow the Ninapro convention."""
    from scipy.io import loadmat
    d = loadmat(mat_path)
    emg = d["emg"].astype(np.float32)               # (T, 12)
    lab = d["restimulus"].ravel().astype(int)
    rep = d["rerepetition"].ravel().astype(int)
    emg = sosfilt(SOS, emg, axis=0)
    starts = np.arange(0, len(lab) - win, step)
    keep = [s for s in starts if np.all(lab[s:s + win] == lab[s])]
    if movements is not None:
        keep = [s for s in keep if lab[s] in movements or lab[s] == 0]
    xw = np.stack([emg[s:s + win].T for s in keep])
    X, mav = td_features(xw)
    return X, lab[keep], rep[keep], mav


# ----------------------------------------------------------------------------- surrogate
# Task grasps (Ninapro exercise C names) and their synergy coordinates.
GRASPS = ["large diameter", "power sphere", "fixed hook", "tripod", "prismatic pinch", "lateral"]
S_GRASP = np.array([
    [1.00, 0.20, 0.60, 0.10, 0.30, 0.20],   # large diameter (power)
    [0.85, 0.35, 0.70, 0.20, 0.40, 0.25],   # power sphere  (close to power)
    [0.55, 0.10, 1.00, 0.05, 0.10, 0.60],   # fixed hook
    [0.20, 1.00, 0.30, 0.45, 0.70, 0.10],   # tripod
    [0.15, 0.90, 0.20, 0.70, 0.60, 0.15],   # prismatic pinch (close to tripod)
    [0.40, 0.45, 0.10, 1.00, 0.20, 0.50],   # lateral
])
N_SYN = 6


class SurrogateSubject:
    """One synthetic participant. sigma_r: repetition-level pattern variability (log units)."""

    def __init__(self, rng, sigma_r, sigma_e=0.25, n_extra=43, crosstalk=0.15):
        self.rng = rng
        self.sigma_r = sigma_r
        self.sigma_e = sigma_e
        # spatial synergy weights: smooth bumps around the forearm
        centres = rng.uniform(0, N_CH, N_SYN)
        width = rng.uniform(0.9, 1.6, N_SYN)
        c = np.arange(N_CH)[:, None]
        dist = np.minimum(np.abs(c - centres), N_CH - np.abs(c - centres))
        self.W = np.exp(-dist ** 2 / (2 * width ** 2)) * rng.uniform(0.7, 1.3, N_SYN)
        # task grasps (subject-specific jitter) + extra movements for 50-class calibration
        s_task = np.clip(S_GRASP + rng.normal(0, 0.05, S_GRASP.shape), 0, None)
        s_extra = rng.uniform(0, 1, (n_extra, N_SYN))
        self.S = np.vstack([s_task, s_extra])
        self.M = self.W @ self.S.T + 0.05           # (N_CH, n_classes) channel activation
        self.M = self.M / self.M.mean(axis=0, keepdims=True)
        mix = np.eye(N_CH) * (1 - 2 * crosstalk)
        for k in range(N_CH):
            mix[k, (k - 1) % N_CH] += crosstalk
            mix[k, (k + 1) % N_CH] += crosstalk
        self.mix = mix

    def pattern(self, cls, n):
        """n repetition-level patterns for class cls (rest = -1)."""
        if cls < 0:
            return np.full((n, N_CH), 0.04)
        base = self.M[:, cls]
        return base * np.exp(self.sigma_r * self.rng.normal(0, 1, (n, N_CH)))

    def raw(self, patterns, effort, shift=0.0):
        """patterns: (n_win, N_CH) activation; effort: (n_win,) amplitude. Returns (n_win, N_CH, WIN)."""
        n = len(patterns)
        noise = self.rng.normal(0, 1, (N_CH, n * WIN))
        noise = sosfilt(SOS, noise, axis=1).reshape(N_CH, n, WIN).transpose(1, 0, 2)
        amp = (patterns * effort[:, None])[:, :, None]
        floor = 0.03 * sosfilt(SOS, self.rng.normal(0, 1, (N_CH, n * WIN)), axis=1).reshape(N_CH, n, WIN).transpose(1, 0, 2)
        x = amp * noise + floor
        x = np.einsum("ij,njt->nit", self.mix, x)
        if shift > 0:                                # electrode shift: partial rotation to neighbour
            x = (1 - shift) * x + shift * np.roll(x, -1, axis=1)
        return x.astype(np.float32)

    def effort_trace(self, n, level=1.0, rho=0.8):
        e = np.zeros(n)
        z = self.rng.normal(0, 1)
        for t in range(n):
            z = rho * z + np.sqrt(1 - rho ** 2) * self.rng.normal(0, 1)
            e[t] = level * np.exp(self.sigma_e * z)
        return e

    def repetitions(self, classes, n_rep=6, win_per_rep=10, shift=0.0, level=1.0):
        """Ninapro-style protocol: each class repeated n_rep times; one pattern per repetition."""
        X, y, r, mav = [], [], [], []
        for cls in classes:
            pats = self.pattern(cls, n_rep)
            for rep in range(n_rep):
                p = np.repeat(pats[rep][None], win_per_rep, axis=0)
                p = p * np.exp(0.05 * self.rng.normal(0, 1, p.shape))      # window jitter
                e = self.effort_trace(win_per_rep, level)
                f, m = td_features(self.raw(p, e, shift))
                X.append(f); mav.append(m)
                y += [cls] * win_per_rep; r += [rep + 1] * win_per_rep
        return np.vstack(X), np.array(y), np.array(r), np.vstack(mav)


# ----------------------------------------------------------------------------- decoder
class Decoder:
    """Shrinkage LDA on TD features + optional temperature scaling (Guo et al., 2017)."""

    def __init__(self):
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.T = 1.0

    def fit(self, X, y):
        self.lda.fit(X, y)
        self.classes_ = self.lda.classes_
        return self

    def logits(self, X):
        return self.lda.decision_function(X)

    def proba(self, X, calibrated=True):
        z = self.logits(X) / (self.T if calibrated else 1.0)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def fit_temperature(self, X, y):
        z = self.logits(X)
        idx = np.searchsorted(self.classes_, y)
        best, bestT = np.inf, 1.0
        for T in np.exp(np.linspace(np.log(0.5), np.log(20), 120)):
            zz = z / T
            zz = zz - zz.max(axis=1, keepdims=True)
            lp = zz - np.log(np.exp(zz).sum(axis=1, keepdims=True))
            nll = -lp[np.arange(len(y)), idx].mean()
            if nll < best:
                best, bestT = nll, T
        self.T = bestT
        return bestT


def ece(p, y_idx, n_bins=10):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = pred == y_idx
    bins = np.linspace(0, 1, n_bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        e += m.mean() * abs(acc[m].mean() - conf[m].mean())
        rows.append((conf[m].mean(), acc[m].mean(), m.sum()))
    return e, rows


def split_eval(subj, classes, shift=0.0, win_per_rep=10):
    """Ninapro convention: train reps 1,3,4,6; test reps 2,5."""
    X, y, r, _ = subj.repetitions(classes, win_per_rep=win_per_rep)
    tr = np.isin(r, [1, 3, 4, 6])
    dec = Decoder().fit(X[tr], y[tr])
    if shift > 0:
        Xs, ys, rs, _ = subj.repetitions(classes, win_per_rep=win_per_rep, shift=shift)
        te = np.isin(rs, [2, 5])
        return np.mean(dec.lda.predict(Xs[te]) == ys[te])
    te = np.isin(r, [2, 5])
    return np.mean(dec.lda.predict(X[te]) == y[te])
