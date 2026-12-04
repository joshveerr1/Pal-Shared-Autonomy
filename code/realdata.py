"""Real Ninapro data layer: builds the same trial structure the harness expects, from recorded EMG.

DB3 (transradial, Delsys Trigno, 12 ch, 2 kHz, raw):  file S#_E2_A1.mat, exercise C labels 18-40.
DB1 (intact, Otto Bock MyoBock, 10 ch, 100 Hz, RMS-rectified): file S#_A1_E3.mat, exercise C labels 1-23.
Task grasps: large diameter, power sphere, fixed hook, tripod, prismatic pinch, lateral (+ rest).
"""
import sys
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, "/home/claude/sim")
from emg import td_features, Decoder
from harness import OBJECTS, OBJ_NAMES, N_REST_MAX, N_INT, N_HOLD, N_REL, REST

FORCE_GAIN = (0.75, 1.5, 0.55)   # light, firm, holding fraction (frozen; varied only in the sensitivity analysis)
GRASP_IDS = {"DB3": [18, 27, 20, 30, 31, 34], "DB2": [18, 27, 20, 30, 31, 34], "DB1": [1, 10, 3, 13, 14, 17],
             "DB6": [1, 10, 3, 9, 11, 6]}   # DB6 has 7 grasps; nearest available mapped onto the six task slots
SPLIT = {"DB3": ([1, 3, 4, 6], [2, 5]), "DB2": ([1, 3, 4, 6], [2, 5]), "DB1": ([1, 3, 4, 6, 8, 9, 10], [2, 5, 7]),
         "DB6": ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12])}
FS = {"DB3": 2000, "DB2": 2000, "DB6": 2000, "DB1": 100}
SOS = butter(4, [20, 450], btype="bandpass", fs=2000, output="sos")
# Revision (Section IV-A/B). "frozen" reproduces the archived preprocessing (channel mask and amplitude scale estimated from the
# whole recording). "train_only" fits the channel mask and the amplitude scale on the training repetitions of the training
# recording only and applies them unchanged to held-out repetitions, shifted copies, and the other DB6 day. The band-pass filter
# is zero-phase (sosfiltfilt) over the whole recording: it is offline and non-causal, has no fitted parameters, and the replay
# therefore makes no claim about device latency.
PREP = "frozen"


def rep_per_sample(lab, rep):
    """Repetition of every sample; rest inherits the repetition of the following movement (as the segments do)."""
    r = rep.copy()
    nxt = 1
    for i in range(len(lab) - 1, -1, -1):
        if lab[i] != 0:
            nxt = r[i]
        else:
            r[i] = nxt
    return r


_PREP_CACHE = {}


def fit_prep(db, path, train_reps):
    """Channel mask and amplitude scale from the training repetitions only (cached per recording)."""
    key = (db, path, tuple(train_reps))
    if key not in _PREP_CACHE:
        _PREP_CACHE[key] = _fit_prep(db, path, train_reps)
    return dict(_PREP_CACHE[key])


def _fit_prep(db, path, train_reps):
    d = loadmat(path, variable_names=["emg", "restimulus", "rerepetition"])
    e = d["emg"].astype(np.float64)
    m = np.isin(rep_per_sample(d["restimulus"].ravel().astype(int), d["rerepetition"].ravel().astype(int)), train_reps)
    sd = e[m].std(0)
    live = sd > 0.05 * np.median(sd)
    ef = e[:, live]
    if db != "DB1":
        ef = sosfiltfilt(SOS, ef, axis=0)
    return dict(live=live, scale=float(np.median(ef[m].std(0))), n_train_samples=int(m.sum()))


def features(db, xw):
    """xw: (n_win, n_ch, n_samp). Returns features and per-window mean amplitude."""
    if db != "DB1":
        X, mav = td_features(xw, thr=0.01)
        return X, mav.mean(1)
    m = xw.mean(2)                                     # DB1 is already rectified/RMS
    wl = np.abs(np.diff(xw, axis=2)).sum(2)
    sd = xw.std(2)
    X = np.concatenate([np.log(m + 1e-4), np.log(wl + 1e-4), np.log(sd + 1e-4)], 1)
    return X, m.mean(1)


def live_channels(db, path):
    sd = loadmat(path, variable_names=["emg"])["emg"].std(0)
    return sd > 0.05 * np.median(sd)


def fit_prep_scale(db, path, train_reps, live):
    d = loadmat(path, variable_names=["emg", "restimulus", "rerepetition"])
    e = d["emg"].astype(np.float64)[:, live]
    m = np.isin(rep_per_sample(d["restimulus"].ravel().astype(int), d["rerepetition"].ravel().astype(int)), train_reps)
    if db != "DB1":
        e = sosfiltfilt(SOS, e, axis=0)
    return float(np.median(e[m].std(0)))


def load_subject(db, path, shift=0.0, live=None, prep=None):
    keys = ["emg", "restimulus", "rerepetition"]
    d = loadmat(path, variable_names=keys)
    e = d["emg"].astype(np.float64)
    lab = d["restimulus"].ravel().astype(int)
    rep = d["rerepetition"].ravel().astype(int)
    qc = {"n_samples": len(lab), "duration_min": len(lab) / FS[db] / 60}
    sd = e.std(0)
    if prep is not None:
        live = prep["live"]
    if live is None:
        live = sd > 0.05 * np.median(sd)
    qc["dead_channels"] = [int(i + 1) for i in np.flatnonzero(~live)]
    qc["nan_samples"] = int(np.isnan(e).sum())
    e = e[:, live]
    if db != "DB1":
        e = sosfiltfilt(SOS, e, axis=0)
    e = e / (prep["scale"] if prep is not None else np.median(e.std(0)))
    if shift > 0:                                       # electrode shift: partial rotation to neighbour
        e = (1 - shift) * e + shift * np.roll(e, -1, axis=1)
    gids = GRASP_IDS[db]
    present = sorted(set(np.unique(lab)) - {0})
    qc["movements_present"] = len(present)
    qc["task_grasps_present"] = [g in present for g in gids]
    # segments
    ch = np.flatnonzero(np.diff(lab) != 0) + 1
    segs = np.split(np.arange(len(lab)), ch)
    W = int(0.2 * FS[db])
    seglist = []
    for s in segs:
        L = lab[s[0]]
        if L != 0 and L not in gids:
            continue
        n = len(s) // W
        if n == 0:
            continue
        xw = np.stack([e[s[0] + k * W: s[0] + (k + 1) * W].T for k in range(n)])
        X, amp = features(db, xw)
        seglist.append(dict(lab=L, rep=int(rep[s[0]]), X=X, amp=amp, start=int(s[0])))
    # rest segments inherit the repetition of the following movement (for the train/test split)
    nxt = None
    for sg in reversed(seglist):
        if sg["lab"] != 0:
            nxt = sg["rep"]
        else:
            sg["rep"] = nxt if nxt is not None else 1
    qc["short_movement_segments"] = int(sum(1 for s in seglist if s["lab"] != 0 and len(s["X"]) < N_INT + N_HOLD))
    return seglist, qc


def build(db, path, n_trials, seed, q_alt=0.15, shift=0.0, test_path=None, live=None, mask_path=None):
    """test_path: optional different file (e.g., a later DB6 day) for the held-out repetitions.
    mask_path (train_only): recording whose training repetitions fix the channel mask (DB6: day 4 in both conditions)."""
    train_reps, test_reps = SPLIT[db]
    prep = None
    if PREP == "train_only":
        prep = fit_prep(db, path, train_reps)
        if mask_path is not None and mask_path != path:
            prep["live"] = fit_prep(db, mask_path, train_reps)["live"]
            prep["scale"] = fit_prep_scale(db, path, train_reps, prep["live"])
        live = prep["live"]
    elif live is None:
        live = live_channels(db, path) & live_channels(db, test_path) if test_path is not None else None
    segs, qc = load_subject(db, path, shift=0.0, live=live, prep=prep)
    gids = GRASP_IDS[db]
    cls = {g: i for i, g in enumerate(gids)}
    cls[0] = REST

    def stack(reps):
        X = np.vstack([s["X"] for s in segs if s["rep"] in reps])
        y = np.concatenate([[cls[s["lab"]]] * len(s["X"]) for s in segs if s["rep"] in reps])
        a = np.concatenate([s["amp"] for s in segs if s["rep"] in reps])
        return X, y, a
    # temperature from an inner split (last training repetition held out), then refit on all training reps
    Xa, ya, _ = stack(train_reps[:-1]); Xb, yb, _ = stack(train_reps[-1:])
    inner = Decoder().fit(Xa, ya); T = inner.fit_temperature(Xb, yb)
    Xt, yt, at = stack(train_reps)
    dec = Decoder().fit(Xt, yt); dec.T = T
    amp_ref = at[yt != REST].mean()
    # held-out repetitions (optionally with electrode shift)
    if test_path is not None:
        segs_te, _ = load_subject(db, test_path, shift=shift, live=live, prep=prep)
    elif shift > 0:
        segs_te, _ = load_subject(db, path, shift=shift, prep=prep)
    else:
        segs_te = segs
    test = [s for s in segs_te if s["rep"] in test_reps]
    for s in test:
        s["P"] = dec.proba(s["X"], calibrated=True)
        s["Praw"] = dec.proba(s["X"], calibrated=False)
        s["a"] = s["amp"] / amp_ref
    mov = {g: [i for i, s in enumerate(test) if s["lab"] == g] for g in gids}
    # held-out window accuracy (for reporting)
    Xh = np.vstack([s["X"] for s in test]); yh = np.concatenate([[cls[s["lab"]]] * len(s["X"]) for s in test])
    Ph = dec.proba(Xh)
    qc.update(T=float(T), acc_heldout=float((Ph.argmax(1) == yh).mean()),
              acc_heldout_grasps=float((Ph.argmax(1) == yh)[yh != REST].mean()))
    rng = np.random.default_rng(seed)

    def take(arr, start, n):
        idx = [(start + k) % len(arr) for k in range(n)]
        return arr[idx]

    def stream(s, n):
        """n windows of a movement: the recording, then the plateau repeated if the recording is shorter."""
        k = len(s["P"])
        order = list(range(k))
        plateau = list(range(k // 3, k)) or [k - 1]
        while len(order) < n:
            order += plateau
        o = np.array(order[:n])
        return s["P"][o], s["Praw"][o], s["a"][o]

    trials = []
    usable = [g for g in gids if mov[g]]
    for _ in range(n_trials):
        obj = OBJ_NAMES[rng.integers(len(OBJ_NAMES))]
        canon, alt, force, *_ = OBJECTS[obj]
        g = alt if rng.random() < q_alt else canon
        gid = gids[g]
        if not mov[gid]:
            continue                                   # subject did not perform this grasp
        si = mov[gid][rng.integers(len(mov[gid]))]
        s = test[si]
        prev = [t for t in test[:si] if t["lab"] == 0]
        nxt = [t for t in test[si + 1:] if t["lab"] == 0]
        pre = prev[-1] if prev else (nxt[0] if nxt else None)
        post = nxt[0] if nxt else pre
        n_rest = int(rng.integers(3, N_REST_MAX + 1))
        level = FORCE_GAIN[1] if force == 1 else FORCE_GAIN[0]
        P_i, Pr_i, a_i = stream(s, N_INT + N_HOLD)
        st = int(rng.integers(0, max(1, len(pre["P"]))))
        P_r, Pr_r, a_r = take(pre["P"], st, n_rest), take(pre["Praw"], st, n_rest), take(pre["a"], st, n_rest)
        P_e, Pr_e, a_e = take(post["P"], 0, N_REL), take(post["Praw"], 0, N_REL), take(post["a"], 0, N_REL)
        gain = np.concatenate([np.ones(n_rest), np.full(N_INT, level), np.full(N_HOLD, FORCE_GAIN[2] * level), np.ones(N_REL)])
        n_pad = max(0, N_INT + N_HOLD - len(s["P"]))           # windows filled by repeating the plateau (review: report)
        trials.append(dict(obj=obj, g=g, force=force, n_rest=n_rest, padded=int(n_pad > 0), n_pad=n_pad,
                           prob=np.vstack([P_r, P_i, P_e]), prob_raw=np.vstack([Pr_r, Pr_i, Pr_e]),
                           mav=np.concatenate([a_r, a_i, a_e]) * gain,
                           u=rng.random(12), wrong=int(rng.integers(5)), kappa_z=rng.normal(0, 1, 2),
                           ddm_seed=int(rng.integers(1 << 31))))
    qc["usable_grasps"] = len(usable)
    qc["prep"] = PREP
    if prep is not None:
        qc["prep_scale"] = prep["scale"]
    return dict(trials=trials, qc=qc, T=T)
