"""
Task environment, level policies and metrics for the prosthetic shared-autonomy harness.
One decision every 200 ms window. Four decision points: initiate, select grasp, set force, release.
"""
import numpy as np
from emg import SurrogateSubject, Decoder, td_features, GRASPS

DT = 0.2                 # s per window
V_SUCCESS = 1.0
LAMBDA_T = 0.10          # utility per second of user time
C_WAIT = 0.10            # cost of holding one more decision cycle (~1 s of time)
C_MISFIRE = 0.30         # unintended closure with no object (Ch2: misfire >> miss)
T_MAX = 6.0              # s, trial timeout
N_REST_MAX, N_INT, N_HOLD, N_REL = 7, 22, 5, 6
REST = 6                 # decoder index of the rest class (classes 0..5 = grasps, 6 = rest)
SIBLING = {0: 1, 1: 0, 2: 0, 3: 4, 4: 3, 5: 4}   # most confusable grasp

# object: (canonical grasp, alternative grasp, force 1=firm 0=light, h_grasp, h_crush, h_slip/drop)
OBJECTS = {
    "water bottle":    (0, 3, 1, 0.3, 0.0, 0.5),
    "hot-coffee mug":  (2, 0, 1, 1.5, 0.2, 2.0),
    "raw egg":         (3, 1, 0, 1.0, 3.0, 3.0),
    "key":             (5, 4, 0, 0.3, 0.05, 0.3),
    "paper cup":       (0, 1, 0, 0.8, 2.0, 2.0),
    "apple":           (1, 0, 0, 0.2, 0.3, 0.3),
    "grocery bag":     (2, 0, 1, 0.3, 0.0, 0.8),
    "pen":             (4, 3, 0, 0.2, 0.1, 0.2),
}
OBJ_NAMES = list(OBJECTS)


def p_star(obj):
    """Ch. 2 optimal threshold p* = C_FP / (C_FP + C_FN) with object-specific misfire cost."""
    h = OBJECTS[obj][3] + LAMBDA_T * 1.0         # wrong grasp: harm + ~1 s to recover
    return h / (h + C_WAIT)


# ============================================================================= trial generation
def make_population(pop, n_subj, seed0, sigma_r):
    return [dict(pop=pop, seed=seed0 + i, sigma_r=sigma_r) for i in range(n_subj)]


def prepare_subject(spec, n_trials, q_alt=0.15, shift=0.0, lp_sigma=0.10):
    """Train the decoder on a Ninapro-style protocol, then pre-generate EMG streams for task trials.
    Common random numbers: the same seed gives the same objects/intents with and without shift."""
    rng = np.random.default_rng(spec["seed"])
    subj = SurrogateSubject(rng, spec["sigma_r"])
    classes = list(range(6)) + [-1]
    X, y, r, mav = subj.repetitions(classes, n_rep=6, win_per_rep=10, level=1.0)
    tr, va = np.isin(r, [1, 3, 4, 6]), np.isin(r, [2, 5])
    yy = np.where(y < 0, REST, y)
    dec = Decoder().fit(X[tr], yy[tr])
    T = dec.fit_temperature(X[va], yy[va])
    mav_ref = mav[(y >= 0)].mean()

    trng = np.random.default_rng(spec["seed"] + 10_000)
    trials = []
    for k in range(n_trials):
        obj = OBJ_NAMES[trng.integers(len(OBJ_NAMES))]
        canon, alt, force, *_ = OBJECTS[obj]
        g = alt if trng.random() < q_alt else canon
        n_rest = int(trng.integers(3, N_REST_MAX + 1))
        level = 1.5 if force == 1 else 0.75
        # rest / transport windows: low activity, occasional transport bursts (arm motion)
        p_rest = subj.pattern(-1, n_rest)
        burst = trng.random(n_rest) < 0.20
        if burst.any():
            mix = subj.pattern(int(trng.integers(6)), burst.sum()) * trng.uniform(0.10, 0.40, (burst.sum(), 1))
            p_rest[burst] = p_rest[burst] + mix
        e_rest = subj.effort_trace(n_rest, 1.0)
        # intent windows: one repetition-level pattern, limb-position perturbation, onset ramp, fatigue drift
        pat = subj.pattern(g, 1)[0] * np.exp(lp_sigma * trng.normal(0, 1, 12))
        p_int = np.repeat(pat[None], N_INT, 0) * np.exp(0.05 * trng.normal(0, 1, (N_INT, 12)))
        ramp = np.ones(N_INT); ramp[0], ramp[1] = 0.35, 0.7
        fatigue = 1 - 0.01 * np.arange(N_INT)
        e_int = subj.effort_trace(N_INT, level) * ramp * fatigue
        # holding windows: sustained, lower drive
        p_hold = np.repeat(pat[None], N_HOLD, 0) * np.exp(0.05 * trng.normal(0, 1, (N_HOLD, 12)))
        e_hold = subj.effort_trace(N_HOLD, 0.55 * level)
        # release windows: relaxation to rest
        p_rel = subj.pattern(-1, N_REL)
        e_rel = subj.effort_trace(N_REL, 1.0)
        P = np.vstack([p_rest, p_int, p_hold, p_rel])
        E = np.concatenate([e_rest, e_int, e_hold, e_rel])
        feats, mv = td_features(subj.raw(P, E, shift))
        prob = dec.proba(feats, calibrated=True)
        prob_raw = dec.proba(feats, calibrated=False)
        trials.append(dict(obj=obj, g=g, force=force, n_rest=n_rest, prob=prob, prob_raw=prob_raw,
                           mav=mv.mean(axis=1) / mav_ref,
                           u=trng.random(12), wrong=int(trng.integers(5)), kappa_z=trng.normal(0, 1, 2),
                           ddm_seed=int(trng.integers(1 << 31))))
    return dict(spec=spec, T=T, trials=trials)


# ============================================================================= context witness
def context(trial, rho):
    """Simulated object recogniser. Knows the object, not the user. Reliability rho, overconfident."""
    canon, alt, force, *_ = OBJECTS[trial["obj"]]
    u = trial["u"]
    correct = u[0] < rho
    if correct:
        g_ctx = canon
        kappa = 1 / (1 + np.exp(-(1.9 + 0.5 * trial["kappa_z"][0])))         # mean ~0.86
        obj_seen = trial["obj"]
    else:
        g_ctx = SIBLING[canon] if u[1] < 0.6 else [k for k in range(6) if k != canon][trial["wrong"]]
        kappa = 1 / (1 + np.exp(-(1.2 + 0.5 * trial["kappa_z"][0])))         # mean ~0.76
        cand = [o for o in OBJ_NAMES if OBJECTS[o][0] == g_ctx]
        obj_seen = cand[0] if cand else trial["obj"]
    prior = np.full(6, (1 - kappa) / 5)
    prior[g_ctx] = kappa
    force_ctx = force if u[2] < rho else 1 - force
    return dict(g=g_ctx, kappa=kappa, prior=prior, force=force_ctx, obj=obj_seen,
                place_ok=u[3] < rho, early=(u[4] > rho) and (u[5] < 0.3), correct=correct)


# ============================================================================= human models
def ddm_veto(match, rng, v=2.5, a=1.0, sigma=1.0, ter=0.15, deadline=0.40, dt=0.005):
    """User judges the visible pre-shape. Upper boundary = accept, lower = veto.
    Silence until the deadline counts as consent. Returns (veto, latency_s)."""
    drift = v if match else -v
    x, t = a / 2, 0.0
    while t < deadline - ter:
        x += drift * dt + sigma * np.sqrt(dt) * rng.normal()
        t += dt
        if x >= a:
            return False, t + ter
        if x <= 0:
            return True, t + ter
    return False, deadline


def ddm_detect_wrong(rng, v=3.0, a=1.0, ter=0.20):
    """After closure the wrong grasp is visible on the object; time to notice and command open."""
    x, t = a / 2, 0.0
    while True:
        x += -v * 0.005 + np.sqrt(0.005) * rng.normal()
        t += 0.005
        if x <= 0:
            return True, t + ter
        if x >= a or t > 1.5:
            return False, t + ter


# ============================================================================= policies
LEVELS = ["PAL0", "PAL1", "PAL2", "PAL3", "PAL4", "PAL5", "Oracle"]
PROFILE = {   # nominal authority per decision: initiate, select, force, release
    "PAL0": "UUUU", "PAL1": "UUUU", "PAL2": "UBBB", "PAL3": "BABB", "PAL4": "AAAB", "PAL5": "AAAA",
    "Oracle": "----",
}


EPS_ROBUST = 0.10        # robust likelihood: decoder windows are trusted up to a 10 % outlier rate


def grasp_post(p):
    """Decoder posterior over grasps conditional on activity, robustified against overconfidence."""
    g = p[:6] / max(1e-9, 1 - p[REST])
    g = g / g.sum() if g.sum() > 1e-12 else np.full(6, 1 / 6)
    return (1 - EPS_ROBUST) * g + EPS_ROBUST / 6


def act_evidence(p, mav):
    """Per-window log-odds that the user is contracting: decoder activity + amplitude, bounded."""
    lo = np.clip(np.log((1 - p[REST] + 1e-4) / (p[REST] + 1e-4)), -2, 2)
    return lo + np.clip(3.0 * (np.log(mav + 1e-6) - np.log(0.45)), -3, 3)


def run_trial(level, tr, rho, use_raw=False, leak=0.8, w_ctx=1.0, ddm_v=2.5):
    rng = np.random.default_rng(tr["ddm_seed"])
    P = tr["prob_raw"] if use_raw else tr["prob"]
    obj, g_true, f_true = tr["obj"], tr["g"], tr["force"]
    canon, alt, _, h_g, h_crush, h_drop = OBJECTS[obj]
    ctx = context(tr, rho)
    n0 = tr["n_rest"]
    out = dict(level=level, obj=obj, success=0, harm=0.0, time=T_MAX, overrides=0, vetoes=0,
               misfire=0, held=0, auth="", ctx_correct=int(ctx["g"] == g_true), handover=0,
               disagree=0, accepted=0, auto_right=0, init_window=-1, reason="timeout", hold_windows=0)

    # ------------------------------------------------------------------ oracle
    if level == "Oracle":
        out.update(success=1, time=2 * DT, auth="----", reason="ok")
        return out

    # ------------------------------------------------------------------ autonomy-only (PAL5)
    if level == "PAL5":
        out["auth"] = "AAAA"
        t_close = 1                                             # closes one window after arrival
        if ctx["early"]:                                        # premature closure during transport
            out["misfire"] = 1; out["harm"] += C_MISFIRE; t_close += 3
        grasp_ok = ctx["g"] == g_true
        force_ok = ctx["force"] == f_true
        if not grasp_ok:
            out["harm"] += h_g; out["reason"] = "grasp"
            return out
        if not force_ok:
            out["harm"] += h_crush if f_true == 0 else h_drop; out["reason"] = "force"
            if (f_true == 0 and h_crush >= 1.0) or f_true == 1:
                return out
        if not ctx["place_ok"]:
            if tr["u"][6] < 0.5:
                out["harm"] += h_drop; out["reason"] = "drop"; return out   # premature release
            rel_lat = 4
        else:
            rel_lat = 1
        out.update(success=1, time=(t_close + rel_lat) * DT, reason="ok")
        return out

    # ------------------------------------------------------------------ user-involved levels
    auth = list(PROFILE[level])
    guarded = level in ("PAL1", "PAL2", "PAL3", "PAL4")
    obj_seen = ctx["obj"]
    pstar = p_star(obj_seen) if guarded else 0.0
    fragile_seen = OBJECTS[obj_seen][2] == 0 and OBJECTS[obj_seen][4] >= 1.0

    # PAL4 operational design domain: context confidence >= 0.80
    in_odd = (level == "PAL4") and ctx["kappa"] >= 0.80
    if level == "PAL4" and not in_odd:
        out["handover"] = 1
        auth = list("UBBB")                                     # falls back to PAL2 behaviour
    eff = "PAL2" if (level == "PAL4" and not in_odd) else level

    t = 0                     # window index in the full stream
    X = 0.0                   # accumulated activation evidence (DDM / SPRT in log-odds)
    logb = np.zeros(6)        # leaky log-belief over grasps (Ch. 4 recursive Bayes)
    last = -1; streak = 0
    retries = 0
    committed = None
    stream_end = n0 + N_INT
    hold_since = None
    excluded = set()
    t_init = None
    while t < stream_end:
        p = P[t]
        act = 1 - p[REST]
        gp = grasp_post(p)
        logb = leak * logb + np.log(gp)
        X = max(0.0, 0.85 * X + act_evidence(p, tr["mav"][t]))
        arrived = t >= n0                                       # hand at object (context proximity)

        # --------------------------- initiate
        if eff == "PAL0":
            k = int(np.argmax(p))
            on = tr["mav"][t] > 0.30                            # clinical onset threshold on amplitude
            k = k if on else REST
            streak = streak + 1 if (k == last and k != REST) else (1 if k != REST else 0)
            last = k
            fire = streak >= 2
        elif eff in ("PAL1", "PAL2"):
            fire = X >= 3.0
        elif eff == "PAL3":
            fire = X >= 1.5 and arrived
        else:  # PAL4 inside ODD: autonomy initiates on arrival
            fire = arrived or (ctx["early"] and t >= n0 - 2)
        if not fire:
            t += 1; continue
        if t_init is None:
            t_init = t; out["init_window"] = t - n0
        if t < n0:                                              # closure before the user intended
            out["misfire"] += 1; out["harm"] += C_MISFIRE
            t += 3; X = 0.0; streak = 0; logb[:] = 0; t_init = None
            if t >= stream_end: break
            continue

        # --------------------------- select grasp
        belief = logb.copy()
        if eff in ("PAL2", "PAL3", "PAL4"):
            belief = belief + w_ctx * np.log(ctx["prior"])
        for e in excluded:
            belief[e] = -np.inf
        post = np.exp(belief - belief.max()); post /= post.sum()
        if eff == "PAL0":
            choice = last
        elif eff in ("PAL1", "PAL2"):
            choice = int(np.argmax(post))
        else:                                                   # PAL3/4: autonomy proposes context grasp
            choice = ctx["g"] if ctx["g"] not in excluded else int(np.argmax(post))
        # low-confidence hold (rule R5): act only when posterior of the choice clears p*
        if guarded and eff in ("PAL1", "PAL2") and post[choice] < pstar:
            if hold_since is None: hold_since = t
            out["hold_windows"] += 1
            if (t - hold_since) * DT >= 2.0:                    # hand back after 2 s (R5 bound)
                eff = "PAL0"; out["handover"] = 1; auth = list("UUUU"); guarded = False
            t += 1; continue
        hold_since = None

        # --------------------------- veto window (PAL2: continued activation = approval; PAL3/4: 0.4 s veto)
        if eff in ("PAL3", "PAL4"):
            dec_choice = int(np.argmax(logb))
            if dec_choice != choice:
                out["disagree"] = 1
            veto, lat = ddm_veto(choice == g_true, rng, v=ddm_v)
            if out["disagree"]:
                out["auto_right"] = int(choice == g_true); out["accepted"] = int(not veto)
            if veto:
                out["vetoes"] += 1; excluded.add(choice)
                t += int(np.ceil(lat / DT)) + 1
                eff = "PAL2"; auth[1] = "U"                     # transition: authority returns to user
                X = 3.0
                continue
            t += 2                                              # pre-shape visible for 0.4 s
        committed = choice

        # --------------------------- set force
        # proportional channel: force follows the plateau of the contraction after closure
        mav = np.exp(np.log(tr["mav"][t + 1:t + 3] + 1e-6).mean()) if t + 3 <= len(tr["mav"]) else tr["mav"][t]
        f_user = int(np.log(mav + 1e-6) > np.log(np.sqrt(0.75 * 1.5)))
        if eff in ("PAL0",):
            f_cmd = f_user
        elif eff == "PAL1":
            f_cmd = 0 if fragile_seen else f_user                # safety floor outranks the user
        elif eff == "PAL2":
            f_cmd = f_user if ctx["force"] == f_user else (0 if fragile_seen else f_user)
        else:
            f_cmd = ctx["force"]
            if fragile_seen: f_cmd = 0

        # --------------------------- outcome of closure
        if committed != g_true:
            out["harm"] += h_g
            out["reason"] = "grasp"
            if h_g >= 1.0 and rng.random() < 0.5:               # spill / knock-over: irreversible
                break
            noticed, lat = ddm_detect_wrong(rng)
            if not noticed or retries >= 2:
                break
            out["overrides"] += 1; retries += 1; excluded.add(committed)
            t += int(np.ceil(lat / DT)) + 2                     # notice + open
            committed = None; X = 2.5; streak = 0; last = -1
            eff = "PAL2" if eff in ("PAL3", "PAL4") else eff
            continue
        if f_cmd != f_true:
            out["reason"] = "force"
            if f_true == 0:
                out["harm"] += h_crush
                if h_crush >= 1.0: break
            else:
                out["harm"] += h_drop
                break
        t_close = t
        out["held"] = 1
        break

    out["auth"] = "".join(auth)
    if not out["held"]:
        out["time"] = T_MAX
        return out

    # --------------------------- hold and release
    base = n0 + N_INT
    Ph = P[base:base + N_HOLD]
    Pr = P[base + N_HOLD:base + N_HOLD + N_REL]
    rel_auth = auth[3]
    dropped = False
    for k in range(N_HOLD):                                     # premature release while holding?
        spurious = Ph[k][REST] > 0.5
        if rel_auth == "U" and spurious:
            dropped = True; break
        if rel_auth == "B" and spurious and not ctx["place_ok"]:
            dropped = True; break                               # context failed to block
        if rel_auth == "A" and (not ctx["place_ok"]) and tr["u"][6] < 0.5 and k == 2:
            dropped = True; break
    if dropped:
        out["harm"] += h_drop; out["time"] = T_MAX; out["reason"] = "drop"
        return out
    rel_lat = None
    if rel_auth == "A":
        rel_lat = 1 if ctx["place_ok"] else 4
    else:
        for k in range(N_REL):
            if Pr[k][REST] > 0.5:
                rel_lat = k + 1; break
        if rel_lat is None:
            rel_lat = N_REL + 2
        if rel_auth == "B" and not ctx["place_ok"]:
            rel_lat += 2                                        # context hesitates, then defers to user
    out["success"] = 1; out["reason"] = "ok"
    out["time"] = (t_close - n0 + 1 + rel_lat) * DT
    return out


def utility(o):
    return V_SUCCESS * o["success"] - LAMBDA_T * o["time"] - o["harm"]
