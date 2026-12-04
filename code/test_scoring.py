"""Unit tests for the revised endpoint (harness.SCORING = "v2"). Run: python code/test_scoring.py
Checks: wrong force is never a success, a missed release cue is a failure, the oracle and every success take at least the
minimum possible completion time (0.2 s closure + 1.0 s hold + 0.2 s release = 1.4 s), and frozen scoring is unchanged."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import harness
from harness import run_trial, REST, N_INT, N_HOLD, N_REL, OBJECTS

MIN_T = 0.2 + 1.0 + 0.2


def synth(obj, g, n_rest=4, amp=None, release_cue=True, u=None):
    """A clean trial: rest, intent and hold in grasp g, release windows that show rest only if release_cue."""
    force = OBJECTS[obj][2]
    amp = amp if amp is not None else (1.5 if force == 1 else 0.75)
    def row(k, pk):
        r = np.full(7, (1 - pk) / 6); r[k] = pk; return r
    P = [row(REST, 0.95)] * n_rest + [row(g, 0.95)] * N_INT + [row(g, 0.95)] * N_HOLD \
        + [row(REST, 0.95) if release_cue else row(g, 0.95)] * N_REL
    P = np.array(P)
    mav = np.concatenate([np.full(n_rest, 0.05), np.full(N_INT, amp), np.full(N_HOLD, 0.55 * amp),
                          np.full(N_REL, 0.05 if release_cue else amp)])
    return dict(obj=obj, g=g, force=force, n_rest=n_rest, prob=P, prob_raw=P, mav=mav,
                u=np.array(u if u is not None else [0.0] * 12), wrong=0, kappa_z=np.zeros(2), ddm_seed=1)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def main():
    # 1. wrong force on a light, low-crush object (pen) under autonomy-only: success before, failure after
    u = [0.0] * 12; u[2] = 0.99                           # recognizer right about the grasp, wrong about force at rho = 0.8
    tr = synth("pen", OBJECTS["pen"][0], u=u)
    harness.SCORING = "frozen"; o_f = run_trial("PAL5", tr, 0.8)
    harness.SCORING = "v2";     o_v = run_trial("PAL5", tr, 0.8)
    check("frozen scoring reproduces the archived defect (pen, firm force, success = 1)", o_f["success"] == 1 and o_f["harm"] > 0)
    check("v2: wrong force is a failure (PAL-5)", o_v["success"] == 0 and o_v["reason"] == "force" and o_v["time"] == harness.T_MAX)
    # same for a user-involved level: user squeezes firmly on the apple (light object, crush harm 0.3 < 1)
    tr = synth("apple", OBJECTS["apple"][0], amp=1.6)
    harness.SCORING = "frozen"; o_f = run_trial("PAL0", tr, 0.8)
    harness.SCORING = "v2";     o_v = run_trial("PAL0", tr, 0.8)
    check("frozen: PAL-0 firm squeeze on apple scored success", o_f["success"] == 1 and o_f["harm"] > 0)
    check("v2: wrong force is a failure (PAL-0)", o_v["success"] == 0 and o_v["reason"] == "force")
    # 2. missed release cue: the user never relaxes in the release window
    tr = synth("apple", OBJECTS["apple"][0], release_cue=False)
    harness.SCORING = "frozen"; o_f = run_trial("PAL0", tr, 0.8)
    harness.SCORING = "v2";     o_v = run_trial("PAL0", tr, 0.8)
    check("frozen: missed release still scored success after a delay", o_f["success"] == 1)
    check("v2: missed release cue is a failure", o_v["success"] == 0 and o_v["reason"] == "release")
    # 3. minimum completion time
    harness.SCORING = "v2"
    o = run_trial("Oracle", synth("apple", 1), 0.8)
    check(f"v2: oracle time = {o['time']:.2f} s = minimum {MIN_T:.1f} s", abs(o["time"] - MIN_T) < 1e-9)
    tr = synth("apple", OBJECTS["apple"][0])
    times = {L: run_trial(L, tr, 1.0)["time"] for L in ["PAL0", "BLEND", "PAL1", "PAL2", "PAL3", "PAL4", "PAL5"]}
    check("v2: every policy on a clean trial takes >= 1.4 s " + str({k: round(v, 2) for k, v in times.items()}),
          all(v >= MIN_T - 1e-9 for v in times.values()))
    rng = np.random.default_rng(0)
    worst = 99.0
    for k in range(400):                                   # random clean trials: no success faster than the minimum
        obj = list(OBJECTS)[k % 8]; uu = list(rng.random(12))
        tr = synth(obj, OBJECTS[obj][0], n_rest=int(rng.integers(3, 8)), u=uu)
        for L in ["PAL0", "BLEND", "PAL1", "PAL2", "PAL3", "PAL4", "PAL5", "Oracle"]:
            o = run_trial(L, tr, float(rng.uniform(0.5, 1.0)))
            if o["success"]:
                worst = min(worst, o["time"])
    check(f"v2: fastest success over 3200 random trials = {worst:.2f} s >= 1.4 s", worst >= MIN_T - 1e-9)
    harness.SCORING = "frozen"
    print("all scoring tests passed")


if __name__ == "__main__":
    main()
