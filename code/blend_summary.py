"""Summarize out_rev/blend_check.json (simple blend pooled over the single firing window vs. over the leaky belief).
Group means, paired differences from user-only with bootstrap 95% CIs, and failure-reason shares. Writes out_rev/blend_summary.json."""
import json
import numpy as np

D = "."
BC = json.load(open(f"{D}/out_rev/blend_check.json"))
rng = np.random.default_rng(519)


def boot(x, n=10000):
    x = np.asarray(x); idx = rng.integers(0, len(x), (n, len(x)))
    return [float(np.percentile(x[idx].mean(1), 2.5)), float(np.percentile(x[idx].mean(1), 97.5))]


out = {}
for db in ["DB2", "DB3"]:
    keys = [k for k in BC if k.startswith(db + "_")]
    pols = ["PAL0", "PAL5", "PAL3", "BLEND_window", "BLEND_logb"]
    U = {p: np.array([BC[k][p]["U"] for k in keys]) for p in pols}
    o = dict(n=len(keys), mean={p: float(U[p].mean()) for p in pols},
             success={p: float(np.mean([BC[k][p]["succ"] for k in keys])) for p in pols})
    for p in ["BLEND_window", "BLEND_logb"]:
        d = U[p] - U["PAL0"]
        o[f"{p}_vs_user"] = dict(diff=float(d.mean()), ci=boot(d), n_pos=int((d > 0).sum()))
    d = U["BLEND_logb"] - U["BLEND_window"]
    o["logb_minus_window"] = dict(diff=float(d.mean()), ci=boot(d), n_pos=int((d > 0).sum()))
    best = np.maximum(U["PAL0"], U["PAL5"])
    o["ctp_logb"] = dict(mean=float((U["BLEND_logb"] - best).mean()), ci=boot(U["BLEND_logb"] - best),
                         n_pos=int((U["BLEND_logb"] - best > 0).sum()))
    # failure reasons as share of all trials (pooled over participants)
    reasons = {}
    for p in pols:
        tot = {}
        for k in keys:
            for r, c in BC[k][p]["reasons"].items():
                tot[r] = tot.get(r, 0) + c
        n = sum(tot.values())
        reasons[p] = {r: c / n for r, c in sorted(tot.items())}
    o["reasons"] = reasons
    out[db] = o
json.dump(out, open(f"{D}/out_rev/blend_summary.json", "w"), indent=1)
for db in out:
    o = out[db]
    print(db, {p: round(v, 2) for p, v in o["mean"].items()})
    print("  window-user", round(o["BLEND_window_vs_user"]["diff"], 3), [round(x, 2) for x in o["BLEND_window_vs_user"]["ci"]],
          " logb-user", round(o["BLEND_logb_vs_user"]["diff"], 3), [round(x, 2) for x in o["BLEND_logb_vs_user"]["ci"]],
          o["BLEND_logb_vs_user"]["n_pos"], " logb-window", round(o["logb_minus_window"]["diff"], 3))
    for p in ["PAL0", "BLEND_window", "BLEND_logb", "PAL5"]:
        print("  ", p, {r: round(v, 3) for r, v in o["reasons"][p].items()})
