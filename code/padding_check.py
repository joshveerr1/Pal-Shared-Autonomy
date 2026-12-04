"""Review check: trials whose recorded grasp segment was shorter than the 27 intent + hold windows were filled by repeating
plateau windows (realdata.build). Count them and recompute PAL-3 minus user-only and PAL-3 CTP without them.
Revised analysis, rho = 0.8, no shift, DB2 and DB3. Reads out_rev/trial_log_real.csv.gz; writes out_rev/padding_summary.json."""
import json
import numpy as np, pandas as pd

D = "."
rng = np.random.default_rng(519)
d = pd.read_csv(f"{D}/out_rev/trial_log_real.csv.gz", low_memory=False)
d = d[d.db.isin(["DB2", "DB3"])]
d = d[pd.to_numeric(d["shift"], errors="coerce").eq(0.0) & d.rho.eq(0.8)]


def boot(x, n=10000):
    x = np.asarray(x); idx = rng.integers(0, len(x), (n, len(x)))
    return [float(np.percentile(x[idx].mean(1), 2.5)), float(np.percentile(x[idx].mean(1), 97.5))]


def stats(sub):
    u = sub.groupby("level").U.mean()
    return float(u["PAL3"] - u["PAL0"]), float(u["PAL3"] - max(u["PAL0"], u["PAL5"]))


out = {}
for db in ["DB2", "DB3"]:
    x = d[d.db == db]
    # padding is a property of the trial stream, identical across policies: check, then count on one policy
    piv = x.pivot_table(index=["subject", "trial"], columns="level", values="padded")
    assert (piv.nunique(axis=1) == 1).all()
    parts = []
    for sid, s in x.groupby("subject"):
        one = s[s.level == "PAL0"]
        d3a, ca = stats(s)
        keep = s[s.padded == 0]
        d3e, ce = stats(keep) if keep.trial.nunique() > 0 else (None, None)
        parts.append(dict(sid=int(sid), n_trials=int(len(one)), n_padded=int(one.padded.sum()), max_pad=int(one.n_pad.max()),
                          mean_pad_if_padded=float(one.n_pad[one.padded == 1].mean()) if one.padded.any() else 0.0,
                          d3_all=d3a, ctp_all=ca, d3_excl=d3e, ctp_excl=ce))
    P = pd.DataFrame(parts)
    inc = P.dropna(subset=["d3_excl"])
    g = dict(n=len(P), n_excl=len(inc), n_padded=int(P.n_padded.sum()), n_trials=int(P.n_trials.sum()),
             max_pad=int(P.max_pad.max()), d3_all=float(P.d3_all.mean()), ctp_all=float(P.ctp_all.mean()),
             d3_excl=float(inc.d3_excl.mean()), ctp_excl=float(inc.ctp_excl.mean()),
             d3_excl_ci=boot(inc.d3_excl), ctp_excl_ci=boot(inc.ctp_excl),
             d3_excl_pos=int((inc.d3_excl > 0).sum()), ctp_excl_pos=int((inc.ctp_excl > 0).sum()),
             d3_all_same_n=float(P.loc[inc.index, "d3_all"].mean()), ctp_all_same_n=float(P.loc[inc.index, "ctp_all"].mean()))
    out[db] = dict(participants=parts, group=g)

allP = pd.DataFrame([p for db in out for p in out[db]["participants"]])
padded_trials = allP.n_padded.sum()
out["all"] = dict(n_padded=int(padded_trials), n_trials=int(allP.n_trials.sum()),
                  max_participant=int(allP.n_padded.max()), min_participant=int(allP.n_padded.min()),
                  n_participants_all_padded=int((allP.n_padded == allP.n_trials).sum()),
                  mean_windows_if_padded=float((allP.mean_pad_if_padded * allP.n_padded).sum() / padded_trials),
                  max_abs_change_d3=max(abs(out[db]["group"]["d3_excl"] - out[db]["group"]["d3_all"]) for db in ["DB2", "DB3"]),
                  max_abs_change_ctp=max(abs(out[db]["group"]["ctp_excl"] - out[db]["group"]["ctp_all"]) for db in ["DB2", "DB3"]))
json.dump(out, open(f"{D}/out_rev/padding_summary.json", "w"), indent=1)
for db in ["DB2", "DB3"]:
    print(db, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[db]["group"].items()})
print("all", out["all"])
