"""Agreement of the two coders in round 1 (archived) and round 2 (blind recode), and where the scheme breaks.
  python code/kappa_round2.py
Round 1: classification/coder1.tsv and classification/coder2_sheet.xlsx (sheet 2).
Round 2: classification/round2/coder1_round2.xlsx and coder2_round2.xlsx, i.e. the blank forms after each coder fills them
(sheet 2, rows keyed by the # column). Writes classification/kappa_rounds.json."""
import json, os, sys
from collections import Counter
import openpyxl
from sklearn.metrics import cohen_kappa_score

DP = ["initiate", "select", "force", "release"]


def norm(v):
    v = "" if v is None else str(v).strip()
    v = v.replace("A^v", "Av").replace("A^{v}", "Av").replace("U\\*", "U*")
    return "N/A" if v.upper().startswith("N/A") else (v or "?")


def level(v):
    v = norm(v)
    return v if v.startswith("PAL-") and len(v) == 5 else ("N/A" if v == "N/A" else "?")


def read_xlsx(path):
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[1]
    out = {}
    for r in ws.iter_rows(values_only=True):
        if r[0] is not None and str(r[0]).isdigit():
            out[int(r[0])] = [norm(x) for x in r[3:7]] + [level(r[7])]
    assert sorted(out) == list(range(1, 15)), f"{path}: expected systems 1-14"
    return out


def round1():
    c1 = {}
    for l in open("classification/coder1.tsv"):
        x = l.rstrip("\n").split("\t")
        c1[int(x[0])] = [norm(v) for v in x[1:5]] + ["PAL-" + x[5]]
    return c1, read_xlsx("classification/coder2_sheet.xlsx")


def stats(c1, c2):
    a = [v for k in range(1, 15) for v in c1[k][:4]]; b = [v for k in range(1, 15) for v in c2[k][:4]]
    la = [c1[k][4] for k in range(1, 15)]; lb = [c2[k][4] for k in range(1, 15)]
    s = dict(decision_cells=dict(n=56, agree=sum(i == j for i, j in zip(a, b)), kappa=float(cohen_kappa_score(a, b))),
             levels=dict(n=14, agree=sum(i == j for i, j in zip(la, lb)), kappa=float(cohen_kappa_score(la, lb))))
    for d, name in enumerate(DP):
        s[name] = dict(n=14, agree=sum(c1[k][d] == c2[k][d] for k in range(1, 15)))
    s["confusions"] = {f"{i} vs {j}": n for (i, j), n in Counter(tuple(sorted((x, y))) for x, y in zip(a, b) if x != y).most_common()}
    s["level_disagreements"] = [dict(system=k, coder1=c1[k][4], coder2=c2[k][4]) for k in range(1, 15) if c1[k][4] != c2[k][4]]
    s["unknown_share"] = dict(coder1=sum(v == "?" for v in a) / 56, coder2=sum(v == "?" for v in b) / 56)
    return s


res = {"round1": stats(*round1())}
p1, p2 = "classification/round2/coder1_round2.xlsx", "classification/round2/coder2_round2.xlsx"
if os.path.exists(p1) and os.path.exists(p2):
    r2 = (read_xlsx(p1), read_xlsx(p2))
    res["round2"] = stats(*r2)
    r1c1, r1c2 = round1()
    res["test_retest"] = {c: dict(cells=sum(x == y for k in range(1, 15) for x, y in zip(o[k][:4], n[k][:4])), n=56)
                          for c, o, n in [("coder1", r1c1, r2[0]), ("coder2", r1c2, r2[1])]}
else:
    print("round 2 sheets not found: fill the blank forms in classification/round2/ and save them as", p1, "and", p2)
for k, v in res.items():
    if k.startswith("round"):
        print(k, "cells", v["decision_cells"]["agree"], "/56 kappa", round(v["decision_cells"]["kappa"], 2),
              "| levels", v["levels"]["agree"], "/14 kappa", round(v["levels"]["kappa"], 2), "| confusions", v["confusions"])
json.dump(res, open("classification/kappa_rounds.json", "w"), indent=1)
