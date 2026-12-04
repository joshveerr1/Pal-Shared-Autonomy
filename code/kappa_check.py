"""Recompute both agreement statistics of the two-coder pilot from the source files (Section V-F, Table S4).
  python code/kappa_check.py
Coder 1 (J. Randhawa): classification/coder1.tsv. Coder 2 (H. Nijjar): classification/coder2_sheet.xlsx, sheet 2."""
import json
import openpyxl
from sklearn.metrics import cohen_kappa_score

c1 = [l.rstrip('\n').split('\t') for l in open('classification/coder1.tsv')]
ws = openpyxl.load_workbook('classification/coder2_sheet.xlsx', data_only=True).worksheets[1]
c2 = [[str(r[0]), r[3], r[4], r[5], r[6], r[7]] for r in ws.iter_rows(values_only=True) if r[0] is not None and str(r[0]).isdigit()]
a, b = [], []
for x, y in zip(c1, c2):
    assert x[0] == y[0]
    a += x[1:5]; b += [str(v) for v in y[1:5]]
la = ['PAL-' + x[5] for x in c1]
lb = [str(y[5]) if str(y[5]).startswith('PAL') else ('N/A' if 'N/A' in str(y[5]) else '?') for y in c2]
cells = dict(n=len(a), agree=sum(i == j for i, j in zip(a, b)), kappa=cohen_kappa_score(a, b))
levels = dict(n=len(la), agree=sum(i == j for i, j in zip(la, lb)), kappa=cohen_kappa_score(la, lb))
ref = json.load(open('classification/kappa.json'))
print('decision cells:', cells, '| archived', ref['decision_cells']['agree'], round(ref['decision_cells']['kappa'], 4))
print('overall levels:', levels, '| archived', ref['levels']['agree'], round(ref['levels']['kappa'], 4))
assert cells['agree'] == ref['decision_cells']['agree'] and abs(cells['kappa'] - ref['decision_cells']['kappa']) < 1e-9
assert levels['agree'] == ref['levels']['agree'] and abs(levels['kappa'] - ref['levels']['kappa']) < 1e-9
print('both statistics match kappa.json')
