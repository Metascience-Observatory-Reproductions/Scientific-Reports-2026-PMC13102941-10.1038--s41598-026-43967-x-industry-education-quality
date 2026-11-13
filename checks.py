"""Consistency checks between the Supplementary Dataset of PMC13102941 and the paper's text
(no generator needed). Numpy only.

1. The indicator columns are not standardised the way the Methods describe.
2. The indicator types in Table 1 against the values (integer, percentage, graded score).
3. Dimensions: 23 indicators / 642 rows in the workbook against 26 / 625 in the paper.
4. QualityScore is unrelated to the indicators.
5. What a model can reach on the workbook's own Train/Validation split, against the paper's
   reported validation MSE, MAE and R2.
6. The Train/Validation split.

Run:  python checks.py
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
with open(HERE / "supplementary_dataset.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
FEATURES = ["I1", "I2", "I3", "T1", "T2", "T3", "T4", "C1", "C2", "C3", "C4",
            "E1", "E2", "E3", "E4", "E5", "S1", "S2", "S3", "S4", "S5", "S6", "S7"]
X = np.array([[float(r[c]) for c in FEATURES] for r in rows])
y = np.array([float(r["QualityScore"]) for r in rows])
split = np.array([r["Split"] for r in rows])
n = len(rows)
TYPE = {  # indicator property, as printed in the paper's Table 1
    "I1": "continuous", "I2": "continuous", "I3": "integer",
    "T1": "percentage", "T2": "integer", "T3": "continuous", "T4": "percentage",
    "C1": "integer", "C2": "percentage", "C3": "integer", "C4": "continuous",
    "E1": "integer", "E2": "continuous", "E3": "grade", "E4": "integer", "E5": "grade",
    "S1": "percentage", "S2": "continuous", "S3": "grade", "S4": "integer",
    "S5": "grade", "S6": "percentage", "S7": "percentage",
}

print("1. Are the indicator columns z-scored?")
mean, sd = X.mean(0), X.std(0, ddof=0)
print(f"   z-scoring a column gives mean 0 and SD 1 exactly. Here, over {n} rows:")
print(f"   column means from {mean.min():+.4f} to {mean.max():+.4f} (largest |mean| {np.abs(mean).max():.4f});"
      f" SDs from {sd.min():.4f} to {sd.max():.4f}")
print(f"   columns with |mean| < 1e-9 and SD within 1e-9 of 1: "
      f"{int(((np.abs(mean) < 1e-9) & (np.abs(sd - 1) < 1e-9)).sum())} of {len(FEATURES)}")
print(f"   pooled over all {X.size} values: mean {X.mean():+.4f}, SD {X.std():.4f}, "
      f"min {X.min():.3f}, max {X.max():.3f}")

print("\n2. Values against the indicator types in Table 1")
for kind, rule, test in (
    ("integer", "whole numbers", lambda c: np.abs(c - np.round(c)) < 1e-9),
    ("percentage", "between 0 and 100", lambda c: (c >= 0) & (c <= 100)),
    ("grade", "between 0 and 1 (min-max scaled)", lambda c: (c >= 0) & (c <= 1)),
    ("continuous", "positive (money, hours, months, days)", lambda c: c > 0),
):
    cols = [i for i, f in enumerate(FEATURES) if TYPE[FEATURES[i]] == kind]
    ok = np.mean([test(X[:, i]).mean() for i in cols])
    print(f"   {kind:<10} ({len(cols):>2} columns: {', '.join(FEATURES[i] for i in cols)})")
    print(f"              share of values that are {rule}: {100 * ok:.1f}%")
print(f"   values below zero: {(X < 0).sum()} of {X.size} ({100 * (X < 0).mean():.1f}%), in every one of the "
      f"{int(((X < 0).any(0)).sum())} columns, including {FEATURES[17]} (Average salary of graduates, yuan)")

print("\n3. Dimensions")
blank = sum(1 for r in rows for v in r.values() if v.strip() == "")
print(f"   workbook: {n} rows; {len(FEATURES)} indicator columns plus QualityScore; blank cells: {blank}")
print("   paper: Table 1 lists 23 indicators (I1-I3, T1-T4, C1-C4, E1-E5, S1-S7), the text and Table 4 say 26;")
print("          '642 valid project cycle samples', then 17 excluded (missing > 40%), leaving 625 x 26;")
print("          'missing rate of less than 3%'; Fig. 4 reports eight professional / cooperation subsets.")
print(f"   the workbook has {n} rows ({n - 17} would be left after excluding 17), no blank cell, and no")
print("   column naming a major or a cooperation type: the columns are SampleID, Split, the 23 indicators, QualityScore")

print("\n4. QualityScore against the indicators")
r = np.array([np.corrcoef(X[:, i], y)[0, 1] for i in range(X.shape[1])])
crit = 1.96 / np.sqrt(n)
print(f"   correlation of QualityScore with each indicator: from {r.min():+.3f} to {r.max():+.3f};"
      f" {int((np.abs(r) > crit).sum())} of {len(r)} beyond +-{crit:.3f} (about {0.05 * len(r):.1f} expected by chance)")
print(f"   QualityScore: min {y.min():.4f}, max {y.max():.4f}, mean {y.mean():.4f}, SD {y.std(ddof=1):.4f};"
      f" {int((y == 1.0).sum())} cell(s) equal to 1.0")

print("\n5. A linear model on the workbook's own Train / Validation split")
tr, va = split == "Train", split == "Validation"
A = np.column_stack([np.ones(n), X])
beta, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
pred = A[va] @ beta
mse = np.mean((y[va] - pred) ** 2)
mae = np.mean(np.abs(y[va] - pred))
var_va = np.mean((y[va] - y[va].mean()) ** 2)
r2 = 1 - mse / var_va
mse_mean = np.mean((y[va] - y[tr].mean()) ** 2)
print(f"   validation rows: {int(va.sum())}; variance of QualityScore on them: {var_va:.4f}")
print(f"   predicting the training mean:  MSE {mse_mean:.4f}")
print(f"   linear regression (train {int(tr.sum())}): validation MSE {mse:.4f}, MAE {mae:.4f}, R2 {r2:+.3f}")
print("   paper (validation set): BPNN MSE 0.0114, MAE 0.0816, R2 0.947; LR R2 0.891; XGBR MSE 0.0129")
print(f"   an R2 of 0.947 with MSE 0.0114 implies a validation variance of {0.0114 / (1 - 0.947):.3f};"
      f" the workbook's is {var_va:.4f}")
print(f"   so the paper's MSE (0.0114) and MAE (0.0816) are about the size a predictor with no skill gets here"
      f" (mean: MSE {mse_mean:.4f}); an R2 of 0.947 is not")

print("\n6. Split")
first_val = int(np.argmax(va))
print(f"   Train rows: {int(tr.sum())}, Validation rows: {int(va.sum())}; "
      f"Train = rows 1-{first_val}, Validation = rows {first_val + 1}-{n} (in file order, not shuffled)")
print(f"   int(0.8 * {n}) = {int(0.8 * n)}; the paper states no split ratio")
