"""Regenerate the Supplementary Dataset of PMC13102941 from np.random.seed(42).

Paper: "A BP neural network model for intelligent quality monitoring of industry-education
integration and talent cultivation", Scientific Reports 2026, 16:13175.
https://doi.org/10.1038/s41598-026-43967-x

The supplementary workbook (41598_2026_43967_MOESM4_ESM.xlsx, sheet Supplementary_Dataset,
transcribed in supplementary_dataset.csv) has 642 rows. The recipe is

    np.random.seed(42)
    draws = np.random.randn(642, 24)         # row i uses stream positions 24*i .. 24*i + 23
    I1 ... S7   = draws[:, 0:23]             # the 23 indicator columns, as drawn
    QualityScore = np.clip(0.7 + 0.1 * draws[:, 23], 0, 1)
    SampleID    = "Sample_001" ... "Sample_642"
    Split       = "Train" for the first 513 rows (= int(0.8 * 642)), "Validation" for the rest

The workbook stores each number to 15 significant digits, cut toward zero (not rounded).
A cell is counted as reproduced when it equals the generated value cut that way, which means
generated - published has the sign of the value and is smaller than one unit of the 15th digit.
Cells are also reported by how they match exactly (see the summary).

Run:  python replay.py      (needs only numpy; exits non-zero if any cell fails to reproduce)
"""

import csv
import math
import sys
from decimal import Context, Decimal, ROUND_DOWN
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the generating recipe ---------------------------------------------------------------
N_ROWS, N_FEATURES = 642, 23
N_TRAIN = int(0.8 * N_ROWS)                                  # 513
np.random.seed(42)
draws = np.random.randn(N_ROWS, N_FEATURES + 1)              # 642 x 24, stream positions 0 .. 15407
FEATURES = ["I1", "I2", "I3", "T1", "T2", "T3", "T4", "C1", "C2", "C3", "C4",
            "E1", "E2", "E3", "E4", "E5", "S1", "S2", "S3", "S4", "S5", "S6", "S7"]
generated = {name: draws[:, j] for j, name in enumerate(FEATURES)}
generated["QualityScore"] = np.clip(0.7 + 0.1 * draws[:, N_FEATURES], 0.0, 1.0)
gen_id = [f"Sample_{i + 1:03d}" for i in range(N_ROWS)]
gen_split = ["Train" if i < N_TRAIN else "Validation" for i in range(N_ROWS)]

# --- compare with the published dataset ----------------------------------------------------
with open(HERE / "supplementary_dataset.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == N_ROWS

CUT15 = Context(prec=15, rounding=ROUND_DOWN)


def cut15(x):
    """x cut toward zero to 15 significant digits (from its shortest repr), as a float."""
    return float(CUT15.create_decimal(Decimal(repr(float(x)))))


def unit15(x):
    """One unit of the 15th significant digit of x."""
    return 10.0 ** (math.floor(math.log10(abs(x))) - 14) if x else 0.0


def diff_text(d):
    return "0" if d == 0 else f"{d:.2e}"


out, n_cells, n_ok, n_cut, n_text = [], 0, 0, 0, 0
failures, not_cut = [], []
for i, r in enumerate(rows):
    rec = {"row": i + 1, "SampleID": r["SampleID"]}
    ok_text = r["SampleID"] == gen_id[i]
    n_cells += 1
    n_ok += ok_text
    n_text += ok_text
    if not ok_text:
        failures.append((r["SampleID"], "SampleID"))
    rec["Split_published"], rec["Split_generated"], rec["Split_diff"] = r["Split"], gen_split[i], ""
    ok_text = r["Split"] == gen_split[i]
    n_cells += 1
    n_ok += ok_text
    n_text += ok_text
    if not ok_text:
        failures.append((r["SampleID"], "Split"))
    for name in FEATURES + ["QualityScore"]:
        pub, g = float(r[name]), float(generated[name][i])
        d = pub - g
        exact = pub == cut15(g)
        # published = g cut toward zero to 15 significant digits: 0 <= |g| - |pub| < one unit
        # of the 15th digit (a small float slack covers 17-digit values stored in the workbook)
        ok = exact or (g == pub) or (0 <= abs(g) - abs(pub) < unit15(g) * 1.0000001 and abs(d) < 1e-13)
        n_cells += 1
        n_ok += ok
        n_cut += exact or (g == pub)
        if not (exact or g == pub):
            not_cut.append(f"{r['SampleID']} {name}")
        if not ok:
            failures.append((r["SampleID"], name))
        rec[f"{name}_published"], rec[f"{name}_generated"], rec[f"{name}_diff"] = r[name], repr(g), diff_text(d)
    out.append(rec)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

n_num = N_ROWS * (N_FEATURES + 1)
for fl in failures[:10]:
    print("MISMATCH", fl)
print(f"indicator columns I1-S7: {N_ROWS} rows x {N_FEATURES} columns = {N_ROWS * N_FEATURES} cells")
clipped = [gen_id[i] for i in range(N_ROWS) if 0.7 + 0.1 * draws[i, N_FEATURES] > 1.0]
print(f"QualityScore: {N_ROWS} cells ({len(clipped)} clipped at 1.0: {', '.join(clipped)})")
print(f"SampleID and Split: {2 * N_ROWS} text cells")
print(f"numeric cells equal to the generated value cut to 15 significant digits: {n_cut} of {n_num}")
print("   the others (equal to within one unit of the 15th digit, stored with 17 digits): " + ", ".join(not_cut))
print(f"\n{n_ok} of {n_cells} published cells reproduced "
      f"({n_num} numeric cells at 15 significant digits, {n_text} text cells).")
sys.exit(0 if n_ok == n_cells else 1)
