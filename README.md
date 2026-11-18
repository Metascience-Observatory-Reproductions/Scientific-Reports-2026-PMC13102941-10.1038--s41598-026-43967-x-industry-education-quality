# Reproducing data in "A BP neural network model for intelligent quality monitoring of industry-education integration and talent cultivation" with a random number generator

**Summary**

- All **16,692 cells** of the paper's Supplementary Dataset (642 samples) are reproduced: 14,766 indicator values, 642 `QualityScore` values, and the 1,284 `SampleID` and `Split` labels.
- The recipe is one call of NumPy's legacy generator, `np.random.seed(42); np.random.randn(642, 24)`. Each row takes 24 consecutive draws: 23 are the indicator columns as drawn, and the 24th gives `QualityScore` as `0.7 + 0.1 * draw`, capped at 1.
- The paper presents the 642 samples as "actual" university-enterprise projects. It does not say that any values were simulated.
- In the workbook, `QualityScore` is unrelated to the 23 indicators it is supposed to be predicted from. A linear model on the workbook's own split reaches R² of -0.09 on the validation rows, against 0.947 for the paper's network.

## Paper

Yi Chen and Jing Shi. "A BP neural network model for intelligent quality monitoring of industry-education integration and talent cultivation." *Scientific Reports* 2026; 16: 13175, published 11 March 2026. [doi:10.1038/s41598-026-43967-x](https://doi.org/10.1038/s41598-026-43967-x) · [Europe PMC](https://europepmc.org/article/PMC/PMC13102941).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The Supplementary Information lists "Supplementary Material 1" to "Supplementary Material 4" without descriptions. Material 4 (`41598_2026_43967_MOESM4_ESM.xlsx`, sheet `Supplementary_Dataset`) has 642 rows and 26 columns: `SampleID`, `Split`, the indicators `I1`-`I3`, `T1`-`T4`, `C1`-`C4`, `E1`-`E5`, `S1`-`S7`, and `QualityScore`. `supplementary_dataset.csv` is a transcription of it.

What the paper says about its data (Methods, "Datasets collection"):

- "A total of 642 valid project cycle samples is collected and organized, covering the time span from 2018 to 2023."
- Data come from a university's "industry-education integration project database", an enterprise feedback system and a graduate tracking survey.
- "Z-score standardization was performed on integer, continuous, and percentage indicators. Min-max normalization was applied to graded scoring indicators."

Data availability: "The datasets used and/or analyzed during the current study are available from the corresponding author Jing Shi on reasonable request via e-mail". It adds "The public data link is as follows: https://zenodo.org/records/18848367." The paper does not call the workbook simulated, synthetic or illustrative.

## Finding

```python
import numpy as np

N_ROWS = 642                                      # samples in the Supplementary Dataset
N_TRAIN = int(0.8 * N_ROWS)                       # 513
np.random.seed(42)
draws = np.random.randn(N_ROWS, 24)               # row i uses stream positions 24*i .. 24*i+23

# 23 indicator columns, as drawn (draws 0-22 of each row)
I1, I2, I3 = draws[:, 0], draws[:, 1], draws[:, 2]
T1, T2, T3, T4 = draws[:, 3], draws[:, 4], draws[:, 5], draws[:, 6]
C1, C2, C3, C4 = draws[:, 7], draws[:, 8], draws[:, 9], draws[:, 10]
E1, E2, E3, E4, E5 = draws[:, 11], draws[:, 12], draws[:, 13], draws[:, 14], draws[:, 15]
S1, S2, S3, S4 = draws[:, 16], draws[:, 17], draws[:, 18], draws[:, 19]
S5, S6, S7 = draws[:, 20], draws[:, 21], draws[:, 22]

# QualityScore: the row's 24th draw, 0.7 + 0.1 * z, capped at 1
QualityScore = np.clip(0.7 + 0.1 * draws[:, 23], 0, 1)

# SampleID and Split labels
SampleID = [f"Sample_{i + 1:03d}" for i in range(N_ROWS)]
Split = ["Train"] * N_TRAIN + ["Validation"] * (N_ROWS - N_TRAIN)   # file order

print(SampleID[0], Split[0], I1[0], S7[0], QualityScore[0])
```

- **Indicators: 14,766 of 14,766 cells.** Every value in `I1`-`S7` is a standard-normal draw, including columns that Table 1 types as integer counts, percentages, graded scores or salaries in yuan.
- **QualityScore: 642 of 642 cells.** It is `0.7 + 0.1 * z` for the row's 24th draw. One row reaches the cap: Sample_301 would be 1.0118 and is published as 1.0, so the range is 0.42 to 1.
- **Labels: 1,284 of 1,284.** `SampleID` runs `Sample_001`-`Sample_642`; `Split` is `Train` for the first 513 rows and `Validation` for the last 129.
- **Stream positions.** The rows are consecutive blocks of one stream, positions 0 to 15,407, with no gap. The 24th draw of each row feeds `QualityScore`, so no draw is skipped.
- **Precision.** The workbook stores 15 significant digits, cut toward zero rather than rounded. Of 15,408 numeric cells, 15,404 equal the generated value cut that way; the other four (Sample_083 `T3`, Sample_171 `S7`, Sample_372 `S6`, Sample_491 `S5`) are stored with 17 digits and differ from it by less than one unit of the 15th digit.
- The paper does not say that the values were simulated.

Run `python replay.py` (NumPy only). It writes `compare.csv` and exits non-zero on any mismatch. Its last line is:

    16692 of 16692 published cells reproduced (15408 numeric cells at 15 significant digits, 1284 text cells).

## Published vs generated values

First rows, the capped row and the last row; six of the 23 indicators are shown, `compare.csv` has all of them. Values are shown to six decimals; `compare.csv` has the full digits.

<table>
<tr><th rowspan="2">SampleID</th><th colspan="2">I1</th><th colspan="2">I2</th><th colspan="2">T1</th><th colspan="2">E3</th><th colspan="2">S2</th><th colspan="2">S7</th><th colspan="2">QualityScore</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>Sample_001</td><td>0.496714</td><td>0.496714</td><td>-0.138264</td><td>-0.138264</td><td>1.523030</td><td>1.523030</td><td>-1.913280</td><td>-1.913280</td><td>0.314247</td><td>0.314247</td><td>0.067528</td><td>0.067528</td><td>0.557525</td><td>0.557525</td></tr>
<tr><td>Sample_002</td><td>-0.544383</td><td>-0.544383</td><td>0.110923</td><td>0.110923</td><td>0.375698</td><td>0.375698</td><td>-1.959670</td><td>-1.959670</td><td>0.171368</td><td>0.171368</td><td>-0.460639</td><td>-0.460639</td><td>0.805712</td><td>0.805712</td></tr>
<tr><td>Sample_003</td><td>0.343618</td><td>0.343618</td><td>-1.763040</td><td>-1.763040</td><td>-0.385082</td><td>-0.385082</td><td>-0.185659</td><td>-0.185659</td><td>1.356240</td><td>1.356240</td><td>0.361396</td><td>0.361396</td><td>0.853804</td><td>0.853804</td></tr>
<tr><td>Sample_301</td><td>0.139652</td><td>0.139652</td><td>0.065025</td><td>0.065025</td><td>-0.843854</td><td>-0.843854</td><td>-0.406974</td><td>-0.406974</td><td>1.555199</td><td>1.555199</td><td>-0.204130</td><td>-0.204130</td><td>1.000000</td><td>1.000000</td></tr>
<tr><td>Sample_642</td><td>0.888157</td><td>0.888157</td><td>0.876046</td><td>0.876046</td><td>0.795021</td><td>0.795021</td><td>-0.120272</td><td>-0.120272</td><td>0.753331</td><td>0.753331</td><td>-0.097190</td><td>-0.097190</td><td>0.701926</td><td>0.701926</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **The columns are not z-scored.** A z-scored column has mean 0 and SD 1 exactly. Here the column means run from -0.062 to +0.089 and the SDs from 0.954 to 1.045; 0 of 23 columns qualify. This matches draws from a standard normal, not standardised data.
2. **Values do not fit the indicator types in Table 1.**
   - The 7 integer-type columns contain no whole numbers (0.0%).
   - Of the 6 percentage-type columns, 49.4% of values lie between 0 and 100.
   - Of the 4 graded-score columns, 35.1% of values lie between 0 and 1, although the Methods say they were min-max scaled to that range.
   - 49.8% of all indicator values are negative, in every column, including the average salary of graduates (`S2`, yuan).
3. **Dimensions differ from the text.**
   - Table 1 lists 23 indicators, as the workbook has; the text and Table 4 say 26.
   - The paper excludes 17 of 642 samples to leave 625. The workbook has all 642, with no blank cell, although the paper reports a missing rate "of less than 3%".
   - The workbook has no column for the professional direction or cooperation type, so the eight subsets of Fig. 4 cannot be rebuilt from it.
4. **`QualityScore` is unrelated to the indicators.** Its correlations with the 23 indicators run from -0.072 to +0.093; 1 of 23 exceeds the 5% level, about what chance gives.
5. **The paper's validation results do not follow from this split.**
   - A least-squares fit on the 513 Train rows gives, on the 129 Validation rows, MSE 0.0105, MAE 0.0796, R² -0.089. Predicting the Train mean gives MSE 0.0099.
   - The paper reports, for the BPNN on the validation set, "MSE is 0.0114, MAE is 0.0816, and R² reaches 0.947", and R² = 0.891 for linear regression.
   - The MSE and MAE are about the size a no-skill predictor gets on this column. An R² of 0.947 with MSE 0.0114 implies a validation variance of 0.215; the workbook's is 0.0096.
   - This tests only a linear model, and only if the workbook is the data behind the paper's models.
6. **Split.** The split is 513/129 in file order (not shuffled). The paper states no split ratio.

## Not explained

- **Which data the paper's models used.** The workbook may not be the dataset behind the paper's tables and figures. The paper's "625 × 26" matrix differs from the workbook's 642 × 23 + 1.
- **The Zenodo record** (zenodo.org/records/18848367) was not downloaded, so it is not known whether it holds different data.
- **How the numbers entered the workbook.** The match shows equality with a generator's output, not how it arose. A generated placeholder file uploaded in place of the real data is one possible explanation.
- **Figures 2-6.** Whether the published figures are plotted from the workbook has not been checked.

## Open checks

- Compare the Zenodo record with the workbook.
- Check the PDF's Supplementary Information for a description of Material 4.
- The MSE, MAE and R² for LR, DTR, SVR and XGBR (Fig. 5) could be recomputed with scikit-learn on the workbook's split; only a linear model was run here.

## Technical notes

- The legacy `RandomState` `standard_normal` is a polar Box-Muller generator that yields draws in pairs. The rows of 24 draws use whole pairs, so the stream stays aligned and no `:odd` or `:wN` offset is needed.
- The detector's automatic replay kit (see "Generator details" below) lists 40 of the 642 rows (Sample_001-039 and Sample_123); `replay.py` covers all of them. Its first block (Sample_123) shows 0 of 24 reproduced at the printed precision, with 24 values only within the screen's fit tolerance. That block has a fitted scale of 1.0000089 and offset of 1.4e-05, because the screen put the 24th cell, `QualityScore`, into the same block: for that row the draw is 0.7774 and `0.7 + 0.1 * 0.7774 = 0.7777`, and 0.7778 is the value x with `x = 0.7 + 0.1x`, so the cell looks like a 24th draw. With scale 1 and offset 0 on the 23 indicators, and `QualityScore` as above, the row is exact like every other.
- The screen's finding counts 14,763 indicator values in 642 blocks; `replay.py` reproduces all 14,766.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-11).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_123' | `np.random.seed(42)`, then `np.random.normal(1.3912148878919214e-05, 1.0000089307192757, 2952)` | — | 2928–2951 | 0 of 24 |
| F1B2 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_001' | `np.random.seed(42)`, then `np.random.normal(0, 1, 23)` | — | 0–22 | 23 of 23 |
| F1B3 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_002' | `np.random.seed(42)`, then `np.random.normal(0, 1, 47)` | — | 24–46 | 23 of 23 |
| F1B4 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_003' | `np.random.seed(42)`, then `np.random.normal(0, 1, 71)` | — | 48–70 | 23 of 23 |
| F1B5 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_004' | `np.random.seed(42)`, then `np.random.normal(0, 1, 95)` | — | 72–94 | 23 of 23 |
| F1B6 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_005' | `np.random.seed(42)`, then `np.random.normal(0, 1, 119)` | — | 96–118 | 23 of 23 |
| F1B7 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_006' | `np.random.seed(42)`, then `np.random.normal(0, 1, 143)` | — | 120–142 | 23 of 23 |
| F1B8 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_007' | `np.random.seed(42)`, then `np.random.normal(0, 1, 167)` | — | 144–166 | 23 of 23 |
| F1B9 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_008' | `np.random.seed(42)`, then `np.random.normal(0, 1, 191)` | — | 168–190 | 23 of 23 |
| F1B10 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_009' | `np.random.seed(42)`, then `np.random.normal(0, 1, 215)` | — | 192–214 | 23 of 23 |
| F1B11 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_010' | `np.random.seed(42)`, then `np.random.normal(0, 1, 239)` | — | 216–238 | 23 of 23 |
| F1B12 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_011' | `np.random.seed(42)`, then `np.random.normal(0, 1, 263)` | — | 240–262 | 23 of 23 |
| F1B13 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_012' | `np.random.seed(42)`, then `np.random.normal(0, 1, 287)` | — | 264–286 | 23 of 23 |
| F1B14 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_013' | `np.random.seed(42)`, then `np.random.normal(0, 1, 311)` | — | 288–310 | 23 of 23 |
| F1B15 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_014' | `np.random.seed(42)`, then `np.random.normal(0, 1, 335)` | — | 312–334 | 23 of 23 |
| F1B16 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_015' | `np.random.seed(42)`, then `np.random.normal(0, 1, 359)` | — | 336–358 | 23 of 23 |
| F1B17 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_016' | `np.random.seed(42)`, then `np.random.normal(0, 1, 383)` | — | 360–382 | 23 of 23 |
| F1B18 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_017' | `np.random.seed(42)`, then `np.random.normal(0, 1, 407)` | — | 384–406 | 23 of 23 |
| F1B19 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_018' | `np.random.seed(42)`, then `np.random.normal(0, 1, 431)` | — | 408–430 | 23 of 23 |
| F1B20 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_019' | `np.random.seed(42)`, then `np.random.normal(0, 1, 455)` | — | 432–454 | 23 of 23 |
| F1B21 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_020' | `np.random.seed(42)`, then `np.random.normal(0, 1, 479)` | — | 456–478 | 23 of 23 |
| F1B22 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_021' | `np.random.seed(42)`, then `np.random.normal(0, 1, 503)` | — | 480–502 | 23 of 23 |
| F1B23 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_022' | `np.random.seed(42)`, then `np.random.normal(0, 1, 527)` | — | 504–526 | 23 of 23 |
| F1B24 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_023' | `np.random.seed(42)`, then `np.random.normal(0, 1, 551)` | — | 528–550 | 23 of 23 |
| F1B25 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_024' | `np.random.seed(42)`, then `np.random.normal(0, 1, 575)` | — | 552–574 | 23 of 23 |
| F1B26 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_025' | `np.random.seed(42)`, then `np.random.normal(0, 1, 599)` | — | 576–598 | 23 of 23 |
| F1B27 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_026' | `np.random.seed(42)`, then `np.random.normal(0, 1, 623)` | — | 600–622 | 23 of 23 |
| F1B28 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_027' | `np.random.seed(42)`, then `np.random.normal(0, 1, 647)` | — | 624–646 | 23 of 23 |
| F1B29 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_028' | `np.random.seed(42)`, then `np.random.normal(0, 1, 671)` | — | 648–670 | 23 of 23 |
| F1B30 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_029' | `np.random.seed(42)`, then `np.random.normal(0, 1, 695)` | — | 672–694 | 23 of 23 |
| F1B31 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_030' | `np.random.seed(42)`, then `np.random.normal(0, 1, 719)` | — | 696–718 | 23 of 23 |
| F1B32 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_031' | `np.random.seed(42)`, then `np.random.normal(0, 1, 743)` | — | 720–742 | 23 of 23 |
| F1B33 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_032' | `np.random.seed(42)`, then `np.random.normal(0, 1, 767)` | — | 744–766 | 23 of 23 |
| F1B34 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_033' | `np.random.seed(42)`, then `np.random.normal(0, 1, 791)` | — | 768–790 | 23 of 23 |
| F1B35 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_034' | `np.random.seed(42)`, then `np.random.normal(0, 1, 815)` | — | 792–814 | 23 of 23 |
| F1B36 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_035' | `np.random.seed(42)`, then `np.random.normal(0, 1, 839)` | — | 816–838 | 23 of 23 |
| F1B37 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_036' | `np.random.seed(42)`, then `np.random.normal(0, 1, 863)` | — | 840–862 | 23 of 23 |
| F1B38 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_037' | `np.random.seed(42)`, then `np.random.normal(0, 1, 887)` | — | 864–886 | 23 of 23 |
| F1B39 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_038' | `np.random.seed(42)`, then `np.random.normal(0, 1, 911)` | — | 888–910 | 23 of 23 |
| F1B40 | 41598_2026_43967_MOESM4_ESM.xlsx [Supplementary_Dataset], row 'Sample_039' | `np.random.seed(42)`, then `np.random.normal(0, 1, 935)` | — | 912–934 | 23 of 23 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `supplementary_dataset.csv` | the workbook's sheet `Supplementary_Dataset`, transcribed |
| `replay.py` | regenerates all cells with NumPy, writes `compare.csv`, exits non-zero on any mismatch |
| `compare.csv` | published, generated and diff for every cell |
| `checks.py` | consistency checks that need no generator |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research was supported by Philosophy and Social Sciences Research Project of Education Department of Hubei Province (Grant No. 22Y173). The funders had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript. This work was supported by the Employment and Education Project of the Ministry of Education “Research and Practice on the Construction of Talent Training System for Human Resource Management Major in Application-Oriented Universities under the Background of Informatization” (No.20230108300). This research was also supported by Educational Teaching Reform Research Project of Hubei Polytechnic University (NO.2025B10)."
