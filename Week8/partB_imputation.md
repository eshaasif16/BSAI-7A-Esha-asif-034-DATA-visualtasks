# Part B: the missingness mechanism and the imputation, priced

All numbers are from `partB_stats.py` on `clean/screening_panel.csv` (9,000 patients; blanks and codes both count as missing for `hba1c_pct`). Seed 8 wherever anything is random.

## 1. Is the table right?

`partB_stats.csv` has all 31 numeric panel columns with a `role` (core / derived / instrument / income) and a `rule_quote` (the |skew| > 1 rule) next to `quote_here` (what I would actually write) and a `why` sentence for each. Under the rule 7 of the 25 usable columns are `median + IQR`: trig_mgdl, alt_u, ast_u, tsh_miu, crp_mgl, ferritin_ngml, income_household_pkr. Five most skewed: `crp_mgl` 3.36, `income_household_pkr` 2.83, `ferritin_ngml` 2.23, `alt_u` 1.56, `tsh_miu` 1.55.

**Where the rule and I disagree** (this is the part that is a judgement, not arithmetic):

- `hba1c_pct`: rule says mean + sd; I say **neither: the file's mean is biased**. skew -0.02 says quote mean + sd, but the mean of the rows that have a value (6.650) is 0.17 above the audited 6.48 because patients with low glucose were not tested. No average of the observed rows is the drive's average; quote the glucose-adjusted 6.485 (see partB_imputation.md).
- `wbc_k`: rule says mean + sd; I say **mean + sd, median beside it**. skew +0.79 is under the +-1 line, but excess kurtosis 1.13 and a mean 0.22 above the median say the tail is already pulling; report both.
- `creatinine_mgdl`: rule says mean + sd; I say **mean + sd, median beside it**. skew +0.63, under the line; a creatinine reference range is quoted against a median in practice, so print both.
- `ast_u`: rule says median + IQR; I say **median + IQR (rule), barely**. skew +1.21 trips the rule, yet mean 26.2 and median 24.4 are 0.17 sd apart: either is honest here; I follow the rule so the table does not need an exception.
- `age_years`: rule says mean + sd; I say **mean + sd**. skew +0.20, so the rule says mean; but the mode is 18, the lower limit of the drive (4.3% of rows sit exactly on it). The distribution is truncated, not a bell.
- `glucose_mgdl`: rule says mean + sd; I say **mean + sd**. skew +0.18; the mode 55.0 is an instrument floor artefact, not the typical value.

## 2. The missingness mechanism

`edalib.missingness_report()` gives each column its largest standardised difference `d` against any other numeric column. That number needs a yardstick: with 30 candidate columns, the best of 30 will always look a little different, and more so when there are few blanks. So I scattered the *same number* of blanks at random 200 times (seed 8) and took the 95th percentile of the best `d` that chance produced (`chance_95pct_d`). A column counts as 'not at random' only if its real `d` is more than 1.25x that.

| column | blanks | % | depends most on | d | chance (95%) | verdict |
|---|---|---|---|---|---|---|
| `hba1c_pct` | 2,555 | 28.39 | `glucose_mgdl` | -0.884 | 0.072 | NOT at random |
| `activity_score` | 430 | 4.78 | `crp_mgl` | +0.122 | 0.151 | consistent with random |
| `bmi` | 253 | 2.81 | `hdl_mgdl` | +0.238 | 0.207 | consistent with random |
| `albumin_gdl` | 150 | 1.67 | `creatinine_mgdl` | -0.221 | 0.243 | consistent with random |
| `vitd_ngml` | 110 | 1.22 | `hb_gdl` | -0.219 | 0.287 | consistent with random |
| `ferritin_ngml` | 70 | 0.78 | `chol_total_mgdl` | +0.256 | 0.399 | consistent with random |
| `age_years` | 57 | 0.63 | `crp_mgl` | +0.306 | 0.406 | consistent with random |
| `sbp_mmhg` | 12 | 0.13 | `` | +0.000 | 0.000 | consistent with random |
| `hdl_mgdl` | 1 | 0.01 | `` | +0.000 | 0.000 | consistent with random |

**`hba1c_pct` is the one that is clearly not at random**: `d = -0.88` on `glucose_mgdl` against a chance level of 0.07. On the file as filed (9,300 rows, blank cells only) the share of untested patients falls with fasting glucose: under 100 46.4%; 100 - 125 12.6%; 126 and over 3.1%. The patients with no HbA1c have a mean glucose of 88.7 against 109.9 for those with one, which is exactly what 'the clinic ordered the test when glucose gave it a reason' looks like. (My bands differ from the brief's published counts by up to 20 rows of 9,300 and show the same shape; I did not chase the residual.) The 265 `-1` codes belong to patients with mean glucose 104.1, i.e. in between: a failed or cancelled test, not a deliberate non-order, and still unusable.

**What that implies, in one line:** because the blanks depend on glucose, which is observed for everybody, the mechanism is *missing at random given glucose* (not MCAR); that is why a model that uses glucose can repair the bias and a model that ignores it cannot. If the clinic had also looked at the HbA1c value itself it would be MNAR and nothing in this file could repair it; the audit figure below is the only evidence against that.

The other columns: `activity_score` d +0.12 vs chance 0.15 (consistent with random); `bmi` d +0.24 vs chance 0.21 (consistent with random); `albumin_gdl` d -0.22 vs chance 0.24 (consistent with random); `vitd_ngml` d -0.22 vs chance 0.29 (consistent with random); `ferritin_ngml` d +0.26 vs chance 0.40 (consistent with random); `age_years` d +0.31 vs chance 0.41 (consistent with random); `sbp_mmhg` d +0.00 vs chance 0.00 (consistent with random); `hdl_mgdl` d +0.00 vs chance 0.00 (consistent with random). Their blank counts are small (0.1% to 4.8%), so even a 'not at random' flag moves a mean by far less than the HbA1c problem does; I treat them as random and fill them with the median only where a later step needs a complete matrix (Tasks D and E, inside the training fold there).

`insurance` (the text `N/A`, 320 cells): chi-square p-values against seven categorical columns are urban_rural 0.72, cohort 0.19, sex 0.13, age_band 0.35, smoking 0.21, diet_quality 0.26, district_code 0.12. The smallest is 0.12 over 7 tests, above a Bonferroni line of 0.0071, so there is no evidence that `N/A` depends on anything I can see. It is left missing, never turned into a fourth insurance type.

## 3. The imputation, priced

`hba1c_pct`, 9,000 patients, 2,555 unusable (blank or `-1`), correlation with `glucose_mgdl`:

| strategy | rows used | mean | sd | r with glucose | sd vs complete | r vs complete |
|---|---|---|---|---|---|---|
| complete-case | 6,445 | 6.650 | 0.796 | +0.9085 | 1.000 | 1.000 |
| mean | 9,000 | 6.650 | 0.674 | +0.7576 | 0.846 | 0.834 |
| median | 9,000 | 6.653 | 0.674 | +0.7552 | 0.846 | 0.831 |
| regression | 9,000 | 6.485 | 0.786 | +0.9337 | 0.987 | 1.028 |
| regression + noise | 9,000 | 6.487 | 0.804 | +0.9115 | 1.010 | 1.003 |
| **Ministry audit** | | **6.48** | **0.81** | | | |

- **Mean- and median-filling do not fix the bias and do damage.** They put the biased 6.65 into 2,555 rows, so the mean stays at 6.650/6.653 (0.17 above the audit), and the sd falls from 0.796 to 0.674 (15% of the spread, because 28% of the column is now one number). The correlation with glucose drops from +0.908 to +0.758: 17% of the relationship deleted by one line.
- **Regression on glucose** fits HbA1c = 3.43 + 0.0292 x glucose on the tested patients and applies it to the untested, whose mean glucose is only 90; their predicted mean HbA1c is 6.07, which drags the file's mean to **6.485** against the audited 6.48. Its sd (0.786) is still a bit short of 0.81, and its correlation (+0.934) is *higher* than the real one: the filled points lie exactly on the fitted line, so the relationship is artificially tight. That +0.934 is an artefact of how it was filled, not evidence.
- **Regression + noise** (same fit, plus a draw from the residuals, sd 0.333, seed 8) gives mean 6.487, sd 0.804 (audit 0.81) and r +0.911, i.e. back inside the honest range on all three. It is the closest of the five to the audit on spread and correlation without inflating either.

### The choice

**For describing the drive** (the mean quoted to the Ministry, the heatmap, the EDA figures): *regression on glucose* for the mean, because it is the only strategy that moves the mean toward the audit, and I use the **regression + noise** version wherever a spread or a correlation is read off the filled column. Mean/median filling is only used where the brief's reference numbers require it (Task D2's reference run), and every time it is labelled.
What I assumed, and what could be wrong: (1) that HbA1c is linear in glucose over the observed range, (2) that the untested patients follow the same line as the tested ones (they were *not* tested, so this is untestable inside the file; the Ministry's follow-up audit is the only external check, and it agrees to 0.005), (3) the noise is Gaussian with constant spread. I invent nothing about the tested patients; every filled value is a model output and is flagged as such by living only in the scripts, never in `clean/`.
**For prediction** (Task E): none of this is allowed to happen outside a cross-validation fold. The fill is a pipeline step (`SimpleImputer` inside `Pipeline`), fitted on the training rows only.

### Against the audit

The file's own mean of `hba1c_pct` is 6.650, **0.17 too high**, because the 2,555 untested patients are the healthier ones (mean glucose 90 vs 110). So the memo's 'the population is pre-diabetic on average' is the average of the *tested*; the glucose-adjusted mean is 6.49 (audit 6.48). Whether 6.48 is 'pre-diabetic' depends on the cut-off the Ministry uses (the conventional pre-diabetes band starts at 5.7%), which is a statement about the cut-off, not about this correction.
