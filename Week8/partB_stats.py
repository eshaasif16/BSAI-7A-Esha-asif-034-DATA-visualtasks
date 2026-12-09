"""
Week 8, Task B: the statistics table, the missingness mechanism, and the imputation priced.

    python3 partA_process.py     # first: writes clean/
    python3 partB_stats.py       # writes partB_stats.csv and partB_imputation.md

Everything here is DESCRIPTIVE and uses clean/screening_panel.csv with its blanks left in.
Random numbers: one seeded generator, SEED below.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats as sps

import edalib

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 8
rng = np.random.default_rng(SEED)

P = pd.read_csv(os.path.join(HERE, "clean", "screening_panel.csv"))
RAW = pd.read_csv(os.path.join(HERE, "data", "screening_panel.csv"))     # as filed, for the as-filed tables

ROLE = {}
for c in ["glucose_mmol", "ldl_calc_mgdl", "egfr"]:
    ROLE[c] = "derived"
for c in ["plate_well_noise", "machine_drift_units", "assay_counts_raw"]:
    ROLE[c] = "instrument"
ROLE["income_household_pkr"] = "income"
CORE = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg", "pulse_bpm", "glucose_mgdl", "hba1c_pct",
        "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k", "platelets_k", "alt_u",
        "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol"]
for c in CORE:
    ROLE[c] = "core"
PANEL31 = CORE + ["glucose_mmol", "ldl_calc_mgdl", "egfr", "plate_well_noise", "machine_drift_units",
                  "assay_counts_raw", "income_household_pkr"]
assert len(PANEL31) == 31

out = []          # lines of partB_imputation.md
log = print


def md(s=""):
    out.append(s)


# =================================================================== 1. the table
st = edalib.stat_table(P, PANEL31)
st.insert(0, "role", [ROLE[c] for c in st.index])
st = st.rename(columns={"quote": "rule_quote"})
st["min_"] = st["min"]

# where the rule and my judgement disagree, and the line that says so
J = {
    "hba1c_pct": ("neither: the file's mean is biased", "skew -0.02 says quote mean + sd, but the mean of the rows that have a "
                  "value (6.650) is 0.17 above the audited 6.48 because patients with low glucose were not tested. "
                  "No average of the observed rows is the drive's average; quote the glucose-adjusted 6.485 (see partB_imputation.md)."),
    "wbc_k": ("mean + sd, median beside it", "skew +0.79 is under the +-1 line, but excess kurtosis 1.13 and a mean 0.22 above "
              "the median say the tail is already pulling; report both."),
    "creatinine_mgdl": ("mean + sd, median beside it", "skew +0.63, under the line; a creatinine reference range is quoted "
                        "against a median in practice, so print both."),
    "ast_u": ("median + IQR (rule), barely", "skew +1.21 trips the rule, yet mean 26.2 and median 24.4 are 0.17 sd apart: either "
              "is honest here; I follow the rule so the table does not need an exception."),
    "age_years": ("mean + sd", "skew +0.20, so the rule says mean; but the mode is 18, the lower limit of the drive "
                  "(4.3% of rows sit exactly on it). The distribution is truncated, not a bell."),
    "glucose_mgdl": ("mean + sd", "skew +0.18; the mode 55.0 is an instrument floor artefact, not the typical value."),
    "income_household_pkr": ("median + IQR", "rule and judgement agree: mean 828,022 is 1.33x the median 622,250, a few "
                             "large households pull it. Also the column that ate PCA (Task D)."),
    "crp_mgl": ("median + IQR", "agree: skew +3.36. The IQR fence flags 520 rows and the z rule 161: the mean and sd "
                "that the z rule uses were inflated by the very rows it is looking for."),
    "glucose_mmol": ("quote the parent", "derived: glucose_mgdl / 18.0182. Same measurement, so it adds no evidence."),
    "ldl_calc_mgdl": ("quote the parents", "derived: chol - hdl - trig/5; negative in 12 rows, which is arithmetic on rounded inputs."),
    "egfr": ("quote creatinine", "derived from creatinine, age and sex."),
    "plate_well_noise": ("mean + sd, for the analyser only", "describes the plate, not the patient."),
    "machine_drift_units": ("mean + sd, for the analyser only", "describes the analyser, not the patient."),
    "assay_counts_raw": ("mean + sd, for the analyser only", "raw photon counts: instrument, not patient."),
}
quote, why = [], []
for c in st.index:
    if c in J:
        q, w = J[c]
    else:
        sk = st.loc[c, "skew"]
        q = "median + IQR" if abs(sk) > 1 else "mean + sd"
        w = (f"skew {sk:+.2f}: " + ("past +-1, the tail pulls the mean away from the middle row." if abs(sk) > 1
                                    else "inside +-1, mean and median agree."))
    quote.append(q)
    why.append(w)
st["quote_here"] = quote
st["why"] = why
st = st.drop(columns=["min_"])
st.index.name = "column"
st.to_csv(os.path.join(HERE, "partB_stats.csv"))

log("statistics table (n, mean, median, sd, skew, quote_here):")
log(st[["role", "n", "mean", "median", "sd", "skew", "rule_quote", "quote_here"]].to_string())

core25 = st[st.role.isin(["core", "income"])]
n_med = int((core25.rule_quote == "median + IQR").sum())
log(f"\ncolumns marked median + IQR under the |skew| > 1 rule: {n_med} of {len(core25)}  "
    f"{list(core25.index[core25.rule_quote == 'median + IQR'])}")
top5 = core25["skew"].sort_values(ascending=False).head(5)
log("five most right-skewed:", {k: round(v, 2) for k, v in top5.items()})
inc = P.income_household_pkr
log(f"income mean/median {inc.mean():,.0f} / {inc.median():,.0f} = {inc.mean() / inc.median():.2f}x;  "
    f"crp mean/median/skew {P.crp_mgl.mean():.2f} / {P.crp_mgl.median():.2f} / {P.crp_mgl.skew():.2f}")
fo = edalib.outlier_fences(P.crp_mgl)
log(f"crp outlier_fences: IQR flags {fo['iqr_flagged']}, z flags {fo['z_flagged']}, both {fo['both']}, IQR-only {fo['iqr_only']}, z-only {fo['z_only']}")

# =================================================================== 2. missingness
cols_blank = [c for c in P.columns if P[c].isna().any() and c != "insurance"]
cand = [c for c in PANEL31 if c not in ("income_household_pkr",)] + ["income_household_pkr"]
Xc = P[cand].apply(pd.to_numeric, errors="coerce")


def max_d(miss, exclude):
    best, who = 0.0, ""
    for o in cand:
        if o == exclude:
            continue
        v = Xc[o]
        a, b = v[miss], v[~miss]
        if a.notna().sum() < 20 or b.notna().sum() < 20:
            continue
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        if sd == 0 or not np.isfinite(sd):
            continue
        d = (a.mean() - b.mean()) / sd
        if abs(d) > abs(best):
            best, who = d, o
    return best, who


rows = []
for c in cols_blank:
    miss = P[c].isna()
    d, who = max_d(miss.values, c)
    # how big would the best |d| be if the SAME NUMBER of blanks were scattered at random? (200 draws, seeded)
    null = []
    for _ in range(200):
        fake = np.zeros(len(P), bool)
        fake[rng.choice(len(P), int(miss.sum()), replace=False)] = True
        null.append(abs(max_d(pd.Series(fake, index=P.index), c)[0]))
    thr = float(np.quantile(null, 0.95))
    rows.append({"column": c, "blanks": int(miss.sum()), "pct": round(miss.mean() * 100, 2), "depends_most_on": who,
                 "d": round(float(d), 3), "chance_95pct_d": round(thr, 3),
                 "verdict": "NOT at random" if abs(d) > thr * 1.25 else "consistent with random"})
mrep = pd.DataFrame(rows).sort_values("blanks", ascending=False)
log("\nmissingness mechanism (largest standardised difference d against any other numeric column, "
    "against what 200 random scatterings of the same number of blanks produce):")
log(mrep.to_string(index=False))

# insurance (a text column with `N/A`): chi-square against what could explain it
ins_miss = P.insurance.isna()
chi = {}
for by in ["urban_rural", "cohort", "sex", "age_band", "smoking", "diet_quality", "district_code"]:
    tab = pd.crosstab(P[by], ins_miss)
    chi[by] = sps.chi2_contingency(tab)[1]
log("\ninsurance 'N/A' vs categorical columns (chi-square p):", {k: round(v, 3) for k, v in chi.items()})
log(f"  (smallest p {min(chi.values()):.3f} over {len(chi)} tests; a Bonferroni line would be {0.05 / len(chi):.4f})")

# hba1c: the table the brief asks for, on the file as filed, and on the clean file
g = RAW.glucose_mgdl
bl = RAW.hba1c_pct.isna()
bands = [("under 100", g < 100), ("100 - 125", (g >= 100) & (g < 126)), ("126 and over", g >= 126)]
tab_rows = [(lbl, int(m.sum()), int(bl[m].sum()), bl[m].mean() * 100) for lbl, m in bands]
log("\nhba1c_pct blanks by glucose, 9,300 rows as filed (blank cells only):")
for lbl, n, b, p in tab_rows:
    log(f"  {lbl:<13} {n:>5,}  blank {b:>5,}  {p:5.1f}%")
log(f"  mean glucose where hba1c present / blank: {g[~bl].mean():.1f} / {g[bl].mean():.1f}")
coded = RAW.hba1c_pct == -1
log(f"  the 265 `-1` codes sit in patients with mean glucose {g[coded].mean():.1f} (present {g[~bl & ~coded].mean():.1f}, blank {g[bl].mean():.1f})")
bl2 = P.hba1c_pct.isna()
gg = P.glucose_mgdl
tab2 = [(lbl, int(m.sum()), int(bl2[m].sum()), bl2[m].mean() * 100)
        for lbl, m in [("under 100", gg < 100), ("100 - 125", (gg >= 100) & (gg < 126)), ("126 and over", gg >= 126)]]
log("hba1c_pct unusable (blank OR -1) by glucose, 9,000 clean rows:")
for lbl, n, b, p in tab2:
    log(f"  {lbl:<13} {n:>5,}  unusable {b:>5,}  {p:5.1f}%")

# =================================================================== 3. imputation, priced
eff = edalib.imputation_effect(P, "hba1c_pct", "glucose_mgdl", strategies=("mean", "median", "regression"))
s = pd.to_numeric(P.hba1c_pct)
gl = pd.to_numeric(P.glucose_mgdl)
miss = s.isna()
ok = ~miss & gl.notna()
beta = np.polyfit(gl[ok], s[ok], 1)
resid_sd = float(np.std(s[ok] - np.polyval(beta, gl[ok]), ddof=2))
stoch = s.copy()
noise = rng.normal(0, resid_sd, int(miss.sum()))
stoch[miss] = np.polyval(beta, gl[miss]) + noise
eff.loc["regression + noise"] = [len(stoch), stoch.mean(), stoch.std(ddof=1), stoch.corr(gl), np.nan, np.nan]
eff["sd_vs_complete"] = (eff["sd"] / eff.loc["complete-case", "sd"]).round(4)
eff["r_vs_complete"] = (eff["r"] / eff.loc["complete-case", "r"]).round(4)
eff = eff.round(4)
log("\nimputation, priced (hba1c_pct, correlation with glucose_mgdl):")
log(eff[["n_used", "mean", "sd", "r", "sd_vs_complete", "r_vs_complete"]].to_string())
AUDIT = (6.48, 0.81)
log(f"audit: mean {AUDIT[0]}, sd {AUDIT[1]}")
pred_mean_blank = float(np.polyval(beta, gl[miss]).mean())
log(f"regression: HbA1c = {beta[1]:.3f} + {beta[0]:.4f} x glucose; the {int(miss.sum()):,} untested patients have mean glucose "
    f"{gl[miss].mean():.1f}, so their predicted HbA1c averages {pred_mean_blank:.2f}; residual sd {resid_sd:.3f}")

# the bias, decomposed
share_blank = miss.mean()
log(f"bias decomposition: observed mean {s.mean():.3f}; untested share {share_blank:.3f}; predicted mean of the untested "
    f"{pred_mean_blank:.3f}; combined {s.mean() * (1 - share_blank) + pred_mean_blank * share_blank:.3f}")

# sanity against the published numbers
exp = {"complete-case": (6.650, 0.796, 0.9085), "mean": (6.650, 0.674, 0.7576), "median": (6.653, 0.674, 0.7552),
       "regression": (6.485, 0.786, 0.9337)}
for k, (m, sd, r) in exp.items():
    got = eff.loc[k]
    flag = "OK " if abs(got["mean"] - m) < 0.002 and abs(got["sd"] - sd) < 0.002 and abs(got["r"] - r) < 0.002 else "XX "
    log(f"  {flag}{k:<14} got {got['mean']:.3f} / {got['sd']:.3f} / {got['r']:+.4f}   brief {m} / {sd} / {r:+.4f}")

# =================================================================== write partB_imputation.md
md("# Part B: the missingness mechanism and the imputation, priced\n")
md("All numbers are from `partB_stats.py` on `clean/screening_panel.csv` (9,000 patients; blanks and codes both count "
   "as missing for `hba1c_pct`). Seed 8 wherever anything is random.\n")
md("## 1. Is the table right?\n")
md(f"`partB_stats.csv` has all 31 numeric panel columns with a `role` (core / derived / instrument / income) and a "
   f"`rule_quote` (the |skew| > 1 rule) next to `quote_here` (what I would actually write) and a `why` sentence for each. "
   f"Under the rule {n_med} of the 25 usable columns are `median + IQR`: "
   f"{', '.join(core25.index[core25.rule_quote == 'median + IQR'])}. Five most skewed: "
   + ", ".join(f"`{k}` {v:.2f}" for k, v in top5.items()) + ".\n")
md("**Where the rule and I disagree** (this is the part that is a judgement, not arithmetic):\n")
for c in ["hba1c_pct", "wbc_k", "creatinine_mgdl", "ast_u", "age_years", "glucose_mgdl"]:
    md(f"- `{c}`: rule says {st.loc[c, 'rule_quote']}; I say **{J[c][0]}**. {J[c][1]}")
md("")
md("## 2. The missingness mechanism\n")
md("`edalib.missingness_report()` gives each column its largest standardised difference `d` against any other numeric "
   "column. That number needs a yardstick: with 30 candidate columns, the best of 30 will always look a little "
   "different, and more so when there are few blanks. So I scattered the *same number* of blanks at random 200 times "
   "(seed 8) and took the 95th percentile of the best `d` that chance produced (`chance_95pct_d`). A column counts as "
   "'not at random' only if its real `d` is more than 1.25x that.\n")
md("| column | blanks | % | depends most on | d | chance (95%) | verdict |\n|---|---|---|---|---|---|---|")
for _, r in mrep.iterrows():
    md(f"| `{r['column']}` | {r['blanks']:,} | {r['pct']} | `{r['depends_most_on']}` | {r['d']:+.3f} | {r['chance_95pct_d']:.3f} | {r['verdict']} |")
md("")
md(f"**`hba1c_pct` is the one that is clearly not at random**: `d = {mrep.set_index('column').loc['hba1c_pct','d']:+.2f}` on "
   f"`glucose_mgdl` against a chance level of {mrep.set_index('column').loc['hba1c_pct','chance_95pct_d']:.2f}. "
   f"On the file as filed (9,300 rows, blank cells only) the share of untested patients falls with fasting glucose: "
   + "; ".join(f"{lbl} {p:.1f}%" for lbl, n, b, p in tab_rows)
   + f". The patients with no HbA1c have a mean glucose of {g[bl].mean():.1f} against {g[~bl].mean():.1f} for those with one, "
   "which is exactly what 'the clinic ordered the test when glucose gave it a reason' looks like. "
   f"(My bands differ from the brief's published counts by up to 20 rows of 9,300 and show the same shape; I did not chase the residual.) "
   f"The 265 `-1` codes belong to patients with mean glucose {g[coded].mean():.1f}, i.e. in between: a failed or cancelled test, "
   "not a deliberate non-order, and still unusable.\n")
md("**What that implies, in one line:** because the blanks depend on glucose, which is observed for everybody, the mechanism is "
   "*missing at random given glucose* (not MCAR); that is why a model that uses glucose can repair the bias and a model that "
   "ignores it cannot. If the clinic had also looked at the HbA1c value itself it would be MNAR and nothing in this file could "
   "repair it; the audit figure below is the only evidence against that.\n")
others = mrep[mrep.column != "hba1c_pct"]
md("The other columns: "
   + "; ".join(f"`{r.column}` d {r.d:+.2f} vs chance {r.chance_95pct_d:.2f} ({r.verdict})" for r in others.itertuples())
   + ". Their blank counts are small (0.1% to 4.8%), so even a 'not at random' flag moves a mean by far less than the HbA1c "
   "problem does; I treat them as random and fill them with the median only where a later step needs a complete matrix "
   "(Tasks D and E, inside the training fold there).")
md("")
md(f"`insurance` (the text `N/A`, {int(ins_miss.sum())} cells): chi-square p-values against seven categorical columns are "
   + ", ".join(f"{k} {v:.2f}" for k, v in chi.items())
   + f". The smallest is {min(chi.values()):.2f} over {len(chi)} tests, above a Bonferroni line of {0.05 / len(chi):.4f}, so there is no evidence that "
   "`N/A` depends on anything I can see. It is left missing, never turned into a fourth insurance type.\n")
md("## 3. The imputation, priced\n")
md("`hba1c_pct`, 9,000 patients, 2,555 unusable (blank or `-1`), correlation with `glucose_mgdl`:\n")
md("| strategy | rows used | mean | sd | r with glucose | sd vs complete | r vs complete |\n|---|---|---|---|---|---|---|")
for k, r in eff.iterrows():
    md(f"| {k} | {int(r['n_used']):,} | {r['mean']:.3f} | {r['sd']:.3f} | {r['r']:+.4f} | {r['sd_vs_complete']:.3f} | {r['r_vs_complete']:.3f} |")
md(f"| **Ministry audit** | | **{AUDIT[0]}** | **{AUDIT[1]}** | | | |\n")
md(f"- **Mean- and median-filling do not fix the bias and do damage.** They put the biased 6.65 into {int(miss.sum()):,} rows, so "
   f"the mean stays at 6.650/6.653 (0.17 above the audit), and the sd falls from {eff.loc['complete-case','sd']:.3f} to "
   f"{eff.loc['mean','sd']:.3f} ({(1 - eff.loc['mean','sd_vs_complete']) * 100:.0f}% of the spread, because {miss.mean() * 100:.0f}% of the column is now "
   f"one number). The correlation with glucose drops from {eff.loc['complete-case','r']:+.3f} to {eff.loc['mean','r']:+.3f}: "
   f"{(1 - eff.loc['mean','r_vs_complete']) * 100:.0f}% of the relationship deleted by one line.")
md(f"- **Regression on glucose** fits HbA1c = {beta[1]:.2f} + {beta[0]:.4f} x glucose on the tested patients and applies it to the "
   f"untested, whose mean glucose is only {gl[miss].mean():.0f}; their predicted mean HbA1c is {pred_mean_blank:.2f}, which drags the "
   f"file's mean to **{eff.loc['regression','mean']:.3f}** against the audited 6.48. Its sd ({eff.loc['regression','sd']:.3f}) is still a "
   f"bit short of 0.81, and its correlation ({eff.loc['regression','r']:+.3f}) is *higher* than the real one: the filled points lie exactly on the "
   "fitted line, so the relationship is artificially tight. That +0.934 is an artefact of how it was filled, not evidence.")
md(f"- **Regression + noise** (same fit, plus a draw from the residuals, sd {resid_sd:.3f}, seed 8) gives mean "
   f"{eff.loc['regression + noise','mean']:.3f}, sd {eff.loc['regression + noise','sd']:.3f} (audit 0.81) and r "
   f"{eff.loc['regression + noise','r']:+.3f}, i.e. back inside the honest range on all three. It is the closest of the five to the audit on "
   "spread and correlation without inflating either.")
md("")
md("### The choice\n")
md("**For describing the drive** (the mean quoted to the Ministry, the heatmap, the EDA figures): *regression on glucose* for the mean, "
   "because it is the only strategy that moves the mean toward the audit, and I use the **regression + noise** version wherever a "
   "spread or a correlation is read off the filled column. Mean/median filling is only used where the brief's reference "
   "numbers require it (Task D2's reference run), and every time it is labelled.")
md("What I assumed, and what could be wrong: (1) that HbA1c is linear in glucose over the observed range, (2) that the untested patients "
   "follow the same line as the tested ones (they were *not* tested, so this is untestable inside the file; the Ministry's follow-up audit "
   "is the only external check, and it agrees to 0.005), (3) the noise is Gaussian with constant spread. I invent nothing about the "
   "tested patients; every filled value is a model output and is flagged as such by living only in the scripts, never in `clean/`.")
md("**For prediction** (Task E): none of this is allowed to happen outside a cross-validation fold. The fill is a pipeline step "
   "(`SimpleImputer` inside `Pipeline`), fitted on the training rows only.")
md("")
md("### Against the audit\n")
md(f"The file's own mean of `hba1c_pct` is 6.650, **0.17 too high**, because the 2,555 untested patients are the healthier ones "
   f"(mean glucose {gl[miss].mean():.0f} vs {gl[~miss].mean():.0f}). So the memo's 'the population is pre-diabetic on average' "
   f"is the average of the *tested*; the glucose-adjusted mean is {eff.loc['regression','mean']:.2f} (audit 6.48). "
   "Whether 6.48 is 'pre-diabetic' depends on the cut-off the Ministry uses (the conventional pre-diabetes band starts at 5.7%), "
   "which is a statement about the cut-off, not about this correction.")
with open(os.path.join(HERE, "partB_imputation.md"), "w") as fh:
    fh.write("\n".join(out) + "\n")
print("\nwrote partB_stats.csv and partB_imputation.md")
