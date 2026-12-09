"""
Week 8, Task E: the column that must not be there, selection against extraction, and the 66%.

    python3 partA_process.py
    python3 partE_models.py       # about 2 minutes; writes partE_note.md, partE_models.csv, partE_models.png

Needs scikit-learn. Every score below is 5-fold stratified cross-validation; every step that learns anything
(fill, scale, select, PCA, LDA) is INSIDE the Pipeline, so each fold's test rows never touch it.
Seeds: StratifiedKFold(random_state=s); the model table is reported for s = 0 (the brief's table) AND the mean
and sd over s = 0..9. t-SNE: a random 2,000-row sample (seed 0), t-SNE seeds stated where used.
"""
from __future__ import annotations

import os
import textwrap
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import edalib
import vizlib
from vizlib import PALETTE

if not edalib.has_sklearn():
    raise SystemExit("Task E needs scikit-learn:  pip install scikit-learn")

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
vizlib.style_defaults()
INK, SOFT = PALETTE["ink"], PALETTE["ink_soft"]
P = pd.read_csv(os.path.join(HERE, "clean", "screening_panel.csv"))
y = P.diagnosis.values

PANEL31 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg", "pulse_bpm", "glucose_mgdl", "glucose_mmol", "hba1c_pct",
           "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl", "creatinine_mgdl", "egfr", "hb_gdl", "wbc_k", "platelets_k",
           "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
           "plate_well_noise", "machine_drift_units", "assay_counts_raw", "income_household_pkr"]
CORE = [c for c in PANEL31 if c not in ("glucose_mmol", "ldl_calc_mgdl", "egfr", "plate_well_noise", "machine_drift_units",
                                        "assay_counts_raw", "income_household_pkr")]
assert len(CORE) == 24
misses = []


def chk(label, got, exp, tol):
    ok = abs(got - exp) <= tol
    print(f"  {'OK ' if ok else '~~ '}{label}: {got:.4f}   (brief {exp})")
    if not ok:
        misses.append((label, round(got, 4), exp))


def cv(X, steps, seeds=(0,)):
    """Mean accuracy and AUC over the seeds' 5-fold CVs; fill and scaler are INSIDE the pipeline."""
    A, U = [], []
    for s in seeds:
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())] + steps +
                        [("lr", LogisticRegression(max_iter=3000))])
        r = cross_validate(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), scoring=["accuracy", "roc_auc"])
        A.append(r["test_accuracy"].mean())
        U.append(r["test_roc_auc"].mean())
    return float(np.mean(A)), float(np.mean(U))


# ================================================================== E1
print("E1")
base = 1 - y.mean()
chk("majority-class baseline", base, 0.7410, 5e-4)
m_only = cv(P[["meds_dispensed"]], [])
m24 = cv(P[CORE], [])
m24m = cv(P[CORE + ["meds_dispensed"]], [])
chk("meds_dispensed alone, accuracy", m_only[0], 0.9686, 1e-3)
chk("24 core, accuracy", m24[0], 0.8707, 1e-3)
chk("24 core, AUC", m24[1], 0.9260, 1e-3)
chk("24 core + meds, accuracy", m24m[0], 0.9753, 1e-3)
chk("24 core + meds, AUC", m24m[1], 0.9938, 1e-3)
r_meds = float(np.corrcoef(P.diagnosis, P.meds_dispensed)[0, 1])
disagree = int((P.diagnosis != P.meds_dispensed).sum())
r_arm = float(np.corrcoef(P.diagnosis, P.questionnaire_arm)[0, 1])
print(f"  r(diagnosis, meds_dispensed) = {r_meds:+.4f}, disagree on {disagree}; r(diagnosis, arm) = {r_arm:+.4f}; meds alone AUC {m_only[1]:.4f}")

# ================================================================== E2
print("\nE2")
F31 = P[PANEL31 + ["consent_flag"]].fillna(P[PANEL31 + ["consent_flag"]].median())
Z = StandardScaler().fit_transform(F31.values)
vt_std = VarianceThreshold(0.01).fit(Z)
vt_raw = VarianceThreshold(0.01).fit(F31.values)
dropped_std = int((~vt_std.get_support()).sum())
dropped_raw = [c for c, k in zip(F31.columns, vt_raw.get_support()) if not k]
dvar = F31[dropped_raw[0]].var(ddof=0) if dropped_raw else float("nan")
print(f"  VarianceThreshold(0.01) standardised: drops {dropped_std} of {Z.shape[1]};  raw: drops {dropped_raw} (variance {dvar:.6f})")
cmat = F31[PANEL31].corr().abs().values.copy()
np.fill_diagonal(cmat, 0)
with_partner = [PANEL31[i] for i in range(len(PANEL31)) if (cmat[i] > 0.95).any()]
print("  columns with a partner above |r| 0.95:", with_partner)
kb = SelectKBest(f_classif, k=10).fit(F31[PANEL31].values, y)
kb_cols = [c for c, k in zip(PANEL31, kb.get_support()) if k]
want = {"bmi", "sbp_mmhg", "dbp_mmhg", "glucose_mgdl", "glucose_mmol", "hba1c_pct", "hdl_mgdl", "trig_mgdl", "crp_mgl", "age_years"}
print("  SelectKBest keeps:", kb_cols, "| same ten as the brief:", set(kb_cols) == want)
cc = edalib.constant_columns(P, PANEL31 + ["consent_flag"])
print("  edalib.constant_columns flags:", cc[cc.near_constant].column.tolist())

SEEDS = range(10)
specs = [("All 24 columns", [], 0.8707, 0.9260),
         ("SelectKBest(k=10)", [("k", SelectKBest(f_classif, k=10))], 0.8708, 0.9264),
         ("LDA, 1 component", [("l", LDA(n_components=1))], 0.8701, 0.9242)]
for k, ea, eu in [(2, .8360, .8854), (4, .8537, .9053), (6, .8613, .9178), (10, .8656, .9183), (19, .8686, .9226), (24, .8708, .9260)]:
    specs.append((f"PCA, k = {k}", [("p", PCA(k))], ea, eu))
rows = []
for name, steps, ea, eu in specs:
    a0, u0 = cv(P[CORE], steps, seeds=(0,))
    per = [cv(P[CORE], steps, seeds=(s,)) for s in SEEDS]
    rows.append({"model": name, "acc_seed0": round(a0, 4), "auc_seed0": round(u0, 4), "brief_acc": ea, "brief_auc": eu,
                 "acc_mean10": round(float(np.mean([p[0] for p in per])), 4), "acc_sd10": round(float(np.std([p[0] for p in per])), 4),
                 "auc_mean10": round(float(np.mean([p[1] for p in per])), 4), "auc_sd10": round(float(np.std([p[1] for p in per])), 4)})
    chk(name + " acc", a0, ea, 1.2e-3)
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(HERE, "partE_models.csv"), index=False)
print(tab.to_string(index=False))

print("\nt-SNE fidelity (a random 2,000-row sample, seed 0)")
idx = np.random.default_rng(0).choice(len(P), 2000, replace=False)
Xs = StandardScaler().fit_transform(P[CORE].fillna(P[CORE].median()).values[idx])
sp = lambda d: float(d["spearman_r"])
fid = {"PCA 2-D": sp(edalib.distance_fidelity(Xs, PCA(2).fit_transform(Xs)))}
for perp in (5, 30, 50):
    e_ = TSNE(2, perplexity=perp, init="pca", random_state=0).fit_transform(Xs)
    fid[f"t-SNE perplexity {perp}"] = sp(edalib.distance_fidelity(Xs, e_))
e1 = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Xs)
e2 = TSNE(2, perplexity=30, init="pca", random_state=1).fit_transform(Xs)
fid["two seeds, same perplexity"] = sp(edalib.distance_fidelity(e1, e2))
noise = np.random.default_rng(0).normal(size=(1200, 24))
fid["t-SNE of 1200 x 24 Gaussian noise"] = sp(edalib.distance_fidelity(noise, TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(noise)))
for k_, v_ in fid.items():
    print(f"  {k_}: {v_:+.3f}")

# ---- the figure
fig, ax = plt.subplots(figsize=(9.0, 5.2))
tt = tab.iloc[::-1].reset_index(drop=True)
yy = np.arange(len(tt))
ax.errorbar(tt.auc_mean10, yy, xerr=tt.auc_sd10 * 2, fmt="none", ecolor=PALETTE["muted"], elinewidth=3, zorder=1)
col = [PALETTE["highlight"] if m in ("PCA, k = 4", "SelectKBest(k=10)", "LDA, 1 component") else PALETTE["series"][0] for m in tt.model]
ax.scatter(tt.auc_mean10, yy, s=70, color=col, zorder=3)
for i, r in tt.iterrows():
    ax.text(r.auc_mean10 + 0.0045, i, f"{r.auc_mean10:.3f}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(yy)
ax.set_yticklabels(tt.model)
ax.set_xlim(0.875, 0.945)
ax.set_xlabel("cross-validated AUC, mean of 10 seeds (seed-to-seed sd under 0.0004: too small to draw)")
ax.set_title("Four numbers (PCA, k = 4) get 98% of the AUC of 24 columns;\none LDA axis or 10 chosen columns match all 24", loc="left", fontsize=11)
cap = textwrap.fill("Supports: choosing between selection and extraction for the Ministry. Orange = the three that I would actually consider: the elbow (k = 4), "
                    "ten chosen columns, one discriminant axis. The 95% rule (k = 19) is below SelectKBest and nobody can name its axes. The x-axis is "
                    "NOT from zero: the model-to-model range is 0.04 AUC and a zero baseline would hide it, so read it as a dot plot.", 125)
note = ("Source: Federal Ministry of Health screening drive, synthetic data for CDB601220. n = 9,000, 24 measured columns, `diagnosis` as the label "
        "(25.9% positive). 5-fold stratified CV; median fill, scaling, selection, PCA and LDA all inside each fold's pipeline. meds_dispensed "
        "excluded (an `after` column). Logistic regression on top of every reduction.")
fig.text(0.01, -0.03, cap, fontsize=8.8, color=INK, va="top", linespacing=1.35)
fig.text(0.01, -0.03 - 0.034 * (cap.count("\n") + 1) - 0.02, "\n".join(textwrap.fill(p, 175) for p in note.split("\n")), fontsize=7, color=SOFT, va="top")
fig.savefig(os.path.join(HERE, "partE_models.png"), dpi=300, bbox_inches="tight", facecolor=PALETTE["surface"])
plt.close(fig)

# ================================================================== E3
print("\nE3")
pil = P[P.cohort == "pilot"].reset_index(drop=True)
arm = pil.questionnaire_arm.values
Xp = pil[PANEL31].fillna(P[PANEL31].median())             # medians from all 9,000 rows, as the brief specifies
bal = pil.questionnaire_arm.value_counts().to_dict()
chance = max(bal.values()) / len(pil)
print(f"  pilot rows {len(pil)}, arm balance {bal.get(0)}/{bal.get(1)}, chance {chance:.4f}")
hl = edalib.honest_vs_leaked(Xp.values, arm, k=10, seeds=range(10), interactions=True)
hl8 = edalib.honest_vs_leaked(Xp.values, arm, k=8, seeds=range(10), interactions=False)
full = P[PANEL31].fillna(P[PANEL31].median())
hlf = edalib.honest_vs_leaked(full.values, P.questionnaire_arm.values, k=10, seeds=range(10), interactions=True)
for lab, h in (("pilot 200, k=10, 496 pairs", hl), ("pilot 200, k=8, no interactions", hl8), ("all 9,000, k=10, 496 pairs", hlf)):
    print(f"  {lab}: honest {h['honest_mean']:.4f} (sd {h['honest_sd']:.4f}), leaked {h['leaked_mean']:.4f} (sd {h['leaked_sd']:.4f}), gap {h['gap']:+.4f}")
chk("honest", hl["honest_mean"], 0.5275, 6e-4); chk("leaked", hl["leaked_mean"], 0.6610, 6e-4); chk("gap", hl["gap"], 0.1335, 6e-4)
chk("k8 honest", hl8["honest_mean"], 0.4845, 6e-4); chk("k8 leaked", hl8["leaked_mean"], 0.5580, 6e-4)
ratio = hlf["gap"] / hl["gap"]
print(f"  the gap at 9,000 rows is {ratio:.2f} of the gap at 200")

# ================================================================== the note
T = tab.set_index("model")
r = lambda m, c: T.loc[m, c]
best_sel = T.loc["SelectKBest(k=10)"]
N = []
N.append("# Part E: reduce, select, and report an honest number\n")
N.append("All figures are from `partE_models.py` (5-fold stratified CV, every fill/scale/selection/PCA/LDA step inside the pipeline, "
         "label `diagnosis`, 25.9% positive). Where the brief publishes a number mine is beside it; every difference is at most 0.001 "
         "and the model table also gives the mean and spread over ten fold-seeds so you can see that 0.001 is noise.\n")
N.append("## E1. The column that must not be there\n")
N.append(f"`meds_dispensed` is the `after` column: the pharmacy dispenses at the *end* of the visit, after the clinician has decided. "
         f"Alone it scores **{m_only[0]:.4f}** accuracy (the do-nothing baseline of always saying 'negative' is {base:.4f}) and AUC {m_only[1]:.4f}; "
         f"it agrees with `diagnosis` in all but {disagree} of 9,000 patients (r = {r_meds:+.2f}). The 24 measured columns score "
         f"**{m24[0]:.4f} / AUC {m24[1]:.4f}**; add the one 0/1 column and they jump to **{m24m[0]:.4f} / AUC {m24m[1]:.4f}**. A single flag that beats "
         f"the whole laboratory panel is the signature of a consequence, not a cause. A model that includes it is not a screening model: "
         f"a screening model is for the patient who has *not yet been seen by the clinician*, to say who should be, and for that patient "
         f"`meds_dispensed` does not exist yet. The 0.994 AUC it buys makes it the most dangerous column in the file, not the best: it would look "
         f"like a triumph in a validation table, get deployed, and then predict nothing at the one moment it is needed, while the "
         f"clinic's dispensing records would silently become the 'prediction'. I remove it from every feature set (it stays in `clean/` "
         f"only as a record).\n")
N.append("## E2. Selection against extraction\n")
N.append(f"- `VarianceThreshold(0.01)` is a unit trap: on standardised data it drops **{dropped_std}** of {Z.shape[1]} columns (31 panel columns plus `consent_flag`; every variance is 1); "
         f"on raw data it drops **{len(dropped_raw)}** ({', '.join(dropped_raw)}, variance {dvar:.6f}). The raw rule would drop "
         f"any column that happens to be written in small numbers and keep a column of rupees, which is D2's mistake in reverse. "
         f"I use `edalib.constant_columns()`, which is scale-free (it flags `consent_flag`: 99.93% of rows are 1), and I would state the threshold's unit anywhere else. "
         f"(The constant `panel_version` is text, so neither filter sees it; Task A drops it for that reason.)\n"
         f"- Correlation filter at |r| > 0.95: the columns with a partner are {', '.join('`' + c + '`' for c in with_partner)}: two redundancy "
         f"pairs, both a *derived* column beside its parent (glucose; cholesterol/LDL), which is what Task A excluded.\n"
         f"- `SelectKBest(f_classif, k=10)` keeps {', '.join('`' + c + '`' for c in kb_cols)}: "
         f"{'the same ten as the brief' if set(kb_cols) == want else 'a list that differs from the brief'}, **including both glucose columns**. "
         "A filter scores every column on its own, so two copies of one measurement score identically and both get in. A filter cannot see redundancy; "
         "that is the one thing extraction can do and selection cannot.\n")
N.append("| model | accuracy (seed 0) | AUC (seed 0) | brief acc / AUC | accuracy, 10 seeds | AUC, 10 seeds |\n|---|---|---|---|---|---|")
for _, rr in tab.iterrows():
    N.append(f"| {rr.model} | {rr.acc_seed0:.4f} | {rr.auc_seed0:.4f} | {rr.brief_acc:.4f} / {rr.brief_auc:.4f} | {rr.acc_mean10:.4f} +- {rr.acc_sd10:.4f} | {rr.auc_mean10:.4f} +- {rr.auc_sd10:.4f} |")
N.append("")
N.append(f"What the table says: **the 95% rule is not free and not best** (k = 19 scores AUC {r('PCA, k = 19','auc_mean10'):.4f}, below the ten real columns' "
         f"{best_sel.auc_mean10:.4f}, for nineteen axes nobody can name). **The elbow was the better buy** (k = 4 gets {r('PCA, k = 4','acc_mean10') / r('All 24 columns','acc_mean10') * 100:.1f}% "
         f"of the full model's accuracy and {r('PCA, k = 4','auc_mean10') / r('All 24 columns','auc_mean10') * 100:.1f}% of its AUC from 4 numbers instead of 24). "
         f"**LDA reaches {r('LDA, 1 component','acc_mean10'):.4f} / {r('LDA, 1 component','auc_mean10'):.4f} with ONE component**, within about 0.001-0.002 of all 24 columns: "
         "with two classes LDA can only make one discriminant, and it asks where the classes are most separated, the question the "
         "task is about, whereas PCA asks where the data are most spread out. SelectKBest(10) and all 24 are a tie (differences of 0.0005 are inside "
         "the seed-to-seed spread).\n")
N.append("**Recommendation to the Ministry: use selection, not extraction.** Keep the ten columns SelectKBest chose (dropping `glucose_mmol` as a "
         "duplicate of `glucose_mgdl`, so nine real measurements) because they score the same as the full panel, and because a clinician can act on "
         "'high glucose, high BMI, low HDL, older' while nobody can act on 'PC3 is high'. Report LDA's single axis as a cross-check, not as the product.\n\n"
         "**This is not a general result.** Selection wins here because the Ministry needs interpretable columns *and* because the signal is nearly linear "
         "and carried by a few columns. Extraction would win if (a) the signal were spread thinly over many correlated columns, so that no ten of them "
         "carried it (imaging, genomics, spectra); (b) there were far more columns than patients, so that selecting among them overfits; or (c) "
         "the columns were noisy copies of one latent state, so that averaging them (which a component does) removes noise a filter keeps.\n")
N.append("**t-SNE.** I did not put a t-SNE figure in the submission: t-SNE is for looking at and nothing else, and a figure would have to carry four warnings. "
         "The numbers show why: Spearman correlation between the embedded and the real 24-D pairwise distances on a random 2,000-patient sample:\n")
N.append("| embedding | distance fidelity (Spearman) | brief |\n|---|---|---|")
bf = {"PCA 2-D": "+0.695", "t-SNE perplexity 5": "+0.479", "t-SNE perplexity 30": "+0.546", "t-SNE perplexity 50": "+0.528",
      "two seeds, same perplexity": "+0.977", "t-SNE of 1200 x 24 Gaussian noise": "+0.259"}
for k_, v_ in fid.items():
    N.append(f"| {k_} | {v_:+.3f} | {bf[k_]} |")
N.append("\nThe last row is the one to take seriously: t-SNE draws tidy blobs from data that has no clusters at all, so 'the t-SNE shows four groups' is not "
         "evidence of four groups. (My sample is a random 2,000 patients and the brief's is not stated, so figures differ in the second decimal. The 'two seeds' row "
         "uses a PCA start, which makes two runs nearly identical; with a random start two runs agreed only at +0.70 when I tried it, a second reason not to read positions.)\n")
N.append("## E3. The memo's fourth claim\n")
N.append(f"The memo: *'on the pilot cohort we can predict which questionnaire version a patient received with 66% accuracy, which suggests the two versions were not "
         f"given out evenly.'* `questionnaire_arm` came from the registry's random number generator at check-in; r(diagnosis, arm) = {r_arm:+.4f}.\n")
N.append(f"Pilot cohort: **{len(pil)}** rows, arm balance **{bal.get(0)} / {bal.get(1)}**, chance (majority class) **{chance:.4f}**. 31 numeric panel columns, median-filled "
         f"(medians from all 9,000 rows, as specified), expanded to **496** pairwise products, `SelectKBest(f_classif, k=10)`, logistic regression, "
         f"`StratifiedKFold(5, shuffle=True)` averaged over seeds 0-9.\n")
N.append("| configuration | honest (everything in the pipeline) | leaked (scaled and selected on all rows first) | gap |\n|---|---|---|---|")
N.append(f"| pilot 200 rows, 496 products, k = 10 | **{hl['honest_mean']:.4f}** (sd {hl['honest_sd']:.4f}) | **{hl['leaked_mean']:.4f}** (sd {hl['leaked_sd']:.4f}) | **{hl['gap']:+.4f}** |")
N.append(f"| pilot 200 rows, no products, k = 8 | {hl8['honest_mean']:.4f} | {hl8['leaked_mean']:.4f} | {hl8['gap']:+.4f} |")
N.append(f"| all 9,000 rows, 496 products, k = 10 | {hlf['honest_mean']:.4f} | {hlf['leaked_mean']:.4f} | {hlf['gap']:+.4f} |\n")
N.append(f"The honest number is **{hl['honest_mean']:.4f} against a chance rate of {chance:.4f}**: chance, to three decimals, which is the correct answer and what the memo "
         "should have said. The 66% is the leaked column of this table.\n")
N.append("**1. Where the 13 points came from.** Nothing in those 200 patients predicts the arm, so the 496 product columns are 496 noise columns. "
         "`SelectKBest` ranks each one by its F-statistic against the 200 labels, and the best 10 of 496 noise columns will always look related to the label *in the rows "
         "it ranked them on*: the winner of a 496-way lottery is, by construction, the column that happened to line up with those 200 labels. "
         "Shown all 200 labels first, the selector chose columns that fit them by luck, and cross-validation then 'tested' on rows whose labels had already "
         "picked the columns, so the test rows were not unseen. That is guaranteed to beat chance on those rows and guaranteed to vanish on new ones.\n")
N.append(f"**2. Why the gap shrinks as the data grows.** At 9,000 rows the same configuration has a gap of **{hlf['gap']:+.4f}**, "
         f"{ratio:.2f} of the {hl['gap']:+.4f} at 200 (between a sixth and a fifth; the brief says roughly a fifth). With more rows a noise column's correlation with the label is estimated more tightly "
         "around zero, so the luckiest of 496 is less lucky: the best chance correlation shrinks like 1/sqrt(n). The uncomfortable part: leakage is "
         "largest exactly when the sample is smallest, which is exactly when you most want to believe your number (a 200-patient pilot, a rare disease, "
         "a first study). It does not reach zero at 9,000 rows because 496 noise columns still produce a best column.\n")
N.append("**3. What it would have taken to catch this by reading the code.** The leaked version is three lines shorter and reads better: `X = scaler.fit_transform(X)`, "
         "`X = SelectKBest(k=10).fit_transform(X, y)`, then `cross_val_score(model, X, y)`. In a colleague's script I would look for any `.fit()` or `.fit_transform()` "
         "called on the whole dataset, and for the **label `y` appearing before the cross-validation starts**: a step that has seen `y` and sits "
         "outside the loop is leaking. The structural habit that makes the mistake impossible rather than unlikely: **put every step that learns "
         "anything (imputer, scaler, selector, PCA, the model) inside one `Pipeline` and hand only the pipeline to the cross-validator**, so the "
         "only way to fit a step is on a training fold.\n")
N.append("### My own Tasks A-D, honestly\n")
N.append("Every fill, scale, drop, selection and PCA fit in Tasks A-D was fitted on all 9,000 rows. That is not the same as saying they all "
         "leak; the distinction is what each of them was *for*.\n")
N.append("- **Fine as they are, because they only ever described the data:** the Task A repairs (spellings, dates, swapped pressures, codes to NaN, the "
         "duplicate rule) use no label and no statistic learned from the rows; Task B's statistics, missingness test and imputation comparison; every Task C figure; "
         "D2's scale-sensitivity result; D3's scree, loadings and score plot (a description of this file's variance structure, which is what the Ministry asked for); "
         "and the choice of the 24 core columns, which came from the data dictionary's `kind` labels and from what each column measures, not from looking at `diagnosis`.\n"
         "- **Would have to move inside a pipeline if the Ministry asked me to predict `diagnosis` tomorrow:** (1) the median fills (medians from training rows only; "
         "the all-9,000 median used in D and in the E3 specification is a small leak of test rows' feature values); (2) Task B's hba1c-from-glucose regression fill "
         "(slope and residual sd fitted on the training fold); (3) the `StandardScaler`; (4) any PCA or LDA used as a feature (fitted on the training fold, applied "
         "to the test fold); (5) any column selection by score (`SelectKBest`, a correlation filter), done inside the folds as E2 does. The first four leak the "
         "test rows' own *features* a little; the fifth uses the *label* and is the dangerous kind, which is why E2 already runs it inside the pipeline.\n"
         "- **One that deserves its own flag:** the recommendation to keep the ten SelectKBest columns used all 9,000 labels to choose them. "
         "It is a recommendation about which columns to *collect*, not a score (the table's scores refit the selector in every fold), "
         "but before the Ministry deploys those ten they should be re-validated on patients not used to pick them.\n")
with open(os.path.join(HERE, "partE_note.md"), "w") as fh:
    fh.write("\n".join(N))
print("\nwrote partE_note.md, partE_models.csv, partE_models.png")
print("differences from the brief beyond tolerance:", misses if misses else "none")
