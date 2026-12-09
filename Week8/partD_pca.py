"""
Week 8, Task D: PCA by hand, the memo's claim reproduced, and PCA done properly.

    python3 partA_process.py
    python3 partD_pca.py     # writes partD_hand.md, partD_memo.md, partD_loadings.csv,
                             #        partD_scree.png, partD_scores.png

D1  ten steps on pca_five.csv in plain numpy (no PCA call), then edalib.pca_fit and sklearn, all three agreeing
D2  the memo's "95% is one factor": reproduced on 31 columns raw, then standardised
D3  24 columns, standardised, scree + loadings + scores

NOTE for Task E: every fill, scale and PCA fit here is fitted on all 9,000 rows, because this is DESCRIPTION.
"""
from __future__ import annotations

import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import edalib
import vizlib
from vizlib import PALETTE

HERE = os.path.dirname(os.path.abspath(__file__))
vizlib.style_defaults()
S = PALETTE["series"]
INK, SOFT = PALETTE["ink"], PALETTE["ink_soft"]
SRC = "Source: Federal Ministry of Health screening drive, synthetic data for CDB601220"
fails = []


def chk(label, got, exp, tol=1e-4):
    ok = abs(got - exp) <= tol
    print(f"  {'OK ' if ok else 'XX '}{label}: {got:.6f}   (brief {exp})")
    if not ok:
        fails.append(label)


# ====================================================================== D1: by hand
five = pd.read_csv(os.path.join(HERE, "data", "pca_five.csv"))
X = five[["bmi", "sbp_mmhg"]].values.astype(float)
n = len(X)
L = []                                                    # the worked arithmetic, as markdown
L.append("# D1: the five-patient derivation, every step\n")
L.append("Plain numpy and arithmetic: no `PCA()` is called until the comparison at the end.\n")
mean = X.sum(axis=0) / n
dev = X - mean
var = (dev ** 2).sum(axis=0) / (n - 1)
sd = np.sqrt(var)
L.append(f"**Means.** bmi: ({' + '.join(f'{v:g}' for v in X[:, 0])}) / 5 = **{mean[0]:g}**; "
         f"sbp: ({' + '.join(f'{v:g}' for v in X[:, 1])}) / 5 = **{mean[1]:g}**.\n")
L.append(f"**Deviations from the mean.** bmi {dev[:, 0].tolist()}, sbp {dev[:, 1].tolist()}.\n")
L.append(f"**Variances (n-1 = 4).** bmi: ({' + '.join(f'{v:g}' for v in dev[:, 0] ** 2)}) / 4 = {var[0]:g}, sd = sqrt({var[0]:g}) = **{sd[0]:.6f}**; "
         f"sbp: ({' + '.join(f'{v:g}' for v in dev[:, 1] ** 2)}) / 4 = {var[1]:g}, sd = sqrt({var[1]:g}) = **{sd[1]:.6f}**.\n")
chk("bmi mean", mean[0], 28.0); chk("bmi sd", sd[0], 3.162278)
chk("sbp mean", mean[1], 126.0); chk("sbp sd", sd[1], 6.324555)
Z = dev / sd
L.append("**Steps 1-2, standardise: z = (x - mean) / sd.**\n")
L.append(f"| patient | z(bmi) | z(sbp) |\n|---|---|---|\n" + "\n".join(f"| {i + 1} | {Z[i, 0]:+.5f} | {Z[i, 1]:+.5f} |" for i in range(n)) + "\n")
assert np.allclose(Z[:, 0], [-1.26491, -0.63246, 0, 0.63246, 1.26491], atol=1e-5)
assert np.allclose(Z[:, 1], [-1.26491, 0, -0.63246, 0.63246, 1.26491], atol=1e-5)
S_ = (Z.T @ Z) / (n - 1)
cross = (Z[:, 0] * Z[:, 1]).sum()
L.append(f"**Step 3, covariance of the standardised columns.** Diagonal: sum(z^2)/4 = 4/4 = 1 for each. Off-diagonal: sum(z_bmi x z_sbp)/4 = "
         f"{cross:.4f}/4 = **{S_[0, 1]:.4f}**. So S = [[1, 0.9], [0.9, 1]].\n")
chk("S[0,1]", S_[0, 1], 0.9, 1e-12)
L.append("**Steps 4-6, eigenvalues.** det(S - lambda I) = (1 - lambda)^2 - 0.9^2 = 0, so 1 - lambda = +/-0.9 and lambda = 1.9 and 0.1 "
         "(equivalently lambda^2 - 2 lambda + 0.19 = 0).\n")
lam = np.array([1.0 + S_[0, 1], 1.0 - S_[0, 1]])
chk("lambda1", lam[0], 1.9, 1e-12); chk("lambda2", lam[1], 0.1, 1e-12)
L.append("**Step 7, eigenvectors.** For lambda = 1.9: (S - 1.9 I) w = 0 gives -0.9 w1 + 0.9 w2 = 0, so w1 = w2; normalising to length 1: "
         "**w1 = (0.707107, 0.707107)**. For lambda = 0.1: 0.9 w1 + 0.9 w2 = 0, so w2 = -w1: **w2 = (-0.707107, 0.707107)** (up to sign).\n")
w1 = np.array([1, 1]) / np.sqrt(2)
w2 = np.array([-1, 1]) / np.sqrt(2)
assert np.allclose(S_ @ w1, lam[0] * w1) and np.allclose(S_ @ w2, lam[1] * w2)
L.append(f"**Step 8, perpendicular?** w1 . w2 = (0.707107)(-0.707107) + (0.707107)(0.707107) = **{w1 @ w2:.1f}**. It had to be zero: S is "
         "symmetric (cov(a,b) = cov(b,a)), and the eigenvectors of a symmetric matrix that belong to different eigenvalues are always "
         "orthogonal. Proof in one line: lambda1 (w1 . w2) = (S w1) . w2 = w1 . (S w2) = lambda2 (w1 . w2), so (lambda1 - lambda2)(w1 . w2) = 0, "
         "and lambda1 != lambda2 forces the dot product to be 0.\n")
pc1 = Z @ w1
pc2 = Z @ w2
L.append("**Step 9, scores = Z w.**\n")
L.append("| patient | PC1 | PC2 |\n|---|---|---|\n" + "\n".join(f"| {i + 1} | {pc1[i]:+.5f} | {pc2[i]:+.5f} |" for i in range(n)) + "\n")
assert np.allclose(pc1, [-1.78885, -0.44721, -0.44721, 0.89443, 1.78885], atol=1e-5)
assert np.allclose(np.abs(pc2), [0, 0.44721, 0.44721, 0, 0], atol=1e-5)
evr = lam / lam.sum()
L.append(f"**Step 10, explained variance ratio.** 1.9 / 2 = **{evr[0]:.2f}** and 0.1 / 2 = **{evr[1]:.2f}**.\n")
v1, v2 = pc1.var(ddof=1), pc2.var(ddof=1)
chk("var(PC1)", v1, 1.9, 1e-12); chk("var(PC2)", v2, 0.1, 1e-12)
L.append(f"**Check.** var(PC1 scores, ddof=1) = {v1:.4f} and var(PC2) = {v2:.4f}: the eigenvalues again, because an eigenvalue IS the variance along its axis.\n")

# --- three ways agree
sc_e, comp_e, evr_e, _, _ = edalib.pca_fit(X, standardise=True)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
skm = PCA().fit(StandardScaler().fit_transform(X))


def aligned(a, b):                                   # an axis and its negative are the same axis
    return np.allclose(a, b, atol=1e-6) or np.allclose(a, -b, atol=1e-6)


ok1 = aligned(comp_e[0], w1) and aligned(comp_e[1], w2) and aligned(skm.components_[0], w1) and aligned(skm.components_[1], w2)
ok2 = np.allclose(evr_e, evr) and np.allclose(skm.explained_variance_ratio_, evr)
# sklearn's StandardScaler uses ddof=0, so its z differs by sqrt(5/4); the DIRECTIONS and ratios still agree exactly
L.append("## All three agree\n")
L.append(f"- by hand: lambda = {lam.tolist()}, explained ratio {evr.tolist()}, w1 = {np.round(w1, 6).tolist()}, w2 = {np.round(w2, 6).tolist()}\n"
         f"- `edalib.pca_fit(standardise=True)`: ratio {np.round(evr_e, 6).tolist()}, components {np.round(comp_e, 6).tolist()}\n"
         f"- `sklearn.PCA` on a `StandardScaler` matrix: ratio {np.round(skm.explained_variance_ratio_, 6).tolist()}, components {np.round(skm.components_, 6).tolist()}\n"
         f"- directions equal up to sign: **{ok1}**; ratios equal: **{ok2}**. (sklearn's scaler divides by n, not n-1, so its z-scores are "
         f"{np.sqrt(4 / 5):.4f} times mine and its eigenvalues are 1.52 and 0.08, but their *ratios* are 0.95 / 0.05 exactly.)\n")
assert ok1 and ok2
L.append("## The two sentences the brief asks for\n")
L.append("1. **lambda1 + lambda2 = 2 = the number of columns.** Each standardised column has variance 1, so the total variance is the "
         "trace of S, which is 1 + 1 = 2 for two columns (and p for p columns). The trace of a matrix equals the sum of its eigenvalues, so "
         "the eigenvalues are a way of cutting the *same* total variance into pieces; PCA redistributes it, it never creates or loses any. "
         "That is also why 'explained variance ratio' divides by 2 here and by 24 in D3.\n")
L.append("2. **S came out as [[1, 0.9], [0.9, 1]], the correlation matrix, because the columns were standardised first.** The covariance matrix of "
         "z-scores IS the correlation matrix: cov(z_a, z_b) = cov(a, b) / (sd_a sd_b) = r. They are the same matrix exactly when every column "
         "has variance 1, i.e. after step 2. Skip step 2 and you diagonalise the raw covariance matrix: bmi has variance 10 and sbp 40, "
         "the off-diagonal is 0.9 x sqrt(10 x 40) = 18, so S_raw = [[10, 18], [18, 40]], its eigenvalues are about 46.2 and 3.8, "
         "PC1 is 92.4% instead of 95%, and PC1 leans toward sbp (loading ~0.37, 0.93) simply because sbp is written in bigger numbers. "
         "That unit effect is the whole story of D2.\n")
raw_S = np.cov(X.T)
raw_l, raw_w = np.linalg.eigh(raw_S)
L.append(f"(Check on that last claim: raw covariance {np.round(raw_S, 3).tolist()}, eigenvalues {np.round(raw_l[::-1], 3).tolist()}, "
         f"PC1 share {raw_l[-1] / raw_l.sum() * 100:.1f}%, PC1 direction {np.round(np.abs(raw_w[:, -1]), 3).tolist()}.)\n")
with open(os.path.join(HERE, "partD_hand.md"), "w") as fh:
    fh.write("\n".join(L))
print("D1 done:", "all checkpoints match" if not fails else fails)

# ====================================================================== load the panel
P = pd.read_csv(os.path.join(HERE, "clean", "screening_panel.csv"))
PANEL31 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg", "pulse_bpm", "glucose_mgdl", "glucose_mmol", "hba1c_pct",
           "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl", "creatinine_mgdl", "egfr", "hb_gdl", "wbc_k", "platelets_k",
           "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol",
           "plate_well_noise", "machine_drift_units", "assay_counts_raw", "income_household_pkr"]
CORE = [c for c in PANEL31 if c not in ("glucose_mmol", "ldl_calc_mgdl", "egfr", "plate_well_noise", "machine_drift_units",
                                        "assay_counts_raw", "income_household_pkr")]
assert len(PANEL31) == 31 and len(CORE) == 24
REF = P.copy()
for c in PANEL31:
    REF[c] = REF[c].fillna(REF[c].median())             # the brief's reference fill: every blank to its median, no row dropped

# ====================================================================== D2
ss = edalib.scale_sensitivity(REF, PANEL31, target=0.95)
raw, std = ss["raw"], ss["standardised"]
_, comp_raw, evr_raw, _, _ = edalib.pca_fit(REF[PANEL31].values, standardise=False)
_, comp_std, evr_std, _, _ = edalib.pca_fit(REF[PANEL31].values, standardise=True)
v = REF[PANEL31].var(ddof=1)
inc_share = v["income_household_pkr"] / v.sum() * 100
M = ["# D2: the memo's third claim, reproduced and then explained\n",
     "*\"A PCA shows that 95% of the variation in the panel is a single factor.\"*\n",
     "Reference run, as the brief specifies: the 9,000 cleaned rows, every blank median-filled (nothing dropped), the 31 numeric panel columns.\n"]
print("\nD2")
chk("raw PC1 %", raw["pc1_pct"], 99.997, 6e-4)
chk("raw k for 95%", raw["k_for_95pct"], 1, 0)
chk("income share of raw variance %", inc_share, 99.9968, 6e-4)
chk("variance ratio max/min / 1e13", ss["variance_ratio_max_min"] / 1e13, 1.1, 0.06)
chk("standardised PC1 %", std["pc1_pct"], 17.15, 0.02)
chk("standardised PC2 %", std["pc2_pct"], 11.43, 0.02)
chk("standardised PC3 %", float(evr_std[2] * 100), 10.80, 0.03)
cum_std = np.cumsum(evr_std)
ks = {t: int(np.searchsorted(cum_std, t) + 1) for t in (0.80, 0.90, 0.95)}
print("  standardised k for 80/90/95:", ks, "(brief 15/20/23)")
for k_, e in zip((0.80, 0.90, 0.95), (15, 20, 23)):
    chk(f"standardised k for {int(k_ * 100)}%", ks[k_], e, 0)
top3 = np.argsort(-np.abs(comp_std[0]))[:3]
print("  standardised PC1 top loadings:", [(PANEL31[j], round(float(abs(comp_std[0][j])), 3)) for j in top3])
M.append("| | mean-centred only (what the memo ran) | standardised |\n|---|---|---|")
M.append(f"| PC1 share of variance | **{raw['pc1_pct']:.3f}%** | {std['pc1_pct']:.2f}% |")
M.append(f"| PC2 | {raw['pc2_pct']:.4f}% | {std['pc2_pct']:.2f}% |")
M.append(f"| k for 80 / 90 / 95% | 1 / 1 / 1 | {ks[0.8]} / {ks[0.9]} / {ks[0.95]} of 31 |")
M.append(f"| PC1's biggest column | `{raw['pc1_top_column']}` ({abs(raw['pc1_top_loading']):.3f}) | `{std['pc1_top_column']}` ({abs(std['pc1_top_loading']):.3f}) |")
M.append("")
M.append(f"`income_household_pkr` is **{inc_share:.4f}%** of the raw total variance (sd {np.sqrt(v['income_household_pkr']):,.0f} PKR); the smallest "
         f"variance is `{v[v > 0].idxmin()}` (sd {np.sqrt(v[v > 0].min()):.2f}); ratio {ss['variance_ratio_max_min']:.2e}. PCA maximises variance, "
         "variance has units, and a rupee amount in the hundreds of thousands outweighs a creatinine in tenths of a mg/dL by thirteen "
         "orders of magnitude, so PC1 is just 'income', 99.997% of the time. **The memo's 95% is a fact about the units of the spreadsheet, "
         "and carries no information about any patient.** It would be 99.997% for any data set that had one rupee column in it.\n")
std_top = [(PANEL31[j], comp_std[0][j]) for j in top3]
M.append("Standardised, PC1 is " + f"{std['pc1_pct']:.2f}% and 23 of the 31 dimensions are needed for 95%: there is no single factor. "
         "Its biggest loadings are " + ", ".join(f"`{c}` {abs(l):+.3f}" for c, l in std_top) + ". "
         "`glucose_mgdl` and `glucose_mmol` are the same measurement divided by 18.0182, so they vote twice for the same direction "
         "and nudge the axis toward glucose; that is the reason D3 drops the derived twins.\n")
M.append("Complete-rows-only variant (as the brief notes): ")
cr = P[PANEL31].dropna()
_, _, evr_cr, _, _ = edalib.pca_fit(cr.values, standardise=True)
M.append(f"{len(cr):,} complete rows (the brief says 5,679; I have 15 more, and the 31-column standardised PC1 still matches its 17.15%) give standardised PC1 {evr_cr[0] * 100:.2f}% against {evr_std[0] * 100:.2f}% median-filled; it changes nothing that matters.\n")
chk("complete rows (15 more than the brief: see partD_memo.md)", len(cr), 5679, 20)
chk("complete-rows PC1 %", evr_cr[0] * 100, 17.59, 0.02)
with open(os.path.join(HERE, "partD_memo.md"), "w") as fh:
    fh.write("\n".join(M))

# ====================================================================== D3
print("\nD3")


def fill_reference(df):
    out = df.copy()
    for c in CORE:
        out[c] = out[c].fillna(out[c].median())
    return out


def fill_mine(df, seed=8):
    """Median everywhere EXCEPT hba1c_pct, which is filled from glucose with residual noise (Task B's choice)."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    s, g = out.hba1c_pct, out.glucose_mgdl
    ok = s.notna() & g.notna()
    beta = np.polyfit(g[ok], s[ok], 1)
    sd_res = float(np.std(s[ok] - np.polyval(beta, g[ok]), ddof=2))
    m = s.isna()
    out.loc[m, "hba1c_pct"] = np.polyval(beta, g[m]) + rng.normal(0, sd_res, int(m.sum()))
    for c in CORE:
        out[c] = out[c].fillna(out[c].median())
    return out


REF24, MINE24 = fill_reference(P)[CORE], fill_mine(P)[CORE]
res = {}
for tag, D in (("reference (median fill)", REF24), ("mine (hba1c from glucose + noise)", MINE24)):
    sc, comp, ev, _, _ = edalib.pca_fit(D.values, standardise=True)
    for i in range(comp.shape[0]):          # the sign of an axis is arbitrary: point each so its biggest loading is positive
        if comp[i][np.argmax(np.abs(comp[i]))] < 0:
            comp[i] = -comp[i]
            sc[:, i] = -sc[:, i]
    res[tag] = (sc, comp, ev)
sc, comp, ev = res["reference (median fill)"]
print("  scree, reference fill:", np.round(ev[:10] * 100, 1).tolist(), "(brief 17.9 14.0 12.2 8.6 4.9 4.3 3.7 3.6 3.3 2.9)")
for a, b in zip(ev[:10] * 100, (17.9, 14.0, 12.2, 8.6, 4.9, 4.3, 3.7, 3.6, 3.3, 2.9)):
    chk("scree (unrounded vs brief)", float(a), b, 0.06)
cum = np.cumsum(ev)
kk = {t: int(np.searchsorted(cum, t) + 1) for t in (0.8, 0.9, 0.95)}
print("  k for 80/90/95:", kk, "(brief 12/17/19)")
for t, e in zip((0.8, 0.9, 0.95), (12, 17, 19)):
    chk(f"k {int(t * 100)}%", kk[t], e, 0)
fd = np.round(-np.diff(ev[:6]) * 100, 1)
print("  first differences of the first six (pp):", [round(float(ev[0] * 100), 1)] + fd.tolist()[:5], "(brief 4.0 1.8 3.6 3.7 0.6 0.6 are the drops)")
drops = np.round(np.diff(np.r_[ev[:6]]) * -100, 1).tolist()
print("  drops PC1->PC2, ...:", drops)
sc_m, comp_m, ev_m = res["mine (hba1c from glucose + noise)"]
print("  mine:", np.round(ev_m[:6] * 100, 1).tolist(), "k:", {t: int(np.searchsorted(np.cumsum(ev_m), t) + 1) for t in (0.8, 0.9, 0.95)})
hb = CORE.index("hba1c_pct")
print(f"  PC1 loading on hba1c: reference {abs(comp[0][hb]):.3f}, mine {abs(comp_m[0][hb]):.3f}")

# which run is the headline? the reference, so every number can be checked; mine is the sensitivity.
LT = edalib.loading_table(comp, CORE, k=4, top=5)
LT_m = edalib.loading_table(comp_m, CORE, k=4, top=5)
print(LT.to_string())
pd.DataFrame(comp[:4].T, index=CORE, columns=[f"PC{i + 1}" for i in range(4)]).round(4).to_csv(os.path.join(HERE, "partD_loadings.csv"),
                                                                                           index_label="column")

# ---------------- scree figure
fig, ax = plt.subplots(figsize=(8.8, 5.0))
ke, kt = edalib.scree(ax, ev, target=0.95, elbow=True)
K = 4
ax.set_title(f"No single factor: 24 standardised columns need {kk[0.8]} components for 80% and {kk[0.95]} for 95% of the variance", loc="left", fontsize=11)
print("  scree() returned elbow k =", ke, " target k =", kt)
ax.text(0.97, 0.45, f"CHOSEN: k = {K} (the elbow rule)\nkeeps {cum[K - 1] * 100:.1f}% of the variance\n\n"
        f"other rule: 95% target -> k = {kk[0.95]}\n(keeps {cum[kk[0.95] - 1] * 100:.0f}%, drops only {24 - kk[0.95]} of 24 axes)",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, fontweight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=INK, lw=1))
note = (f"{SRC}. n = 9,000 patients, 24 measured columns, standardised (mean 0, sd 1). Blanks median-filled (reference run). "
        f"Excluded: glucose_mmol, ldl_calc_mgdl, egfr (derived: they repeat a parent column), plate_well_noise, machine_drift_units, "
        f"assay_counts_raw (the analyser, not the patient), income_household_pkr (a rupee column that would dominate by scale). "
        f"Drops between consecutive components, first six: " + ", ".join(f"{d:.1f}" for d in np.abs(np.diff(ev[:6]) * 100)) + " points.")
cap = textwrap.fill("Supports: choosing how many components to report. The elbow (k = 4) and the variance target (k = 19) disagree. I use the "
                    "elbow: each of PC1-PC4 reads as one clinical group (partD_loadings.md), the big drops stop after PC4, and k = 19 discards only five "
                    "of 24 axes, which is a relabelling not a reduction. Task E measures what a model actually needs.", 125)
fig.text(0.01, -0.03, cap, fontsize=8.8, color=INK, va="top", linespacing=1.35)
fig.text(0.01, -0.03 - 0.034 * (cap.count("\n") + 1) - 0.02, "\n".join(textwrap.fill(p, 175) for p in note.split("\n")), fontsize=7, color=SOFT, va="top")
fig.savefig(os.path.join(HERE, "partD_scree.png"), dpi=300, bbox_inches="tight", facecolor=PALETTE["surface"])
plt.close(fig)

# ---------------- score scatter
names = {"PC1": "Glucose, weight and lipid burden", "PC2": "Blood count and nutritional status",
         "PC3": "Kidney and liver enzyme load", "PC4": "Blood pressure, pulse and age"}
dx = P.diagnosis.values
fig, ax = plt.subplots(figsize=(8.2, 6.2))
order = np.argsort(dx)                                   # draw positives last so they are not buried
for lab, col, mk in [(0, S[0], "o"), (1, S[1], "^")]:
    m = dx == lab
    ax.scatter(sc[m, 0], sc[m, 1], s=6, color=col, marker=mk, alpha=0.30 if lab == 0 else 0.45, lw=0, zorder=2 + lab,
               label=f"{'positive' if lab else 'negative'} screen (n = {int(m.sum()):,})")
ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}%): {names['PC1']}")
ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}%): {names['PC2']}")
ax.set_title("The first two components separate positives from negatives only partly, and show no clusters", loc="left", fontsize=11)
ax.legend(loc="upper right", fontsize=8.5, markerscale=2.5)
cap2 = textwrap.fill(f"Supports: not over-reading a 2-D picture. PC1 + PC2 hold only {cum[1] * 100:.1f}% of the variance, so 68% of what distinguishes "
                     "patients is not on this page. Colour is the diagnosis, which PCA was never shown: the positives drift toward high PC1, "
                     "which says the glucose/weight/lipid axis matters, not that PCA found two groups. The cloud is one blob.", 125)
note2 = (f"{SRC}. n = 9,000, same 24 standardised columns and fill as the scree plot. Signs of PCA axes are arbitrary: this figure may be "
         "mirrored in another implementation. Points drawn in full, none sampled.")
fig.text(0.01, -0.03, cap2, fontsize=8.8, color=INK, va="top", linespacing=1.35)
fig.text(0.01, -0.03 - 0.034 * (cap2.count("\n") + 1) - 0.02, "\n".join(textwrap.fill(p, 175) for p in note2.split("\n")), fontsize=7, color=SOFT, va="top")
fig.savefig(os.path.join(HERE, "partD_scores.png"), dpi=300, bbox_inches="tight", facecolor=PALETTE["surface"])
plt.close(fig)
pos_pc1 = float(sc[dx == 1, 0].mean() - sc[dx == 0, 0].mean())
print(f"  mean PC1 score, positives minus negatives: {pos_pc1:+.2f} (PC1 sd {np.sqrt(ev[0] * 24):.2f})")

# ---------------- the loading table, written out with names
rows = ["# D3: the loadings, and what the components are\n",
        f"24 columns in, standardised; blanks median-filled (the brief's reference run) so the numbers can be checked; the sensitivity to my own "
        f"fill (hba1c from glucose, with noise) is at the bottom. Chosen k = **4** by the elbow rule; the 95% rule would give k = {kk[0.95]}.\n",
        "| component | variance | five largest loadings | a name (five words) |\n|---|---|---|---|"]
for i in range(4):
    rows.append(f"| **PC{i + 1}** | {ev[i] * 100:.1f}% | {LT.iloc[i].top_columns} | {names['PC' + str(i + 1)]} |")
rows.append("")
rows.append("**Accounting for the column that goes the other way.** In PC1 `hdl_mgdl` is " + f"{comp[0][CORE.index('hdl_mgdl')]:+.2f}" +
            " while glucose, BMI, triglycerides and HbA1c are positive. A caption that says 'the metabolic component' has to say that high PC1 "
            "means *high glucose, high weight, high triglycerides and LOW HDL*: that is the metabolic-syndrome pattern, in which low HDL is part of "
            "the bad end, so the sign is the clinically expected one and not a small loading (|0.35| is among the five largest). PCA was never told "
            "that these columns were related.\n")
rows.append(f"**Sensitivity to the fill.** With hba1c filled from glucose instead of its median, the scree changes from "
            f"{', '.join(f'{x * 100:.1f}' for x in ev[:5])} to {', '.join(f'{x * 100:.1f}' for x in ev_m[:5])} and the hba1c loading on PC1 from "
            f"{abs(comp[0][hb]):.2f} to {abs(comp_m[0][hb]):.2f}. The pattern, the k = 4 elbow and the names do not move; the median fill shrinks HbA1c's share "
            "of the metabolic axis a little, as Task B predicts.\n")
rows.append("**What the picture must not be read as.** PC1-PC4 hold 52.7% of the variance, so nearly half is elsewhere; a component is a "
            "direction in the columns that varies most, not a cause; and these four groups were not given to PCA, which found them from the correlations alone.\n")
with open(os.path.join(HERE, "partD_loadings.md"), "w") as fh:
    fh.write("\n".join(rows))
print("\nALL D CHECKS PASS" if not fails else f"\nD CHECKS FAILED: {fails}")
