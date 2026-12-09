"""
Week 8, Task C: the EDA figure set, four questions, four charts.

    python3 partA_process.py     # first
    python3 partC_figures.py     # writes partC_1.png .. partC_4.png; appends a colour check to partA_audit.txt

  1  distribution            crp_mgl: the histogram AND what the bin width hides
  2  relationship / reversal activity_score vs chol_total_mgdl, coloured by urban_rural
  3  correlation structure   the heatmap, ordered, lower triangle, derived columns left out
  4  map                    positive screens per 100 screened, with the raw-count counterfactual

Randomness: none in this script (the scatter is plotted in full, not sampled).
"""
from __future__ import annotations

import io
import contextlib
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

import edalib
import geolib
import vizlib
from vizlib import PALETTE

HERE = os.path.dirname(os.path.abspath(__file__))
C = lambda f: os.path.join(HERE, "clean", f)
vizlib.style_defaults()
S = PALETTE["series"]
INK, SOFT = PALETTE["ink"], PALETTE["ink_soft"]
SRC = "Source: Federal Ministry of Health screening drive, synthetic data for CDB601220"

P = pd.read_csv(C("screening_panel.csv"))
R = pd.read_csv(C("district_health.csv"))
feats = geolib.read_geojson(os.path.join(HERE, "data", "regions.geojson"))


def finish(fig, name, caption, note):
    """Decision caption above the source/parameter note; never overlapping the plot."""
    cap = textwrap.fill(caption, 125)
    nt = "\n".join(textwrap.fill(p, 175) for p in note.split("\n"))
    fig.text(0.01, -0.03, cap, fontsize=8.8, color=INK, va="top", linespacing=1.35)
    n_cap = cap.count("\n") + 1
    fig.text(0.01, -0.03 - 0.034 * n_cap - 0.02, nt, fontsize=7, color=SOFT, va="top", linespacing=1.4)
    fig.savefig(os.path.join(HERE, name), dpi=300, bbox_inches="tight", facecolor=PALETTE["surface"])
    plt.close(fig)


# ================================================================ figure 1: distribution
x = P.crp_mgl.dropna()
fo = edalib.outlier_fences(x)
med, mean = x.median(), x.mean()
hi_iqr, hi_z = fo["iqr_fence"][1], fo["z_fence"][1]
XMAX = 25.0
beyond = int((x > XMAX).sum())

fig, ax = plt.subplots(figsize=(9.2, 5.0))
bw = 1.0
bins = np.arange(0, XMAX + bw, bw)
ax.hist(x[x <= XMAX], bins=bins, color=S[0], edgecolor="white", lw=0.6, label=f"bars: bin width {bw:g} mg/L")
# what the bin width hides: the same data at a much finer and a much coarser width, scaled to the same counts
for w, ls, lab in [(0.25, "-", "outline: 0.25 mg/L bins"), (4.0, (0, (4, 2)), "outline: 4 mg/L bins")]:
    b = np.arange(0, XMAX + w, w)
    h, _ = np.histogram(x[x <= XMAX], bins=b)
    ax.step(b[:-1], h * (bw / w), where="post", color=INK, lw=1.1, ls=ls, label=lab)
ax.axvline(med, color=INK, lw=1.6)
ax.axvline(mean, color=INK, lw=1.6, ls=":")
ax.axvline(hi_iqr, color=PALETTE["highlight"], lw=1.4)
ax.axvline(hi_z, color=PALETTE["highlight"], lw=1.4, ls="--")
ytop = ax.get_ylim()[1]
for xv, lab, dy in [(med, f"median {med:.2f}", 0.97), (mean, f"mean {mean:.2f}", 0.89),
                    (hi_iqr, f"IQR fence {hi_iqr:.1f}\nflags {fo['iqr_flagged']} rows", 0.76),
                    (hi_z, f"mean + 3 sd {hi_z:.1f}\nflags {fo['z_flagged']} rows", 0.58)]:
    ax.text(xv + 0.25, ytop * dy, lab, fontsize=8.5, color=INK if "fence" not in lab and "3 sd" not in lab else PALETTE["highlight"],
            va="top", fontweight="bold")
ax.set_xlim(0, XMAX)
ax.set_xlabel("C-reactive protein, mg/L")
ax.set_ylabel("patients per bin (count)")
ax.set_title(f"CRP is right-skewed (skew {x.skew():+.2f}): the mean sits {mean - med:.2f} above the median,\n"
             f"and the two outlier rules disagree on {fo['iqr_only']} rows", loc="left", fontsize=11)
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.45), fontsize=8)
finish(fig, "partC_1.png",
       "Supports: which average to quote for CRP (the median) and which outlier rule to act on before any cleaning. "
       f"The z rule's own mean and sd were inflated by the tail it is trying to find: {fo['both']} rows both rules flag, "
       f"{fo['iqr_only']} only the IQR fence, {fo['z_only']} only z. The overlaid outlines show what the bin width hides: the "
       "4 mg/L outline erases the peak near 1 mg/L altogether, and even the 1 mg/L bars understate it.",
       f"{SRC}. n = {len(x):,} patients (no blanks in crp_mgl). Histogram bin width {bw:g} mg/L, overlaid at 0.25 and 4. x-axis cut at "
       f"{XMAX:g} mg/L: {beyond} rows above it are not drawn (maximum {x.max():.1f}). Fences: 1.5 x IQR and mean + 3 sd, both from "
       "edalib.outlier_fences. Median line solid, mean line dotted.")
print("fig1: skew", round(x.skew(), 2), "iqr/z/both", fo["iqr_flagged"], fo["z_flagged"], fo["both"], "beyond", beyond)

# ================================================================ figure 2: the reversal
pv = edalib.pooled_vs_within(P, "activity_score", "chol_total_mgdl", "urban_rural")
assert pv["reversal"], pv
groups = ["Urban", "Peri-urban", "Rural"]
GCOL = dict(zip(groups, S))
GMK = dict(zip(groups, ["o", "s", "^"]))
d2 = P[["activity_score", "chol_total_mgdl", "urban_rural"]].dropna()
fig, ax = plt.subplots(figsize=(9.0, 5.6))
for g in groups:
    s = d2[d2.urban_rural == g]
    ax.scatter(s.activity_score, s.chol_total_mgdl, s=7, color=GCOL[g], marker=GMK[g], alpha=0.28, lw=0, zorder=2)
LBL = {"Urban": (78, 30), "Peri-urban": (22, 32), "Rural": (68, -30)}
for g in groups:
    s = d2[d2.urban_rural == g]
    b = np.polyfit(s.activity_score, s.chol_total_mgdl, 1)
    xs = np.array([s.activity_score.min(), s.activity_score.max()])
    ax.plot(xs, np.polyval(b, xs), color=GCOL[g], lw=3.2, zorder=4)
    r = float(pv["groups"].set_index("urban_rural").loc[g, "r"])
    lx, dy = LBL[g]
    ax.text(lx, np.polyval(b, lx) + dy, f"{g}  r = {r:+.2f}", color=GCOL[g], fontsize=10, fontweight="bold", ha="center",
            zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
bp = np.polyfit(d2.activity_score, d2.chol_total_mgdl, 1)
xs = np.array([d2.activity_score.min(), d2.activity_score.max()])
ax.plot(xs, np.polyval(bp, xs), color=INK, lw=2.4, ls="--", zorder=5)
ax.text(3, np.polyval(bp, 3) - 20, f"all patients pooled  r = {pv['pooled_r']:+.2f}", color=INK, fontsize=10,
        fontweight="bold", ha="left", zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax.set_xlabel("physical-activity score (0-100, higher = more active)")
ax.set_ylabel("total cholesterol, mg/dL")
ax.set_title(f"Pooled, activity and cholesterol rise together (r = {pv['pooled_r']:+.2f});\n"
             f"inside every district type they fall together (r = {pv['within_r_weighted']:+.2f})", loc="left", fontsize=11)
ax.legend(handles=[Line2D([0], [0], marker=GMK[g], color="none", mfc=GCOL[g], mec=GCOL[g], ms=7, label=g) for g in groups]
          + [Line2D([0], [0], color=INK, ls="--", lw=2.2, label="pooled fit")], loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5, title="dot shape and colour\n= urban_rural",
          title_fontsize=8)
gm = d2.groupby("urban_rural")[["activity_score", "chol_total_mgdl"]].mean()
finish(fig, "partC_2.png",
       "Supports: do NOT rewrite the patient leaflet on the pooled +0.25. It measures urban_rural, which lifts both columns together "
       f"between groups (urban: mean activity {gm.loc['Urban','activity_score']:.1f}, cholesterol {gm.loc['Urban','chol_total_mgdl']:.0f} mg/dL; "
       f"rural: {gm.loc['Rural','activity_score']:.1f}, {gm.loc['Rural','chol_total_mgdl']:.0f}); within each group more activity goes with LOWER "
       f"cholesterol, about {pv['within_r_weighted']:+.2f}, so the exercise advice stands.",
       f"{SRC}. n = {pv['n']:,} of 9,000 patients: {9000 - pv['n']} have a blank activity_score or cholesterol and are left out (not filled). One dot per patient, none sampled. "
       "Lines: least-squares fit per group (thick) and pooled (dashed). Groups: "
       + "; ".join(f"{r['urban_rural']} n={r['n']:,}, r {r['r']:+.4f}" for _, r in pv["groups"].iterrows())
       + f". n-weighted within-group r {pv['within_r_weighted']:+.4f}, pooled r {pv['pooled_r']:+.4f}. edalib.pooled_vs_within: reversal = {pv['reversal']}.")
print("fig2:", pv["pooled_r"], pv["within_r_weighted"], pv["groups"][["urban_rural", "n", "r"]].values.tolist())

# ================================================================ figure 3: correlation structure
CORE = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg", "pulse_bpm", "glucose_mgdl", "hba1c_pct",
        "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k", "platelets_k", "alt_u",
        "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol", "potassium_mmol"]
cm = P[CORE].corr()                                  # pairwise-complete, UN-imputed
dist = 1 - cm.abs().fillna(0).values
np.fill_diagonal(dist, 0)
order = hierarchy.leaves_list(hierarchy.linkage(squareform(dist, checks=False), "average"))
cols = [CORE[i] for i in order]
M = cm.loc[cols, cols].values
mask = np.triu(np.ones_like(M, bool), k=0)           # lower triangle, diagonal left blank
fig, ax = plt.subplots(figsize=(9.6, 8.0))
im = ax.imshow(np.ma.array(M, mask=mask), cmap=PALETTE["diverging"], vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)))
ax.set_yticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=90, fontsize=8)
ax.set_yticklabels(cols, fontsize=8)
ax.grid(False)
for i in range(len(cols)):
    for j in range(i):
        if abs(M[i, j]) >= 0.5:
            ax.text(j, i, f"{M[i, j]:+.2f}".replace("0.", "."), ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color="white" if abs(M[i, j]) > 0.7 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Pearson r, pairwise-complete rows", fontsize=9)
strong = [(cols[i], cols[j], M[i, j]) for i in range(len(cols)) for j in range(i) if abs(M[i, j]) >= 0.8]
ax.set_title(f"Of {len(CORE) * (len(CORE) - 1) // 2} pairs of measured columns only {len(strong)} are above 0.8; "
             "the rest group into metabolic, blood-pressure, blood-count and liver-kidney blocks", loc="left", fontsize=11)
rr = {"glucose/hba1c": P.glucose_mgdl.corr(P.hba1c_pct), "sbp/dbp": P.sbp_mmhg.corr(P.dbp_mmhg),
      "glucose/glucose_mmol": P.glucose_mgdl.corr(P.glucose_mmol), "chol/ldl_calc": P.chol_total_mgdl.corr(P.ldl_calc_mgdl),
      "creatinine/egfr": P.creatinine_mgdl.corr(P.egfr)}
finish(fig, "partC_3.png",
       "Supports: choosing which columns go into PCA and a model. 24 columns is 576 cells, more colour than a reader can compare, "
       "so I (1) kept the lower triangle only, (2) ordered columns by clustering so blocks show, (3) printed a number only where "
       "|r| >= 0.5. I LEFT OUT the three derived columns (glucose_mmol, ldl_calc_mgdl, egfr): each is arithmetic on a column that is already "
       f"here, so their pairs are a restatement, not an agreement (glucose/glucose_mmol r = {rr['glucose/glucose_mmol']:.6f}; "
       f"chol/ldl_calc {rr['chol/ldl_calc']:.4f}; creatinine/egfr {rr['creatinine/egfr']:+.4f}).",
       f"{SRC}. n = 9,000; correlations are pairwise-complete on UN-imputed data (hba1c_pct has 6,445 usable rows, so r(glucose, hba1c) = "
       f"{rr['glucose/hba1c']:+.4f}; median-filling hba1c first would show +0.7552 and drop the count of pairs above 0.8). "
       f"r(sbp, dbp) = {rr['sbp/dbp']:+.4f}. Pairs |r| >= 0.8 drawn: " + ", ".join(f"{a}/{b} {v:+.2f}" for a, b, v in strong)
       + ". Columns ordered by average-linkage clustering on 1 - |r|. Diverging palette RdBu_r, symmetric about 0. Outcome columns "
       "(diagnosis, meds_dispensed, questionnaire_arm) and instrument columns are not in the figure.")
print("fig3 strong pairs:", [(a, b, round(v, 3)) for a, b, v in strong])

# ================================================================ figure 4: the map
R["rate"] = R.diagnosed / R.screened * 100
rate = R.set_index("code").rate.to_dict()
top_cnt = R.nlargest(3, "diagnosed").code.tolist()
top_rate = R.nlargest(3, "rate").code.tolist()
both = sorted(set(top_cnt) & set(top_rate))
r_cnt = float(np.corrcoef(R.diagnosed, R.population)[0, 1])
r_rate = float(np.corrcoef(R.rate, R.population)[0, 1])
pooled = R.diagnosed.sum() / R.screened.sum() * 100
fig, ax = plt.subplots(figsize=(8.4, 6.8))
edges = geolib.choropleth(ax, feats, rate, scheme="natural", k=5, projection="equal_area",
                          legend_title="positive screens per 100 people\nscreened (programme totals,\nwhole drive)",
                          legend_loc="center left", legend_anchor=(1.0, 0.62), fmt="{:.1f}")
lat_ts = geolib._collection_lat_ts(feats)
name = R.set_index("code").district.to_dict()
for ftr in feats:
    c = ftr["code"]
    if c in top_rate:
        px, py = geolib.equal_area_xy(*zip(*[geolib.representative_point(ftr["ring"])]), lat_ts=lat_ts)
        ax.text(px[0], py[0], f"{c}\n{rate[c]:.1f}", ha="center", va="center", fontsize=8, fontweight="bold", color="white")
leg_classes = ax.get_legend()
from matplotlib.patches import Polygon as MplPolygon
for ftr in feats:                                   # project with the WHOLE collection's lat_ts, not a subset's
    if ftr["code"] in top_cnt:
        xx, yy = geolib._project_ring(list(ftr["ring"]), "equal_area", lat_ts)
        ax.add_patch(MplPolygon(np.column_stack([xx, yy]), closed=True, fill=False, ec=INK, lw=2.6, zorder=6))
ax.legend(handles=[Line2D([0], [0], color=INK, lw=2.4, label="black outline = top 3 by raw COUNT of positives")],
          loc="lower left", bbox_to_anchor=(1.0, 0.12), fontsize=8.5, frameon=False)
if leg_classes is not None:
    ax.add_artist(leg_classes)
ax.set_title(f"Positive rate runs {R.rate.min():.1f}% to {R.rate.max():.1f}% (pooled {pooled:.2f}%);\n"
             "a count map would send the six clinics somewhere else entirely", loc="left", fontsize=11)
finish(fig, "partC_4.png",
       f"Supports: where the next six clinics go. By RATE the top three are {', '.join(f'{c} {name[c]}' for c in top_rate)}; by raw COUNT they are "
       f"{', '.join(f'{c} {name[c]}' for c in top_cnt)}. They share {len(both)} districts, because the count of positives tracks population "
       f"(r = {r_cnt:+.3f}) while the rate does not (r = {r_rate:+.3f}). I recommend ranking on the rate, with the screening coverage caveat in the note.",
       f"{SRC}. Unit: positive screens per 100 people SCREENED in the district over the whole drive (register columns diagnosed / screened; "
       f"the panel sample is not used here). Pooled rate {pooled:.2f}% = sum(diagnosed)/sum(screened); the mean of the 24 district rates is "
       f"{R.rate.mean():.2f}%, which is not the pooled rate. Classes: Jenks natural breaks, k = 5, edges "
       f"{', '.join(f'{e:.1f}' for e in edges)}, GVF {geolib.gvf(list(rate.values()), edges):.2f}. Equal-area projection. Register row D00 removed; "
       "d13 and D 20 repaired. Screened people are 2.6% to 6.1% of residents, so a rate describes the screened, not the district.")
print("fig4: top count", top_cnt, "top rate", top_rate, "overlap", both, "r", round(r_cnt, 4), round(r_rate, 4), "edges", [round(e, 2) for e in edges])
fl = geolib.funnel_limits(R.screened, pooled, per=100)
R2 = R.sort_values("screened").reset_index(drop=True)
outside = int(((R2.rate < fl.lo) | (R2.rate > fl.hi)).sum())
print(f"funnel: {outside} of 24 districts outside the 95% Poisson limits (at these sample sizes the limits are tight)")

# ============================================ the colour check, appended to the audit
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    hexes = S
    for kind in ("deutan", "protan", "tritan"):
        vizlib.cvd_report(hexes, kind)
        i, j, a, b, de = vizlib.worst_pair(hexes, kind)
        print(f"  worst pair under {kind}: S{i}/S{j} dE {de:.1f}  {vizlib.verdict(de)}")
    i, j, a, b, de = vizlib.worst_pair(hexes)
    print(f"  worst pair, normal vision: S{i}/S{j} dE {de:.1f}  {vizlib.verdict(de)}")
    ends = [matplotlib.colors.to_hex(plt.get_cmap(PALETTE["diverging"])(v)) for v in (0.05, 0.95)]
    print("  heatmap diverging endpoints", ends)
    for kind in ("deutan", "protan"):
        i, j, a, b, de = vizlib.worst_pair(ends, kind)
        print(f"  heatmap endpoints under {kind}: dE {de:.1f}  {vizlib.verdict(de)}")
sec = ("\n" + "=" * 78 + "\nTASK C: palette check (vizlib.cvd_report / worst_pair)\n" + "=" * 78 + "\n"
       "Scatter groups use the course 3-slot palette " + str(S) + " AND three marker shapes (o, s, ^), so identity is never colour alone.\n"
       + buf.getvalue()
       + "Map and heatmap encode a QUANTITY by lightness (Blues / RdBu_r), never by categorical hue; no rainbow anywhere.\n"
       "The reversal figure's three groups are also directly labelled on the lines.\n")
audit = os.path.join(HERE, "partA_audit.txt")
txt = open(audit).read() if os.path.exists(audit) else ""
cut = txt.find("\n" + "=" * 78 + "\nTASK C:")
txt = txt[:cut] if cut >= 0 else txt
open(audit, "w").write(txt.rstrip("\n") + "\n" + sec)
print(sec)
