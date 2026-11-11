"""
partD_screen.py  -  Week 7, Task D: the one screen

    python3 partA_process.py
    python3 partD_screen.py          # writes partD_screen.png and appends the channel plan + cvd_report to partA_audit.txt

Six panels, read in this order (the small numbers in the corners):

    1  the headline tile      the Authority's number, said once, with the correction beside it
    2  every mode, one by one  the headline is not real: all four modes fell
    3  the mix                 why it rose anyway: the Metro ran twice the share of departures
    4  the map                 where use per resident is highest (the corridor question)
    5  revenue vs journeys     the fare-box question, as two percentage changes from zero
    6  fare per journey        and why: more Metro journeys, not higher fares

The order in one sentence: the Secretary reads panel 1 and learns the headline is a mix
effect; panels 2-3 show it; panel 4 answers "where"; panels 5-6 answer "is the fare box recovering".
"""
from __future__ import annotations

import contextlib
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dashlib
import geolib
import vizlib
from vizlib import PALETTE, MARKERS

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "clean")
DATA = os.path.join(HERE, "data")
vizlib.style_defaults()

MODES = ["Metro", "BRT", "Bus", "Ferry"]
MODE_COLOUR = dict(zip(MODES, PALETTE["series"] + [PALETTE["series_4th"]]))
MODE_MARKER = dict(zip(MODES, MARKERS))
INK, SOFT, MUTED, GRID, SURF = (PALETTE[k] for k in ("ink", "ink_soft", "muted", "grid", "surface"))

def save_fig(fig, path, note=None):
    """vizlib.save_fig, with the source note wrapped to the figure's width so a long note
    cannot stretch the saved canvas sideways."""
    import textwrap
    if note:
        w = int(fig.get_figwidth() * 17)
        note = "\n".join(textwrap.fill(p, w) for p in note.split("\n"))
    return vizlib.save_fig(fig, path, note=note)


# ------------------------------------------------------------------ data
day = pd.read_csv(os.path.join(CLEAN, "ridership_daily_clean.csv"), parse_dates=["date"])
fare = pd.read_csv(os.path.join(CLEAN, "fare_parts.csv"))
reg = pd.read_csv(os.path.join(CLEAN, "district_transit_clean.csv"))
feats = geolib.read_geojson(os.path.join(DATA, "regions.geojson"))

# the window: the two complete quarters the Authority's headline compares
Q0, Q1 = ("2025-04-01", "2025-06-30"), ("2026-04-01", "2026-06-30")
ok = day[day.on_time_valid]                       # numerator and denominator from the same rows
before = ok[(ok.date >= Q0[0]) & (ok.date <= Q0[1])]
after = ok[(ok.date >= Q1[0]) & (ok.date <= Q1[1])]
dec = dashlib.rate_decomposition(before, after, "mode", "trips_on_time", "trips_operated")
G = dec["groups"].loc[MODES]
assert dec["reversal"], "the reversal is the finding this screen is built on"
assert abs(dec["within"] + dec["mix"] - dec["change"]) < 1e-9

# robustness: other sensible windows, so the finding is not an artefact of the quarters
def window_change(a, b):
    d = dashlib.rate_decomposition(ok[(ok.date >= a[0]) & (ok.date <= a[1])],
                                   ok[(ok.date >= b[0]) & (ok.date <= b[1])],
                                   "mode", "trips_on_time", "trips_operated")
    return d
rob3 = window_change(("2025-04-01", "2025-06-30"), ("2026-06-01", "2026-08-31"))
rob6 = window_change(("2025-04-01", "2025-09-30"), ("2026-03-01", "2026-08-31"))

# fares: complete months only
fc = fare[~fare.partial_period]
M0, M1 = fc.month.min(), fc.month.max()
fa = fc[fc.month == M0].groupby("mode")[["revenue_pkr", "trips"]].sum().reset_index()
fb = fc[fc.month == M1].groupby("mode")[["revenue_pkr", "trips"]].sum().reset_index()
fdec = dashlib.rate_decomposition(fa, fb, "mode", "revenue_pkr", "trips", per=1.0)
FG = fdec["groups"].loc[MODES]
tot = fc.groupby("month")[["trips", "revenue_pkr"]].sum()
d_trips = (tot.trips.iloc[-1] / tot.trips.iloc[0] - 1) * 100
d_rev = (tot.revenue_pkr.iloc[-1] / tot.revenue_pkr.iloc[0] - 1) * 100
d_yield = (fdec["rate_after"] / fdec["rate_before"] - 1) * 100

rate = reg.set_index("code").boardings_annual / reg.set_index("code").population * 1000
vals = {c: float(v) for c, v in rate.items()}


# ----------------------------------------------------------------- helpers
def panel_title(ax, text):
    ax.set_title(text, fontsize=10, fontweight="bold", loc="left", pad=8)


def arrow_rows(ax, frame, order, fmt, per_label, suffix=""):
    """One arrow per mode from earlier value to later value. Tail marker = the mode's own
    shape, so identity is colour + shape + the label. Values sit in a column on the right."""
    ys = np.arange(len(order))[::-1].astype(float)
    for y, m in zip(ys, order):
        b, a = frame.loc[m, "rate_before"], frame.loc[m, "rate_after"]
        c = MODE_COLOUR[m]
        ax.annotate("", xy=(a, y), xytext=(b, y),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, mutation_scale=13,
                                    shrinkA=0, shrinkB=0), zorder=3)
        ax.scatter([b], [y], s=62, color=c, marker=MODE_MARKER[m], edgecolor=SURF,
                   linewidth=0.8, zorder=4)
        ax.text(1.03, y, per_label(b, a), transform=ax.get_yaxis_transform(), fontsize=8.5,
                va="center", color=INK, fontweight="bold" if m != "x" else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels(order)
    for t, m in zip(ax.get_yticklabels(), order):
        t.set_color(MODE_COLOUR[m]); t.set_fontweight("bold"); t.set_fontsize(9)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    return ys


# ----------------------------------------------------------------- figure
fig = plt.figure(figsize=(16, 9.8))
H1 = ("Punctuality did not improve: every mode ran later, and the network average rose only because "
      "the Metro now runs twice its share of departures")
SF = ("Service: departures (not boardings, not journeys), complete quarters 2025 Q2 vs 2026 Q2, on-time % = on-time ÷ run, a ratio of sums.   "
      "Corridor: boardings per 1,000 residents, 12 months to 2026-08-31.\n"
      "Fares: journeys and PKR (a journey is not a boarding: about 1.3 boardings per journey), complete months "
      f"{M0} vs {M1}.   Three units, never added, never on one axis.   Synthetic data, CDB601220 Week 7.")
axd = dashboard_grid = dashlib.dashboard_grid(
    fig, [["kpi", "reversal", "mix"], ["map", "growth", "yield"]],
    headline=H1, standfirst=SF, order=["kpi", "reversal", "mix", "map", "growth", "yield"],
    height_ratios=[1.0, 1.12], width_ratios=[1.0, 1.08, 1.08], hspace=0.46, wspace=0.50, top=0.865)
fig.subplots_adjust(left=0.05, right=0.965, bottom=0.10)

# ---- 1  the headline tile --------------------------------------------------
ax = axd["kpi"]
dashlib.kpi_tile(ax, "network on-time, 2026 Q2 (published headline)", dec["rate_after"],
                 delta=None, fmt="{:.2f}%")
ax.text(0.0, 0.43, f"▲ {dec['change']:+.2f} pts vs 2025 Q2: the Authority's number", fontsize=9.5,
        fontweight="bold", color=SOFT, va="top")
ax.text(0.0, 0.31, "But it is not real.", fontsize=11, fontweight="bold", color=INK, va="top")
ax.text(0.0, 0.215,
        f"Inside the modes: ▼ {dec['within']:+.2f} pts (all four fell).\n"
        f"From the mix of departures: ▲ {dec['mix']:+.2f} pts.\n"
        f"The two add to {dec['change']:+.2f}. Nothing got better at running buses;\n"
        f"fewer buses were run.", fontsize=8.8, color=INK, va="top", linespacing=1.45)

# ---- 2  every mode, one by one --------------------------------------------
ax = axd["reversal"]
xs = [0, 1]
for m in MODES:
    r0, r1 = G.loc[m, "rate_before"], G.loc[m, "rate_after"]
    ax.plot(xs, [r0, r1], color=MODE_COLOUR[m], lw=2.2, marker=MODE_MARKER[m], ms=7,
            markeredgecolor=SURF, markeredgewidth=0.8, zorder=3)
    ax.text(1.06, r1 - (0.6 if m == "Ferry" else 0), f"{m}  {r1:.2f}  ({r1 - r0:+.2f})", color=MODE_COLOUR[m], fontsize=8.5,
            fontweight="bold", va="center")
    ax.text(-0.06, r0, f"{r0:.2f}", color=MODE_COLOUR[m], fontsize=8.5, ha="right", va="center")
r0, r1 = dec["rate_before"], dec["rate_after"]
ax.plot(xs, [r0, r1], color=SOFT, lw=2.0, ls=(0, (4, 3)), marker="o", ms=6, mfc=SURF,
        markeredgecolor=SOFT, markeredgewidth=1.4, zorder=2)
ax.text(1.06, r1 + 1.1, f"Network  {r1:.2f}  ({r1 - r0:+.2f})", color=SOFT, fontsize=8.5,
        fontweight="bold", va="center")
ax.text(-0.06, r0 - 0.4, f"{r0:.2f}", color=SOFT, fontsize=8.5, ha="right", va="center")
ax.set_xlim(-0.5, 1.95)
ax.set_ylim(68, 99)
ax.set_xticks(xs)
ax.set_xticklabels(["2025 Q2", "2026 Q2"], fontsize=9)
ax.set_ylabel("departures on time, % of run", fontsize=8.5)
ax.grid(axis="x", visible=False)
panel_title(ax, "The network line rose.\nEvery mode's own line fell.")

# ---- 3  the mix -------------------------------------------------------------
ax = axd["mix"]
S = G[["share_before", "share_after"]].rename(columns={"share_before": "rate_before", "share_after": "rate_after"})
arrow_rows(ax, S, MODES, "{:.1f}", lambda b, a: f"{b:.1f} → {a:.1f}%")
ax.set_xlim(0, 85)
ax.set_xlabel("share of all departures run, %  (arrow = 2025 Q2 → 2026 Q2)", fontsize=8.5)
panel_title(ax, "Why it rose: Metro doubled its share\nof departures, Bus gave up 14 points")

# ---- 4  the map ----------------------------------------------------------------
ax = axd["map"]
edges = geolib.choropleth(ax, feats, vals, scheme="natural", k=5, cmap="Greys", projection="equal_area",
                          legend_title="boardings per 1,000\nresidents per year", fmt="{:,.0f}",
                          legend_loc="lower left", legend_anchor=(1.12, 0.0))
lat_ts = geolib._collection_lat_ts(feats)
top3 = rate.sort_values(ascending=False).head(3).index.tolist()
offs = {"D21": (78, 6), "D12": (70, 26), "D09": (96, -6)}
for f in feats:
    if f["code"] in top3:
        px, py = geolib.representative_point(f["ring"])
        x, y = geolib.equal_area_xy([px], [py], lat_ts=lat_ts)
        ax.plot(x, y, marker="o", ms=4, mfc=SURF, mec=INK, mew=1.2, ls="none", zorder=6)
        ax.annotate(f"{f['code']}  {rate[f['code']] / 1000:.1f}k", (x[0], y[0]), xytext=offs[f["code"]],
                    textcoords="offset points", fontsize=8.5, fontweight="bold", color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8, shrinkB=2))
panel_title(ax, "Where: use per resident peaks in D12, D21, D09\n(a count map would point at the biggest districts)")

# ---- 5  revenue vs journeys --------------------------------------------------
ax = axd["growth"]
names = ["Journeys", "Revenue", "Revenue per\njourney"]
vals5 = [d_trips, d_rev, d_yield]
ypos = np.array([2.0, 1.0, 0.0])
ax.barh(ypos, vals5, height=0.55, color=SOFT, zorder=3)
for y, v in zip(ypos, vals5):
    ax.text(v + 0.6, y, f"{v:+.1f}%", va="center", fontsize=10, fontweight="bold", color=INK)
ax.set_yticks(ypos)
ax.set_yticklabels(names, fontsize=9)
ax.set_xlim(0, 36)
ax.set_xlabel(f"change {M0} → {M1}, %  (journeys and PKR)", fontsize=8.5)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
panel_title(ax, f"Revenue grew {d_rev:.0f}%, journeys {d_trips:.0f}%:\nthe gap is fare per journey, panel 6 says why")

# ---- 6  fare per journey ------------------------------------------------------
ax = axd["yield"]
Y = FG[["rate_before", "rate_after"]]
arrow_rows(ax, Y, MODES, "{:.1f}", lambda b, a: f"{b:.1f} → {a:.1f}")
ny = -1.0
ax.annotate("", xy=(fdec["rate_after"], ny), xytext=(fdec["rate_before"], ny),
            arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=2.2, ls=(0, (4, 3)), mutation_scale=13,
                            shrinkA=0, shrinkB=0))
ax.scatter([fdec["rate_before"]], [ny], s=50, facecolor=SURF, edgecolor=SOFT, linewidth=1.4, zorder=4)
ax.text(1.03, ny, f"{fdec['rate_before']:.1f} → {fdec['rate_after']:.1f}", transform=ax.get_yaxis_transform(),
        fontsize=8.5, va="center", fontweight="bold", color=SOFT)
ax.set_yticks(list(ax.get_yticks()) + [ny])
ax.set_yticklabels(MODES + ["Network"])
for t in ax.get_yticklabels():
    t.set_color(MODE_COLOUR.get(t.get_text(), SOFT)); t.set_fontweight("bold"); t.set_fontsize(9)
ax.set_ylim(-1.6, 3.6)
ax.set_xlim(0, 80)
ax.set_xlabel("revenue per journey, PKR  (arrow = " + f"{M0} → {M1})", fontsize=8.5)
panel_title(ax, f"No mode's fare moved. The network's rose {fdec['change']:+.2f} PKR:\n"
                f"mix {fdec['mix']:+.2f}, fares within modes {fdec['within']:+.2f}")

# ------------------------------------------------------------------ export
_pal = [MODE_COLOUR[m] for m in MODES]
DE_DEUTAN = vizlib.worst_pair(_pal, "deutan")[4]
note = (
    f"Parameters. Punctuality: ratio of sums per mode and for the network (sum of trips_on_time ÷ sum of trips_operated), 2025-04-01…06-30 vs 2026-04-01…06-30; mix = share of trips_operated; "
    f"dashlib.rate_decomposition (Kitagawa, exact: within {dec['within']:+.2f} + mix {dec['mix']:+.2f} = {dec['change']:+.2f}). Same finding in other windows: first 3 vs last 3 complete months {rob3['change']:+.2f} pts "
    f"(all four modes down: {bool(rob3['reversal'])}); first 6 vs last 6 {rob6['change']:+.2f} (all down: {bool(rob6['reversal'])}).\n"
    f"Excluded: 30 re-submitted Bus rows; 7 rows with on-time > run (dropped from both numerator and denominator); unfiled days stay missing; September 2026 is partial and is not on this screen. "
    f"Map: {', '.join(f'{e:,.0f}' for e in edges)} = Jenks class breaks, equal-area projection, grey ramp so that hue stays reserved for mode; D00 excluded (inside D17).\n"
    f"Hue = mode on every panel (Metro blue, BRT orange, Bus green, Ferry pink; pink falls below 3:1 contrast and its worst colour-blind margin is ΔE {DE_DEUTAN:.1f}, so every mode is also marked by shape and a direct label). "
    f"Grey = network or aggregate. Bars start at zero. Sources: ridership_daily.csv, fare_revenue.csv, district_transit.csv, regions.geojson, cleaned by partA_process.py.")
out = save_fig(fig, os.path.join(HERE, "partD_screen.png"), note=note)
plt.close(fig)
print(f"wrote {os.path.basename(out)}")
print(f"headline {dec['rate_before']:.2f} -> {dec['rate_after']:.2f} ({dec['change']:+.2f}); within {dec['within']:+.2f}; mix {dec['mix']:+.2f}; reversal {dec['reversal']}")
print(G.round(2).to_string())
print(f"robustness: 3v3 {rob3['change']:+.2f} (reversal {rob3['reversal']}), 6v6 {rob6['change']:+.2f} (reversal {rob6['reversal']})")
print(f"fares {M0}->{M1}: journeys {d_trips:+.1f}%, revenue {d_rev:+.1f}%, per journey {d_yield:+.1f}%  within {fdec['within']:+.2f} mix {fdec['mix']:+.2f}")

# ---------------------------------------------------- the channel plan, audited
plan = [
    {"panel": "1 headline tile"},
    {"panel": "2 every mode", "x": "quarter", "y": "on_time_pct", "hue": "mode", "shape": "mode"},
    {"panel": "3 the mix", "x": "share_of_departures", "y": "mode", "hue": "mode", "shape": "mode"},
    {"panel": "4 map", "lightness": "boardings_per_1000_residents"},
    {"panel": "5 revenue vs journeys", "x": "pct_change", "y": "measure"},
    {"panel": "6 fare per journey", "x": "pkr_per_journey", "y": "mode", "hue": "mode", "shape": "mode"},
]
cc = dashlib.channel_conflicts(plan)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    print("=" * 78)
    print("9. TASK D: the channel plan and the palette (appended by partD_screen.py)")
    print("=" * 78)
    print("dashlib.channel_conflicts() on the six panels of partD_screen.png")
    print(f"  ok = {cc['ok']}   conflicts = {cc['conflicts']}")
    print(f"  redundant coding (deliberate, Week 2): {cc['redundant']}")
    print(f"  positional channels (reported, not flagged): {cc['positional']}")
    print("  channels in use: " + "; ".join(f"{k}: {v}" for k, v in cc["channels_used"].items()))
    print("  Not in the tool's vocabulary, so listed by hand: the network line is grey and dashed (an aggregate, "
          "never a mode);\n  the map's grey ramp is lightness, not hue, so the blue of Metro is never also the map's blue.")
    print()
    pal = [MODE_COLOUR[m] for m in MODES]
    print("vizlib.cvd_report() on the palette actually used (Metro, BRT, Bus, Ferry):")
    for kind in ("deutan", "protan", "tritan"):
        vizlib.cvd_report(pal, kind)
    print("\nworst pair over ALL pairs (every pair can sit side by side), OKLab dE x 100:")
    for kind in (None, "deutan", "protan", "tritan"):
        i, j, a, b, d = vizlib.worst_pair(pal, kind)
        print(f"  {kind or 'normal vision':<14} {MODES[i - 1]}/{MODES[j - 1]}  dE {d:5.1f}  {vizlib.verdict(d)}")
    print("\nReading: the three-colour core passes; the fourth colour (Ferry, pink) is the one that needs a second "
          "channel,\nand it has two: a marker shape (diamond) and a direct label on every panel that draws it.")
text = buf.getvalue()
print(text)
path = os.path.join(HERE, "partA_audit.txt")
with open(path, encoding="utf-8") as fh:
    body = fh.read()
for marker in ("\n(Task D's channel_conflicts()", "\n" + "=" * 78 + "\n9. TASK D"):
    k = body.find(marker)
    if k != -1:
        body = body[:k]
with open(path, "w", encoding="utf-8") as fh:
    fh.write(body.rstrip("\n") + "\n\n" + text)
print("appended the channel plan and cvd_report to partA_audit.txt")
