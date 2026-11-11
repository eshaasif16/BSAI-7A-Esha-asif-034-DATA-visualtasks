"""
partB_charts.py  -  Week 7, Task B: the static spine, four charts, four questions

    python3 partA_process.py     # first, to make clean/
    python3 partB_charts.py

    partB_1.png   TREND         Is service getting better or worse?     (daily returns, time axis)
    partB_2.png   COMPOSITION   Is the fare box recovering, and from what?   (fare table, part-to-whole)
    partB_3.png   MAP           Where is transit used most per resident?  (register, normalised)
    partB_4.png   RELATIONSHIP  Are the crowded routes the late ones?     (route table)

Every chart says in its caption which decision it supports, and carries every
parameter that changed the picture on the figure itself.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import geolib
import vizlib
from vizlib import PALETTE, MARKERS

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "clean")
DATA = os.path.join(HERE, "data")

vizlib.style_defaults()

# One meaning per channel, on every chart in this folder: hue = mode.
MODES = ["Metro", "BRT", "Bus", "Ferry"]
MODE_COLOUR = dict(zip(MODES, PALETTE["series"] + [PALETTE["series_4th"]]))
MODE_MARKER = dict(zip(MODES, MARKERS))
INK, SOFT, MUTED, GRID = PALETTE["ink"], PALETTE["ink_soft"], PALETTE["muted"], PALETTE["grid"]


def save_fig(fig, path, note=None):
    """vizlib.save_fig, with the source note wrapped to the figure's width so a long note
    cannot stretch the saved canvas sideways."""
    import textwrap
    if note:
        w = int(fig.get_figwidth() * 17)
        note = "\n".join(textwrap.fill(p, w) for p in note.split("\n"))
    return vizlib.save_fig(fig, path, note=note)


def title_block(fig, title, caption, y=0.995):
    """Finding in the title position, then the one-line decision caption."""
    n = title.count("\n") + 1
    fig.text(0.01, y, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, y - (0.060 + 0.050 * (n - 1)) * (5.2 / fig.get_figheight()) , caption,
             ha="left", va="top", fontsize=9, style="italic", color=SOFT)


# ================================================================ data
day = pd.read_csv(os.path.join(CLEAN, "ridership_daily_clean.csv"), parse_dates=["date"])
cal = pd.read_csv(os.path.join(CLEAN, "ridership_calendar.csv"), parse_dates=["date"])
fare = pd.read_csv(os.path.join(CLEAN, "fare_parts.csv"))
reg = pd.read_csv(os.path.join(CLEAN, "district_transit_clean.csv"))
rte = pd.read_csv(os.path.join(CLEAN, "routes_clean.csv"))
feats = geolib.read_geojson(os.path.join(DATA, "regions.geojson"))


# ============================================================ B1  TREND
def chart_1():
    """Monthly on-time rate by mode: a ratio of sums, never a mean of daily %."""
    ok = day[day.on_time_valid].copy()
    ok["month"] = ok.date.dt.to_period("M")
    g = ok.groupby(["month", "mode"])[["trips_on_time", "trips_operated"]].sum()
    rate = (g.trips_on_time / g.trips_operated * 100).unstack()[MODES]
    filed = (cal[cal.filed].assign(month=lambda x: x.date.dt.to_period("M"))
             .groupby(["month", "mode"]).size().unstack()[MODES])
    x = rate.index.to_timestamp()
    complete = rate.index <= pd.Period("2026-08")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(top=0.84, bottom=0.16, right=0.86)
    # the two quarters the headline compares, so chart and screen agree
    for q0, q1, lab in [("2025-04-01", "2025-06-30", "2025 Q2"),
                        ("2026-04-01", "2026-06-30", "2026 Q2")]:
        ax.axvspan(pd.Timestamp(q0), pd.Timestamp(q1), color=GRID, alpha=0.65, lw=0, zorder=0)
        ax.text(pd.Timestamp(q0) + (pd.Timestamp(q1) - pd.Timestamp(q0)) / 2, 100.4, lab,
                ha="center", va="bottom", fontsize=8, color=SOFT)
    for m in MODES:
        c, mk = MODE_COLOUR[m], MODE_MARKER[m]
        ax.plot(x[complete], rate[m][complete], color=c, marker=mk, ms=4.5, lw=1.9,
                markeredgecolor=PALETTE["surface"], markeredgewidth=0.6)
        # September 2026 is a partial month: hollow marker, dashed joint
        ax.plot(x[~complete], rate[m][~complete], color=c, marker=mk, ms=5.5, lw=0,
                markerfacecolor="white", markeredgewidth=1.4)
        ax.plot([x[complete][-1], x[~complete][0]], [rate[m][complete].iloc[-1], rate[m][~complete].iloc[0]],
                color=c, lw=1.2, ls=(0, (2, 2)))
        first, last = rate[m][complete].iloc[0], rate[m][complete].iloc[-1]
        ax.text(x[~complete][0] + pd.Timedelta(days=12), rate[m].iloc[-1],
                f"{m}  {first:.1f} → {last:.1f}", color=c, va="center", fontsize=9, fontweight="bold")
    # the one place a reader should look twice: Metro's 14 missing days
    feb = pd.Period("2026-02")
    ax.annotate(f"Metro Feb 2026 rests on {int(filed.loc[feb, 'Metro'])} of 28 days\n(14 days unfiled, not zero)",
                xy=(feb.to_timestamp(), rate.loc[feb, "Metro"]), xytext=(pd.Timestamp("2025-11-15"), 91.2),
                fontsize=8, color=SOFT, ha="center",
                arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8))
    ax.annotate("Sep 2026: partial\n(Bus, Ferry stopped filing 21 Sep)\nhollow = not comparable",
                xy=(x[~complete][0], rate["Bus"].iloc[-1] - 0.5), xytext=(pd.Timestamp("2026-07-10"), 67.2),
                fontsize=8, color=SOFT, ha="center",
                arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8))
    ax.set_ylim(64, 100)
    ax.set_xlim(pd.Timestamp("2025-03-10"), pd.Timestamp("2026-10-15"))
    ax.set_ylabel("departures on time, % of departures run")
    ax.set_xlabel("month of departure (2025-04 → 2026-08 complete; 2026-09 partial)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[4, 7, 10, 1]))
    d0 = rate.iloc[0]
    d1 = rate[complete].iloc[-1]
    chg = {m: d1[m] - d0[m] for m in MODES}
    title_block(fig, "Every mode ran slightly later in Aug 2026 than in Apr 2025: "
                     + ", ".join(f"{m} {chg[m]:+.1f}" for m in MODES) + " pts",
                "Decision supported: whether to believe the Authority's \"punctuality is improving\" before the board repeats it.")
    out = save_fig(
        fig, os.path.join(HERE, "partB_1.png"),
        note=("Unit: departures (a departure is neither a boarding nor a journey). Aggregation: monthly sum of trips_on_time ÷ sum of trips_operated, "
              "per mode (a ratio of sums, not a mean of daily %).\n"
              "Window: 2025-04 to 2026-08 complete; shaded = the two quarters the headline compares. Excluded: 30 re-submitted rows, "
              "7 rows with on-time > operated (on-time set to missing). Unfiled days stay missing, not zero.\n"
              "Y axis starts at 64 (lines, not bars); the differences are 1-2 points, so read the labelled values. Source: ridership_daily.csv, "
              "cleaned by partA_process.py. Synthetic data, CDB601220 Week 7."))
    plt.close(fig)
    return out, rate


# ===================================================== B2  COMPOSITION
def chart_2():
    """Share of journeys vs share of revenue, by mode, first vs last complete month."""
    f = fare[~fare.partial_period]
    first, last = f.month.min(), f.month.max()
    sh = {}
    for label, col in [("Journeys", "trips"), ("Revenue", "revenue_pkr")]:
        for mth in (first, last):
            s = f[f.month == mth].groupby("mode")[col].sum()
            sh[(label, mth)] = (s / s.sum() * 100)[MODES]
    rows = [("Journeys", first), ("Journeys", last), ("Revenue", first), ("Revenue", last)]
    ylab = [f"{k} in {m}" for k, m in rows]

    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.subplots_adjust(top=0.76, bottom=0.25, left=0.20, right=0.97)
    ypos = np.array([3.0, 2.0, 0.85, -0.15])
    for yp, key in zip(ypos, rows):
        left = 0.0
        for m in MODES:
            w = sh[key][m]
            ax.barh(yp, w, left=left, height=0.62, color=MODE_COLOUR[m],
                    edgecolor=PALETTE["surface"], linewidth=1.2, zorder=3)
            txt = f"{w:.1f}%"
            if w >= 7:
                ax.text(left + w / 2, yp, txt, ha="center", va="center", fontsize=9,
                        fontweight="bold", color="white")
            elif key == rows[0]:      # narrow Ferry segment: name and value together, in its own colour
                ax.text(left + w / 2, yp + 0.40, f"Ferry {txt}", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold", color=MODE_COLOUR[m])
            else:                     # too narrow to print inside: value above the segment
                ax.text(left + w / 2, yp + 0.40, txt, ha="center", va="bottom",
                        fontsize=8, color=INK)
            if key == rows[0] and m != "Ferry":
                ax.text(left + w / 2, yp + 0.40, m, ha="center", va="bottom",
                        fontsize=9, fontweight="bold", color=MODE_COLOUR[m])
            left += w
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylab)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.65, 3.95)
    ax.set_xlabel("share of the total, % (each bar adds to 100)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axhline(1.43, color=GRID, lw=1.2, zorder=1)

    t = f.groupby("month")[["trips", "revenue_pkr"]].sum()
    dj = (t.trips.iloc[-1] / t.trips.iloc[0] - 1) * 100
    dr = (t.revenue_pkr.iloc[-1] / t.revenue_pkr.iloc[0] - 1) * 100
    title_block(fig, "Metro now carries half the journeys and earns 59% of the revenue; "
                     "Bus fell from 43% to 23% of journeys",
                f"Decision supported: whether to budget the +{dr:.0f}% revenue as pricing power or as a Metro mix effect. "
                f"I drew BOTH shares, because the finance director will quote whichever he sees.")
    out = save_fig(
        fig, os.path.join(HERE, "partB_2.png"),
        note=(f"Unit: journeys (fare-system trips, transfer-linked) and PKR. NOT boardings: about 1.3 boardings occur per journey, so these never share an axis with ridership_daily.\n"
              f"Parts only: the 72 'All tickets' subtotal rows are removed (adding them gives exactly 200%). Compared: {first} vs {last}, the first and last complete months "
              f"(journeys {dj:+.1f}%, revenue {dr:+.1f}%).\n"
              f"Excluded: 2026-09 (not shown to be a whole month). No 'Other' bucket: four modes, all drawn. Source: fare_revenue.csv, cleaned by partA_process.py. "
              f"Synthetic data, CDB601220 Week 7."))
    plt.close(fig)
    return out, sh


# ================================================================ B3  MAP
def chart_3():
    """Boardings per 1,000 residents, Jenks classes, equal-area projection."""
    rate = (reg.set_index("code").boardings_annual / reg.set_index("code").population * 1000)
    vals = {c: float(rate[c]) for c in rate.index}
    fig = plt.figure(figsize=(10, 7.4))
    ax = fig.add_axes([0.03, 0.13, 0.36, 0.70])
    edges = geolib.choropleth(
        ax, feats, vals, scheme="natural", k=5, projection="equal_area",
        legend_title="boardings per 1,000 residents\nper year (Jenks classes)",
        legend_loc="upper left", legend_anchor=(1.75, 1.0), fmt="{:,.0f}")
    gain = geolib.gvf(np.array(list(vals.values())), edges)
    # label the three highest rates, and nothing else; the districts are
    # narrow strips, so the label sits beside the map on a leader line
    top = rate.sort_values(ascending=False).head(3).index.tolist()
    lat_ts = geolib._collection_lat_ts(feats)
    for f in feats:
        if f["code"] in top:
            px, py = geolib.representative_point(f["ring"])
            x, y = geolib.equal_area_xy([px], [py], lat_ts=lat_ts)
            ax.plot(x, y, marker="o", ms=4.5, mfc=INK, mec="white", mew=1.0, ls="none", zorder=6)
            off = {"D21": (140, 0), "D12": (110, 55), "D09": (170, -55)}[f["code"]]
            ax.annotate(f"{f['code']} {f['name']}\n{rate[f['code']]:,.0f} per 1,000", (x[0], y[0]),
                        xytext=off, textcoords="offset points", fontsize=9, fontweight="bold",
                        color=INK, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.9, shrinkB=3))
    fig.text(0.50, 0.32, f"Class breaks printed:\n{', '.join(f'{e:,.0f}' for e in edges)}\n"
             f"(goodness of variance fit {gain:.2f})\n\nNational pooled rate: "
             f"{reg.boardings_annual.sum() / reg.population.sum() * 1000:,.0f}\nper 1,000 residents.\n\n"
             f"Range across the 24: {rate.min():,.0f} (D20)\nto {rate.max():,.0f} (D12), "
             f"{rate.max() / rate.min():.1f} times as high.",
             fontsize=8.5, color=SOFT, va="top")
    title_block(fig, "Per resident, transit is used most in D12, D21 and D09 — not in the biggest districts",
                "Decision supported: which districts to put at the front of the queue for the next corridor (use per head, not size of district).")
    out = save_fig(
        fig, os.path.join(HERE, "partB_3.png"),
        note=("Denominator in words: boardings attributed to each district over the 12 months to 2026-08-31, divided by that district's resident population, times 1,000. "
              "Unit: boardings (not journeys).\n"
              "A count map of these boardings would be a population map (r = +0.945 with population; the rate has r = +0.249). Boardings are counted where people board, "
              "so a hub district can exceed what its own residents ride.\n"
              "Excluded: register row D00 (Qilabad Capital Territory), a sub-area inside D17 whose boardings would be counted twice. No district suppressed or merged. "
              "Equal-area projection (geolib.equal_area_xy). Source: district_transit.csv, cleaned. Synthetic data, CDB601220 Week 7."))
    plt.close(fig)
    return out, edges, rate


# ============================================================ B4  RELATIONSHIP
def chart_4():
    """Crowding vs punctuality by route: the pooled slope and the within-mode slopes disagree."""
    r = rte.dropna(subset=["punctuality_pct"]).copy()
    missing = rte[rte.punctuality_pct.isna()].route_id.tolist()
    pooled = r.crowding_index.corr(r.punctuality_pct)
    fig, ax = plt.subplots(figsize=(10, 6.0))
    fig.subplots_adjust(top=0.80, bottom=0.20, right=0.84)
    ax.axvline(1.0, color=SOFT, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(1.005, 63.3, "at capacity (1.0)", fontsize=8, color=SOFT, rotation=90, va="bottom", ha="left")
    # pooled line first, in grey: the thing a reader would quote
    b1, b0 = np.polyfit(r.crowding_index, r.punctuality_pct, 1)
    xs = np.array([r.crowding_index.min(), r.crowding_index.max()])
    ax.plot(xs, b0 + b1 * xs, color=MUTED, lw=1.6, ls=(0, (5, 3)), zorder=2)
    ax.text(0.53, 60.3, f"dashed grey: all {len(r)} routes pooled, r = {pooled:+.2f}", fontsize=8.5,
            color=SOFT, ha="left", va="bottom")
    notes = {}
    for m in MODES:
        g = r[r["mode"] == m]
        ax.scatter(g.crowding_index, g.punctuality_pct, s=44, color=MODE_COLOUR[m], marker=MODE_MARKER[m],
                   edgecolor=PALETTE["surface"], linewidth=0.7, zorder=4)
        rr = g.crowding_index.corr(g.punctuality_pct)
        notes[m] = (len(g), rr)
        if len(g) >= 3:
            s, i = np.polyfit(g.crowding_index, g.punctuality_pct, 1)
            xg = np.array([g.crowding_index.min(), g.crowding_index.max()])
            ax.plot(xg, i + s * xg, color=MODE_COLOUR[m], lw=1.5, zorder=3)
        # direct label at the end of each group, with n and its own r
        xe = g.crowding_index.max()
        ye = g.loc[g.crowding_index.idxmax(), "punctuality_pct"]
        px, py = {"Metro": (xe + 0.03, ye - 0.3), "BRT": (xe + 0.02, ye), "Bus": (xe + 0.02, ye - 0.3),
                  "Ferry": (0.50, 85.0)}[m]
        ax.text(px, py, f"{m}  (n={len(g)}, r = {rr:+.2f})", color=MODE_COLOUR[m],
                fontsize=9, fontweight="bold", va="center", ha="left")
    ax.set_xlim(0.35, 1.5)
    ax.set_ylim(60, 101)
    ax.set_xlabel("crowding index: peak-hour passengers ÷ seated-plus-standing capacity (route level)")
    ax.set_ylabel("departures on time, % (route, AVL feed)")
    title_block(fig, "Pooled, crowded routes look punctual; inside Metro, BRT and Ferry the more\n"
                     "crowded routes are the later ones",
                "Decision supported: judge a route against its own mode, never against the whole network (and treat n = 3 to 6 per mode as a lead, not proof).")
    out = save_fig(
        fig, os.path.join(HERE, "partB_4.png"),
        note=(f"Unit: routes (each plotted once). Plotted: {len(r)} of 36 routes; not plotted because punctuality is an operator code (999) and set to missing: {', '.join(missing)}.\n"
              "Lines are least-squares fits drawn only for modes with 3+ routes; r is the Pearson correlation within each group. The pooled r is driven by the mode gap "
              "(Metro and BRT are both more crowded and more punctual than Bus).\n"
              "Identity is carried by colour AND marker shape AND a direct label. Source: routes.csv, cleaned by partA_process.py. Synthetic data, CDB601220 Week 7."))
    plt.close(fig)
    return out, pooled, notes


if __name__ == "__main__":
    o1, rate = chart_1()
    first = rate.iloc[0]
    last = rate[rate.index <= pd.Period("2026-08")].iloc[-1]
    print(f"{o1}\n  on-time Apr 2025 -> Aug 2026: " + ", ".join(f"{m} {first[m]:.1f}->{last[m]:.1f} ({last[m] - first[m]:+.1f})" for m in MODES))
    o2, sh = chart_2()
    print(o2)
    for k, v in sh.items():
        print("  ", k, v.round(1).to_dict())
    o3, edges, rate3 = chart_3()
    print(o3, "\n  class breaks:", [round(e) for e in edges])
    o4, pooled, notes = chart_4()
    print(o4, f"\n  pooled r {pooled:+.2f};", {m: (n, round(r, 2)) for m, (n, r) in notes.items()})
