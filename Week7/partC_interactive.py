"""
partC_interactive.py  -  Week 7, Task C: Chart B4, made touchable

    python3 partC_interactive.py                 # headless: self-test + partC_default.png
    python3 partC_interactive.py --interactive   # the same figure in a window you can drag on

What you can do in the window
    * drag a rectangle on the scatter  -> those routes are selected; the map and
                                          the readout follow
    * tick / untick a mode (left box)  -> narrows the selection to those modes
    * Reset button, the R key, Esc, or a double-click on the scatter
                                       -> back to the default view (all routes, all modes)

It uses dashlib.LinkedBrush (plain matplotlib events, no browser, no install),
so Plotly is not needed. Without --interactive the script never opens a window:
it runs the brush through LinkedBrush.simulate(), asserts that the numbers the
readout shows are the numbers in the data, and writes
    partC_default.png          what a reader sees before touching anything
    partC_brushed_example.png  the same view after one simulated drag
The contract (what each control does and does not do) is partC_contract.md.
"""
from __future__ import annotations

import os
import sys

import matplotlib

INTERACTIVE = "--interactive" in sys.argv
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.widgets import Button, CheckButtons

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
INK, SOFT, MUTED, GRID = PALETTE["ink"], PALETTE["ink_soft"], PALETTE["muted"], PALETTE["grid"]

def save_fig(fig, path, note=None):
    """vizlib.save_fig, with the source note wrapped to the figure's width so a long note
    cannot stretch the saved canvas sideways."""
    import textwrap
    if note:
        w = int(fig.get_figwidth() * 17)
        note = "\n".join(textwrap.fill(p, w) for p in note.split("\n"))
    return vizlib.save_fig(fig, path, note=note)


routes = pd.read_csv(os.path.join(CLEAN, "routes_clean.csv"))
feats = geolib.read_geojson(os.path.join(DATA, "regions.geojson"))
NETWORK_TOTAL = int(routes.boardings_annual.sum())          # every route counted once
P = routes.dropna(subset=["punctuality_pct"]).reset_index(drop=True)   # the 33 that can be drawn
UNPLOTTED = routes[routes.punctuality_pct.isna()].route_id.tolist()
N_DISTRICTS = len(feats)


class View:
    """The state of the view, and the one function that repaints everything from it."""

    def __init__(self):
        self.fig = plt.figure(figsize=(12.5, 7.6))
        self.axd = dashlib.dashboard_grid(
            self.fig, [["scatter", "map"], ["scatter", "tile"]],
            headline="Pooled, busy routes look punctual; inside Metro, BRT and Ferry the busier route is the later one",
            standfirst="Route level, 12 months to 2026-08-31. Unit: routes and their boardings (not journeys). "
                       "Default view = all 33 routes with an on-time figure; drag to select, Reset to come back.",
            width_ratios=[1.2, 1.0], height_ratios=[1.7, 0.9], hspace=0.25, wspace=0.10, top=0.86)
        self.fig.subplots_adjust(bottom=0.25, left=0.07, right=0.97)
        self.mode_on = {m: True for m in MODES}
        self.brush_mask = pd.Series(True, index=P.index)
        self._overlay = None
        self._draw_scatter()
        self._draw_map()
        self._draw_controls()
        self.brush = dashlib.LinkedBrush(self.axd["scatter"], P, "crowding_index", "punctuality_pct",
                                         on_select=self.on_brush, color=SOFT)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.repaint()

    # ------------------------------------------------------------ drawing
    def _draw_scatter(self):
        ax = self.axd["scatter"]
        ax.axvline(1.0, color=SOFT, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.text(1.008, 60.4, "at capacity", fontsize=8, color=SOFT, rotation=90, va="bottom")
        self._base = {}
        for m in MODES:
            g = P[P["mode"] == m]
            self._base[m] = ax.scatter(g.crowding_index, g.punctuality_pct, s=46, color=MODE_COLOUR[m],
                                       marker=MODE_MARKER[m], edgecolor=PALETTE["surface"], linewidth=0.7, zorder=3)
            if len(g) >= 3:       # the within-mode fits are the message, so they are always drawn
                s, i = np.polyfit(g.crowding_index, g.punctuality_pct, 1)
                xg = np.array([g.crowding_index.min(), g.crowding_index.max()])
                ax.plot(xg, i + s * xg, color=MODE_COLOUR[m], lw=1.3, alpha=0.9, zorder=2)
            rr = g.crowding_index.corr(g.punctuality_pct)
            px, py = {"Metro": (g.crowding_index.max() + 0.03, g.punctuality_pct.min() - 0.5),
                      "BRT": (g.crowding_index.max() + 0.02, g.punctuality_pct.iloc[-1]),
                      "Bus": (g.crowding_index.max() + 0.02, g.punctuality_pct.min() + 4.0),
                      "Ferry": (0.50, 85.0)}[m]
            ax.text(px, py, f"{m} (n={len(g)}, r {rr:+.2f})", color=MODE_COLOUR[m], fontsize=8.5,
                    fontweight="bold", va="center")
        ax.set_xlim(0.35, 1.58)
        ax.set_ylim(60, 101)
        ax.set_xlabel("crowding index (peak passengers ÷ capacity; 1.0 = at capacity)")
        ax.set_ylabel("departures on time, % (route)")
        ax.set_title("Each mark is one route. Drag a box to select.", fontsize=10)

    def _draw_map(self):
        ax = self.axd["map"]
        lat_ts = geolib._collection_lat_ts(feats)
        self._codes, patches = [], []
        for f in feats:
            x, y = geolib._project_ring(list(f["ring"]), "equal_area", lat_ts)
            patches.append(MplPolygon(np.column_stack([x, y]), closed=True))
            self._codes.append(f["code"])
        self._pc = PatchCollection(patches, facecolors=GRID, edgecolors="white", linewidths=0.5)
        ax.add_collection(self._pc)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_axis_off()
        self._map_title = ax.set_title("", fontsize=10)

    def _draw_controls(self):
        self.fig.text(0.07, 0.185, "Modes shown", fontsize=8.5, color=SOFT, fontweight="bold")
        cax = self.fig.add_axes([0.07, 0.03, 0.13, 0.15], frameon=False)
        self.checks = CheckButtons(cax, MODES, [True] * len(MODES))
        for lab, m in zip(self.checks.labels, MODES):
            lab.set_color(MODE_COLOUR[m])
            lab.set_fontsize(9)
            lab.set_fontweight("bold")
        self.checks.on_clicked(self.on_mode)
        bax = self.fig.add_axes([0.24, 0.09, 0.10, 0.06])
        self.reset_btn = Button(bax, "Reset view", color=GRID, hovercolor="#CBD5E1")
        self.reset_btn.on_clicked(lambda _e: self.reset())
        self.fig.text(0.36, 0.12,
                      "Drag on the scatter to select routes. Reset view / R / Esc / double-click returns to all routes.\n"
                      "Dark districts = at least one selected route runs through it (yes/no, never a count).\n"
                      "District totals are deliberately not shown: a route is listed under every district it serves.",
                      fontsize=8.5, color=SOFT, va="center")

    # --------------------------------------------------------------- logic
    def selected(self) -> pd.Series:
        return self.brush_mask & P["mode"].map(self.mode_on)

    def on_brush(self, mask):
        self.brush_mask = mask
        self.repaint()

    def on_mode(self, label):
        self.mode_on[label] = not self.mode_on[label]
        self.repaint()

    def reset(self):
        self.mode_on = {m: True for m in MODES}
        for i, m in enumerate(MODES):
            if self.checks.get_status()[i] != True:        # noqa: E712
                self.checks.set_active(i)                   # fires on_mode -> flips mode_on back
        self.mode_on = {m: True for m in MODES}
        try:
            self.brush.selector.clear()
        except Exception:
            pass
        self.brush.clear()                                  # calls on_brush with everything selected

    def _on_key(self, event):
        if event.key in ("r", "R", "escape"):
            self.reset()

    def _on_click(self, event):
        if event.dblclick and event.inaxes is self.axd["scatter"]:
            self.reset()

    def stats(self) -> dict:
        sel = self.selected()
        S = P[sel]
        out = {"n": int(sel.sum()), "boardings": int(S.boardings_annual.sum()), "districts": 0, "factor": float("nan"),
               "touched": set()}
        if len(S):
            ov = dashlib.overlap_factor(S, "route_id", "districts_served", "boardings_annual")
            out["factor"] = ov["factor"]
            out["touched"] = set(ov["by_part"].index)
            out["districts"] = len(out["touched"])
        return out

    def repaint(self):
        ax = self.axd["scatter"]
        sel = self.selected()
        st = self.stats()
        everything = bool(sel.all())
        for m in MODES:                                     # fade what is not selected
            self._base[m].set_alpha(1.0 if everything else 0.16)
        if self._overlay is not None:
            for a in self._overlay:
                a.remove()
        self._overlay = []
        if not everything:                                  # selected marks: full colour plus a dark ring
            for m in MODES:
                g = P[sel & (P["mode"] == m)]
                if len(g):
                    self._overlay.append(ax.scatter(g.crowding_index, g.punctuality_pct, s=72,
                                                    color=MODE_COLOUR[m], marker=MODE_MARKER[m],
                                                    edgecolor=INK, linewidth=1.3, zorder=5))
        faces = [SOFT if c in st["touched"] else GRID for c in self._codes]
        if everything:                                      # nothing narrowed: say so, do not paint 20 dark districts as a finding
            faces = [GRID if c not in st["touched"] else "#B7C2CE" for c in self._codes]
        self._pc.set_facecolor(faces)
        self._map_title.set_text(f"{st['districts']} of {N_DISTRICTS} districts have a selected route")

        tile = self.axd["tile"]
        tile.clear()
        share = st["boardings"] / NETWORK_TOTAL * 100 if NETWORK_TOTAL else 0
        lines = [f"= {share:.1f}% of the network's {NETWORK_TOTAL / 1e6:,.1f} M boardings; each route counted once.",
                 f"{len(UNPLOTTED)} routes with no on-time figure ({', '.join(UNPLOTTED)}) cannot be selected."]
        if st["n"]:
            lines.append(f"Do NOT add district figures: they would sum to {st['factor']:.2f}x this number.")
        if 0 < st["n"] < 5:
            lines.append(f"Only {st['n']} route(s) selected: read as examples, not as a pattern.")
        if st["n"] == 0:
            lines = ["No route selected. Reset view to come back."]
        dashlib.kpi_tile(tile, f"boardings on the {st['n']} selected routes",
                         st["boardings"], note="\n".join(lines), good="neutral")
        self.fig.canvas.draw_idle()
        return st


# ---------------------------------------------------------------- run it
def main():
    v = View()
    default = v.stats()
    # the default state is "everything", and the numbers must be the data's own
    assert default["n"] == len(P) == 33
    assert default["boardings"] == int(P.boardings_annual.sum())
    out_default = save_fig(
        v.fig, os.path.join(HERE, "partC_default.png"),
        note="Default state: all 33 routes with an on-time figure, all four modes, nothing brushed. Source: routes.csv, "
             "cleaned by partA_process.py. Boardings, not journeys. Synthetic data, CDB601220 Week 7.")
    v.fig.texts[-1].remove()          # take the source note off before the next export stamps its own
    print(f"default state: {default['n']} routes, {default['boardings']:,} boardings, "
          f"{default['districts']} of {N_DISTRICTS} districts touched, overlap factor {default['factor']:.3f}x")

    # simulate one drag: the crowded, punctual corner (crowding >= 1.0, on time >= 80)
    mask = v.brush.simulate((1.0, 80.0, 1.6, 101.0))
    st = v.stats()
    expect = P[(P.crowding_index >= 1.0) & (P.punctuality_pct >= 80.0)]
    assert st["n"] == len(expect) == int(mask.sum())
    assert st["boardings"] == int(expect.boardings_annual.sum())
    ov = dashlib.overlap_factor(expect, "route_id", "districts_served", "boardings_annual")
    assert abs(st["factor"] - ov["factor"]) < 1e-12
    print(f"after a simulated drag (crowding >= 1.0, on time >= 80%): {st['n']} routes "
          f"({', '.join(expect.route_id)}), {st['boardings']:,} boardings, "
          f"{st['districts']} districts touched, district sum would be {st['factor']:.2f}x the real number")
    save_fig(v.fig, os.path.join(HERE, "partC_brushed_example.png"),
                    note="Example only: one simulated drag over the crowded, punctual corner (crowding >= 1.0, on time >= 80%). "
                         "Source: routes.csv, cleaned. Boardings, not journeys. Synthetic data, CDB601220 Week 7.")

    # a mode filter on top of the brush, then the way back
    v.on_mode("BRT")
    st2 = v.stats()
    assert st2["n"] == int((expect["mode"] != "BRT").sum()) == 2
    v.reset()
    back = v.stats()
    assert back["n"] == 33 and all(v.mode_on.values()) and bool(v.selected().all())
    print(f"mode filter changes the count to {st2['n']}; Reset returns to {back['n']} routes, all modes on")
    # an empty brush must not crash and must say so
    v.brush.simulate((0.1, 0.1, 0.2, 0.2))
    assert v.stats()["n"] == 0
    v.reset()
    assert v.stats()["n"] == 33
    print("empty selection handled; reset again OK")
    print(f"wrote {os.path.basename(out_default)} and partC_brushed_example.png")

    cc = dashlib.channel_conflicts([
        {"panel": "scatter", "x": "crowding_index", "y": "punctuality_pct", "hue": "mode", "shape": "mode"},
        {"panel": "map", "lightness": "touched_by_selection"},
    ])
    print(f"channel_conflicts: ok={cc['ok']}  redundant (deliberate): {cc['redundant']}")

    if INTERACTIVE:
        print("Interactive window open: drag on the scatter; Reset view / R / Esc to go back.")
        plt.show()
    else:
        plt.close(v.fig)


if __name__ == "__main__":
    main()
