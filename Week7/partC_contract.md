# Part C: the interaction contract

I made chart B4 (crowding against punctuality, one mark per route) touchable with `dashlib.LinkedBrush`. It's plain matplotlib, so no Plotly. `python3 partC_interactive.py --interactive` opens it; without the flag the script runs a simulated drag, checks the numbers against the data, and writes `partC_default.png`.

**The default state.** Before anyone touches it, the view says that across all 33 routes the busier ones look more punctual, but inside Metro, BRT and Ferry the busier route is the later one, so you should compare a route with its own mode and never with the whole network. Most readers will never drag anything, so the title and the within-mode lines carry that message on their own.

**The controls.**

| Control | What it changes | What it does *not* change | Way back |
|---|---|---|---|
| Drag a box on the scatter | Which routes are highlighted, the boardings readout, and which districts go dark on the map | The axes, and the per-mode lines and r values, which are always computed on all routes | Reset view, the R key, Esc, or a double-click |
| Mode tick-boxes | Narrows the selection to the modes still ticked | The data, and the brush rectangle, which stays as drawn | Reset view (re-ticks all four) |
| Reset view | Everything above, back to all 33 routes and all modes | Nothing else | It is the way back |

I kept the fitted lines fixed on purpose. If they re-fitted to a brushed corner of four points they would draw a confident slope out of almost nothing.

**The thing the control must not invite.** Brushing routes and then reading the districts invites the reader to add up per-district boardings. A route is listed under every district it serves, so the district figures would add to more than the real total: 3.096× across all 36 routes (`overlap_factor()`), 3.33× on the 33 routes you can select, and 3.74× for the crowded, punctual corner in my example drag. So the view never shows a number per district. The map is yes/no only (dark = some selected route runs through it, never a count), the boardings tile counts each route once, and the tile prints the overlap factor for the current selection beside the warning. A small selection gets a second warning ("only n routes, read as examples"), because the control makes it easy to find a pattern in two points.

**What I left out, and why.** No date-range zoom, because this chart has no time axis. If I had made the punctuality trend (B1) interactive instead, the zoom could land on the half-filed September 2026 or on Metro's 14 missing days in February, and I would have greyed both and labelled them.
