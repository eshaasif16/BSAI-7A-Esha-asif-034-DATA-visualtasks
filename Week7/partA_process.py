"""
partA_process.py  -  Week 7, Task A: raw files -> audit -> clean/

Run from this folder:

    python3 partA_process.py

It reads the four raw CSVs and the GeoJSON out of data/ (never modifies them),
prints an audit of each one, fixes what the audit finds, and writes:

    clean/district_transit_clean.csv   24 rows, one per district
    clean/routes_clean.csv             36 rows
    clean/ridership_daily_clean.csv    2,129 rows, real dates, de-duplicated
    clean/ridership_calendar.csv       the full 548-day x 4-mode calendar, with
                                       a `filed` flag so gaps stay gaps
    clean/fare_parts.csv               216 rows: the parts, and only the parts
    clean/fare_published_totals.csv    72 rows: the ministry's own "All tickets"
    partA_audit.txt                    everything printed here
    partA_decisions.md                 the decisions table

Nothing is edited by hand. If a number in the clean files is different from
the raw file, a line in this script is the reason.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import dashlib
import geolib
import tslib  # noqa: F401  (audit_index is used below)
import vizlib  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CLEAN = os.path.join(HERE, "clean")
os.makedirs(CLEAN, exist_ok=True)

MODES = ["Metro", "BRT", "Bus", "Ferry"]
SPAN = ("2025-04-01", "2026-09-30")          # the reporting span in the daily file
WINDOW_END = pd.Timestamp("2026-08-31")      # the 12-month year the register uses
WINDOW_START = pd.Timestamp("2025-09-01")
PARTIAL_FROM = pd.Timestamp("2026-09-01")    # September 2026 is not a whole month


# ------------------------------------------------------------------ plumbing
class Tee:
    """Print to the screen and keep a copy for partA_audit.txt."""

    def __init__(self):
        self.lines = []

    def write(self, s):
        sys.__stdout__.write(s)
        self.lines.append(s)

    def flush(self):
        sys.__stdout__.flush()


tee = Tee()
sys.stdout = tee

DECISIONS = []   # (area, what, how detected, rule applied, rows affected)


def decide(area, what, how, rule, rows):
    DECISIONS.append((area, what, how, rule, rows))


def head(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def sub(title):
    print(f"\n--- {title}")


def show_dtypes(df):
    print("dtypes: " + ", ".join(f"{c}={t}" for c, t in df.dtypes.astype(str).items()))


# ================================================================== LOAD RAW
head("0. RAW FILES AS FILED")
reg_raw = pd.read_csv(os.path.join(DATA, "district_transit.csv"))
rte_raw = pd.read_csv(os.path.join(DATA, "routes.csv"))
# the daily file is read as TEXT on purpose: if pandas guessed the dates I
# would never find out which guess it made
day_raw = pd.read_csv(os.path.join(DATA, "ridership_daily.csv"), dtype=str)
fare_raw = pd.read_csv(os.path.join(DATA, "fare_revenue.csv"))
feats = geolib.read_geojson(os.path.join(DATA, "regions.geojson"))
geo_codes = {f["code"] for f in feats}
geo_ring = {f["code"]: list(f["ring"]) for f in feats}

for name, df in [("district_transit.csv", reg_raw), ("routes.csv", rte_raw),
                 ("ridership_daily.csv", day_raw), ("fare_revenue.csv", fare_raw)]:
    print(f"{name:<22} {len(df):>5,} rows x {df.shape[1]} columns")
print(f"{'regions.geojson':<22} {len(feats):>5,} features")

# ================================================= 1. THE DISTRICT REGISTER
head("1. district_transit.csv  (the register)")
show_dtypes(reg_raw)
reg = reg_raw.copy()

sub("key uniqueness and the join to regions.geojson, as filed")
print(f"rows {len(reg)}, distinct code {reg.code.nunique()}, "
      f"duplicated code {reg.code.duplicated().sum()}")
bad_keys = reg.loc[~reg.code.isin(geo_codes), "code"].tolist()
print(f"codes that match a GeoJSON feature as filed: "
      f"{reg.code.isin(geo_codes).sum()} of 24  ->  not matched: {bad_keys}")

sub("key repair: strip spaces, upper-case, then re-test the join")
reg["code_fixed"] = reg.code.str.replace(r"\s+", "", regex=True).str.upper()
key_changed = (reg.code != reg.code_fixed)
print("rows whose key was changed:",
      reg.loc[key_changed, ["code", "code_fixed"]].values.tolist())
print(f"matched after repair: {reg.code_fixed.isin(geo_codes).sum()} of 25 rows; "
      f"GeoJSON features hit: {len(geo_codes & set(reg.code_fixed))} of 24")
decide("register",
       "Key typed inconsistently: `d13` (lower case) and `D 20` (stray space)",
       "Join to regions.geojson hit only 22 of 24 features; the two misses printed",
       "Repair: remove whitespace, upper-case. The true key is not in doubt, "
       "because the districts' names and coordinates are D13 and D20's",
       int(key_changed.sum()))
reg["code"] = reg.code_fixed
reg = reg.drop(columns="code_fixed")

sub("a row that is not wrong but does not belong")
extra = reg[~reg.code.isin(geo_codes)]
print(extra[["code", "district", "population", "households", "boardings_annual"]]
      .to_string(index=False))
for _, r in extra.iterrows():
    inside = [c for c, ring in geo_ring.items()
              if geolib._point_in_ring(r.lon, r.lat, ring)]
    print(f"{r.code}'s point sits inside the polygon of: {inside}")
pop24 = int(reg[reg.code.isin(geo_codes)].population.sum())
print(f"population across the 24 geographic districts: {pop24:,}")
print(f"population if the extra row is kept:           "
      f"{int(reg.population.sum()):,}  <- not the federation's population")
n_extra = len(extra)
decide("register",
       "Row `D00 Qilabad Capital Territory`: accurate-looking, but it is not "
       "a 25th district. It sits inside D17 Qilabad",
       "Its code has no GeoJSON feature; its point falls inside D17's polygon; "
       "keeping it takes population to 60,747,000 (federation = 57,857,000)",
       "Drop (not repair). It is a sub-area of D17, so keeping it counts "
       "people and boardings twice. Nothing is lost: the route table's total "
       "already excludes it (see section 5)",
       n_extra)
reg = reg[reg.code.isin(geo_codes)].copy()

sub("the one-per-code check, after repair")
print(f"rows {len(reg)}, distinct code {reg.code.nunique()}, "
      f"GeoJSON features hit {len(geo_codes & set(reg.code))} of 24")
assert len(reg) == 24 and reg.code.is_unique and set(reg.code) == geo_codes
print(f"population {reg.population.sum():,}   households {reg.households.sum():,}")

sub("area_km2 against the geometry, and the point inside its own polygon")
geo_area = {c: geolib.polygon_area_km2(r) for c, r in geo_ring.items()}
dev = max(abs(geo_area[c] / a - 1) for c, a in zip(reg.code, reg.area_km2))
inside_ok = all(geolib._point_in_ring(r.lon, r.lat, geo_ring[r.code])
                for r in reg.itertuples())
print(f"largest gap between area_km2 and the polygon area: {dev * 100:.4f}%")
print(f"every (lon, lat) falls inside its own polygon: {inside_ok}")

sub("boardings per resident (anything under 1 a year is not a boarding count)")
reg["bpr"] = reg.boardings_annual / reg.population
low = reg[reg.bpr < 1]
print(low[["code", "district", "population", "boardings_annual", "bpr"]]
      .round(4).to_string(index=False))
print(f"others range {reg[reg.bpr >= 1].bpr.min():.1f} to "
      f"{reg[reg.bpr >= 1].bpr.max():.1f} boardings per resident per year")
reg["boardings_repaired"] = reg.bpr < 1
reg.loc[reg.boardings_repaired, "boardings_annual"] *= 1000
reg["boardings_annual"] = reg.boardings_annual.astype("int64")
reg = reg.drop(columns="bpr")
reg_total = int(reg.boardings_annual.sum())
print(f"after x1000 the 24 districts sum to {reg_total:,} boardings")

sub("fare_concession_pct (a percentage cannot be 0.33 when every other row is 20-40)")
frac = reg.fare_concession_pct < 1
print(reg.loc[frac, ["code", "fare_concession_pct"]].to_string(index=False))
reg["concession_repaired"] = frac
reg.loc[frac, "fare_concession_pct"] = (reg.loc[frac, "fare_concession_pct"] * 100).round(1)
print(f"after x100: range {reg.fare_concession_pct.min()} to {reg.fare_concession_pct.max()}")

sub("road_km: operator code -1.0")
code_rows = reg.road_km < 0
print(reg.loc[code_rows, ["code", "district", "road_km"]].to_string(index=False))
reg.loc[code_rows, "road_km"] = np.nan
print(f"road_km usable: {reg.road_km.notna().sum()} of {len(reg)}")

sub("range of everything the register will be divided by")
for c in ["population", "households", "area_km2"]:
    print(f"{c:<12} min {reg[c].min():>12,.1f}   max {reg[c].max():>12,.1f}   "
          f"zeros {(reg[c] <= 0).sum()}")
per1000 = reg.boardings_annual / reg.population * 1000
print(f"boardings per 1,000 residents: {per1000.min():,.0f} to {per1000.max():,.0f}, "
      f"national pooled {reg.boardings_annual.sum() / reg.population.sum() * 1000:,.0f}")

decide("register",
       "`boardings_annual` filed in thousands for D05, D15, D23 (14,551; "
       "14,668; 20,302)",
       "Boardings per resident < 1 for exactly those 3 rows; every other "
       "district sits at 4.7 to 30.7 per resident",
       "Repair x1000. I can state the true value because the repaired register "
       "total (873,564,130) lands within 700 boardings of the route table's "
       "total, an independent source",
       int(reg.boardings_repaired.sum()))
decide("register",
       "`fare_concession_pct` filed as a fraction (0.327 instead of 32.7) for "
       "D02, D10, D18, D22",
       "Four values below 1 where the other 20 run 20.9 to 38.5",
       "Repair x100. A fraction and a percentage differ by a factor of exactly "
       "100, and the repaired values fall inside the others' range",
       int(reg.concession_repaired.sum()))
decide("register",
       "`road_km` = -1.0 for D06 and D16: an operator code, not a length",
       "Impossible value (a negative length)",
       "Set to missing. I cannot state the true road length, so this is "
       "neither repaired nor zero; road_km is usable for 22 of 24",
       int(code_rows.sum()))

# ===================================================== 2. THE ROUTE TABLE
head("2. routes.csv  (the route table)")
show_dtypes(rte_raw)
rte = rte_raw.copy()

sub("key uniqueness")
print(f"rows {len(rte)}, distinct route_id {rte.route_id.nunique()}, "
      f"fully duplicated rows {rte.duplicated().sum()}")

sub("value_counts() of mode, as filed")
print(rte["mode"].value_counts().to_string())
label_map = {"brt": "BRT", "Bus Rapid Transit": "BRT"}
fixed_mode = rte["mode"].replace(label_map)
n_mode_changed = int((fixed_mode != rte["mode"]).sum())
print(f"distinct labels as filed: {rte['mode'].nunique()}  ->  "
      f"after repair: {fixed_mode.nunique()}  ({n_mode_changed} rows relabelled)")
rte["mode"] = fixed_mode
print(rte["mode"].value_counts().to_string())
decide("routes",
       "Mode typed three ways for BRT: `BRT`, `brt`, `Bus Rapid Transit`",
       "value_counts() showed 6 labels for what is a 4-mode network",
       "Repair: map `brt` and `Bus Rapid Transit` to `BRT`. Same vehicle type, "
       "so there is no judgement in it. Bus 22, BRT 6, Metro 4, Ferry 4",
       n_mode_changed)

sub("operator codes")
for col, code, why in [("punctuality_pct", 999.0, "999 is not a percentage"),
                       ("cost_recovery_pct", 0.0,
                        "exactly 0.0 would mean a route that carries 3-6 million "
                        "people and collects no fares")]:
    hit = rte[col] == code
    print(f"{col} == {code}: {int(hit.sum())} rows  {rte.loc[hit, 'route_id'].tolist()}  ({why})")
    print(f"   rest of the column: {rte.loc[~hit, col].min()} to {rte.loc[~hit, col].max()}")
punc_code = rte.punctuality_pct == 999.0
cost_code = rte.cost_recovery_pct == 0.0
rte.loc[punc_code, "punctuality_pct"] = np.nan
rte.loc[cost_code, "cost_recovery_pct"] = np.nan
print(f"punctuality_pct usable: {rte.punctuality_pct.notna().sum()} of 36, "
      f"range {rte.punctuality_pct.min()} to {rte.punctuality_pct.max()}")
decide("routes",
       "`punctuality_pct` = 999.0 on R003, R025, R033",
       "Impossible value (a percentage above 100)",
       "Set to missing; cannot state the true value. 33 of 36 usable",
       int(punc_code.sum()))
decide("routes",
       "`cost_recovery_pct` = 0.0 on R022 (a Bus) and R033 (a Ferry)",
       "A zero where zero is impossible: both routes carry millions of "
       "passengers a year. Every other route sits between 8.4 and 66.3",
       "Treated as a code, not a measurement: set to missing, never averaged "
       "in as 0",
       int(cost_code.sum()))

sub("join misses: districts_served against the register")
served = rte.districts_served.str.split(";").explode().str.strip()
miss = sorted(set(served) - set(reg.code))
print(f"route-district pairs {len(served)}, distinct districts named {served.nunique()}, "
      f"not in the register: {miss}")

unserved = sorted(set(reg.code) - set(served))
print(f"districts that no route lists as served: {unserved}  "
      f"({len(unserved)} of 24; the table names {served.nunique()} districts)")
sub("a list in a cell is not a category")
n_serv = rte.districts_served.str.count(";") + 1
print(f"routes serving more than one district: {(n_serv > 1).sum()} of {len(rte)}; "
      f"mean {n_serv.mean():.2f}, max {n_serv.max()}")
ov = dashlib.overlap_factor(rte, "route_id", "districts_served", "boardings_annual")
print(f"boardings summed over routes, each once:        {ov['true_total']:,.0f}")
print(f"... attributed to every district a route serves: {ov['attributed_total']:,.0f} "
      f"= {ov['factor']:.3f}x the network")
decide("routes",
       "Four districts (D04, D06, D07, D16) appear in no route's `districts_served`, yet the register "
       "gives them stops and boardings",
       "Reverse join: register codes that no route names (the forward join, route -> register, had 0 misses)",
       "Not repaired and not dropped: I cannot tell from these files whether the route table is incomplete "
       "or those districts are served by routes it omits. Reported, and never used as a claim that a "
       "district has no service",
       len(unserved))
decide("routes",
       "`districts_served` is a list, not a category: a route is listed under "
       "every district it runs through",
       "dashlib.overlap_factor(): 28 of 36 routes serve more than one district "
       "(mean 2.56, max 4); attributed total is 3.096x the true total",
       "No row changed. Rule: route boardings are summed once per route, never "
       "by district. Any by-district view built from this column is labelled as "
       "overlapping, and the district-level boardings come from the register",
       int((n_serv > 1).sum()))

sub("range of anything divided by")
print(f"length_km {rte.length_km.min()} to {rte.length_km.max()}   "
      f"fleet {rte.fleet.min()} to {rte.fleet.max()}   "
      f"boardings_annual {rte.boardings_annual.min():,} to {rte.boardings_annual.max():,}")
route_total = int(rte.boardings_annual.sum())

# ================================================= 3. THE DAILY RETURNS
head("3. ridership_daily.csv  (daily control-room returns)")
print("dtypes as read (text on purpose): " +
      ", ".join(f"{c}={t}" for c, t in day_raw.dtypes.astype(str).items()))
day = day_raw.copy()
NUM = ["trips_scheduled", "trips_operated", "trips_on_time", "boardings", "delay_minutes"]
for c in NUM:
    day[c] = pd.to_numeric(day[c], errors="raise")
print(f"numeric columns parse cleanly: {NUM}; nulls anywhere: {int(day.isna().sum().sum())}")
print("mode labels:", day["mode"].value_counts().to_dict())

sub("dates: two formats in one column")
is_iso = day.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
print(f"rows in the main format (YYYY-MM-DD): {int(is_iso.sum()):,}")
print(f"rows in some other format:            {int((~is_iso).sum())}   "
      f"shapes: {day.loc[~is_iso, 'date'].str.replace(r'\d', '9', regex=True).unique().tolist()}")
other = day.loc[~is_iso, "date"]
dmy = pd.to_datetime(other, format="%d/%m/%Y")                 # day first
mdy = pd.to_datetime(other, format="%m/%d/%Y", errors="coerce")  # month first
n_fail = int(mdy.isna().sum())
n_accept = int(mdy.notna().sum())
n_diff = int((mdy.notna() & (mdy != dmy)).sum())
print(f"a month-first parse FAILS on {n_fail} of them (the 'month' is 13-31)")
print(f"a month-first parse ACCEPTS the other {n_accept} without a murmur; "
      f"{n_diff} of those land on a different day, and {n_accept - n_diff} "
      f"happen to read the same (day == month)")
day["date"] = pd.to_datetime(day.date.where(is_iso), format="%Y-%m-%d") \
    .fillna(pd.to_datetime(day.date.where(~is_iso), format="%d/%m/%Y"))
print(f"parsed span: {day.date.min().date()} to {day.date.max().date()}")

sub("exact re-submissions")
KEY, ALLC = ["date", "mode"], ["date", "mode"] + NUM
dup_all = day.duplicated(ALLC, keep="first")
d = day[dup_all]
print(f"rows identical to an earlier row in every column: {len(d)}")
print(f"  by mode:  {d['mode'].value_counts().to_dict()}")
print(f"  by month: {d.date.dt.to_period('M').astype(str).value_counts().to_dict()}")
print(f"key repeated with DIFFERENT values: "
      f"{int(day.duplicated(KEY, keep=False).sum() - day.duplicated(ALLC, keep=False).sum())}")
day = day[~dup_all].copy()
print(f"rows after de-duplication: {len(day):,}; (date, mode) now unique: "
      f"{not day.duplicated(KEY).any()}")

# the evidence that day-first was the right reading: read the ambiguous rows
# both ways and see which one collides with rows that were never in doubt
amb_idx = other.index[mdy.notna() & (mdy != dmy)]
amb_rows = day.loc[day.index.intersection(amb_idx)]
settled = day.drop(amb_rows.index)
keys_settled = set(zip(settled.date, settled["mode"]))
mf = mdy.loc[amb_rows.index]
as_dmy = int(sum((dt, m) in keys_settled for dt, m in zip(amb_rows.date, amb_rows["mode"])))
as_mdy = int(sum((dt, m) in keys_settled for dt, m in zip(mf, amb_rows["mode"])))
off_span = int(((mf < SPAN[0]) | (mf > SPAN[1])).sum())
print(f"the {len(amb_rows)} ambiguous rows that survive de-duplication, read both ways:")
print(f"  day-first:   {as_dmy} collisions with already-settled (date, mode) rows, 0 outside the span")
print(f"  month-first: {as_mdy} collisions, {off_span} outside the span")
decide("daily",
       "`date` written two ways: ISO `2026-06-30` in most rows, `dd/mm/yyyy` "
       "in the other 385",
       f"Shape test on the text. {n_fail} of the 385 have a 'month' of 13-31 so "
       f"cannot be month-first; the other {n_accept} would be accepted by a "
       f"month-first parse, {n_diff} of them as a different day",
       "Each format parsed with its own explicit format string, no guessing. "
       f"Day-first is forced for the {n_fail}, and confirmed for the rest: read "
       f"month-first, the ambiguous rows collide with other filings {as_mdy} times "
       f"and {off_span} fall outside the reporting span; read day-first, 0 and 0",
       int((~is_iso).sum()))

decide("daily",
       "30 rows that are an exact re-submission (every column identical), all "
       "Bus, all May 2026",
       "DataFrame.duplicated() on every column, after the dates were parsed",
       "Drop the later copy, keep one. Drop (not repair) because a repeated "
       "report adds no information and the first copy is already complete. "
       "Leaving them in inflates the year by 2.20% and Bus May by exactly 2.00x",
       int(dup_all.sum()))

sub("rows that describe something that cannot happen")
imp_a = day.trips_on_time > day.trips_operated
imp_b = day.trips_operated > day.trips_scheduled
imp_c = (day[NUM] < 0).any(axis=1) | (day.trips_operated <= 0) | (day.boardings <= 0)
print(f"trips_on_time > trips_operated:   {int(imp_a.sum())}")
print(f"trips_operated > trips_scheduled: {int(imp_b.sum())}")
print(f"negative values / zero denominator / zero boardings: {int(imp_c.sum())}")
print(day.loc[imp_a, ["date", "mode", "trips_scheduled", "trips_operated",
                      "trips_on_time", "boardings"]]
      .assign(date=lambda x: x.date.dt.date).to_string(index=False))
day["on_time_valid"] = ~imp_a
day.loc[imp_a, "trips_on_time"] = np.nan
decide("daily",
       "7 rows where more departures were on time than were run "
       "(`trips_on_time` > `trips_operated`, by 1 to 5)",
       "Logical test across columns: on_time <= operated <= scheduled",
       "Repair the one field I know is wrong, not the row: `trips_on_time` "
       "set to missing, boardings and the rest kept (they are fine, and the "
       "year's 845,531,940 includes them). Punctuality is computed only on "
       "rows with a valid on-time count, numerator and denominator together",
       int(imp_a.sum()))

sub("the calendar: which (date, mode) slots were never filed")
cal_idx = pd.MultiIndex.from_product(
    [pd.date_range(*SPAN, freq="D"), MODES], names=["date", "mode"])
cal = (day.set_index(KEY).reindex(cal_idx).reset_index())
cal["filed"] = cal.boardings.notna()
n_slots, n_missing = len(cal), int((~cal.filed).sum())
print(f"span {SPAN[0]} to {SPAN[1]} = {n_slots // 4} days x 4 modes = {n_slots:,} slots")
print(f"filed {int(cal.filed.sum()):,}   never filed {n_missing}  "
      f"(unfiled is not zero service and not zero boardings)")
miss_by_mode = cal.loc[~cal.filed, "mode"].value_counts()
print("unfiled slots by mode:", miss_by_mode.to_dict())
longest = {}
for m in MODES:
    s_ = cal[cal["mode"] == m].set_index("date").filed
    gone = (~s_).astype(int)
    grp = (gone != gone.shift()).cumsum()
    runs = [(int(g.sum()), g.index[0], g.index[-1]) for _, g in gone.groupby(grp) if g.iloc[0] == 1]
    interior = [r for r in runs if r[2] < pd.Timestamp(SPAN[1])]
    stop = [r for r in runs if r[2] == pd.Timestamp(SPAN[1])]
    top = max(interior, key=lambda t: t[0]) if interior else (0, None, None)
    longest[m] = top
    line = f"  {m:<6} longest gap inside the span: {top[0]:>2} days"
    if top[0]:
        line += f" ({top[1].date()} to {top[2].date()})"
    if stop:
        line += f";  then stopped filing for the last {stop[0][0]} days ({stop[0][1].date()} on)"
    print(line)
print("tslib.audit_index per mode (freq D):")
for m in MODES:
    s = day[day["mode"] == m].set_index("date").boardings.sort_index()
    a = tslib.audit_index(s, "D")
    print(f"  {m:<6} dtype_ok={a['dtype_ok']} monotonic={a['monotonic']} "
          f"duplicated={a['n_duplicated']} missing={a['n_missing']} "
          f"tail={a['tail_period']} ({a['tail_count']} rows)")
metro_run = longest["Metro"]
decide("daily",
       "63 of 2,192 (date, mode) slots were never filed, unevenly: Ferry 22, "
       "Bus 19, Metro 18, BRT 4. One run is 14 consecutive Metro days, "
       "2026-02-09 to 2026-02-22",
       "Reindex to the full calendar (548 days x 4 modes) and count what is "
       "absent; run-length of the absences",
       "Leave them as missing. Not zero (a day with no row is a day nobody "
       "filed, not a day with no service), not interpolated, not forward-"
       "filled. They are written to clean/ridership_calendar.csv with "
       "filed=False, and any chart breaks its line there",
       n_missing)

sub("the last period")
late = cal[(cal.date >= "2026-09-22")]
late_filed = late.groupby("mode").filed.sum()
print("slots filed per mode from 2026-09-22 to 2026-09-30 (9 days each):")
print(late_filed.to_dict(), f"-> {int(late.filed.sum())} of {len(late)} slots")
last_by_mode = day.groupby("mode").date.max()
print("last day filed per mode:", {m: str(v.date()) for m, v in last_by_mode.items()})
sept = cal[cal.date >= PARTIAL_FROM]
print(f"September 2026: {int(sept.filed.sum())} of {len(sept)} slots filed "
      f"({sept.filed.mean() * 100:.1f}%) vs {cal[(cal.date >= '2026-08-01') & (cal.date < PARTIAL_FROM)].filed.mean() * 100:.1f}% in August")
day["partial_period"] = day.date >= PARTIAL_FROM
cal["partial_period"] = cal.date >= PARTIAL_FROM
decide("daily",
       "September 2026 is a partial period: from 2026-09-22 only Metro and "
       "BRT filed (18 of 36 slots). Bus and Ferry stopped on 2026-09-21",
       "Per-mode last filing date and the slot count for the final nine days",
       "Flag `partial_period` for every row from 2026-09-01. Excluded from "
       "every comparison, rate and trend; if drawn at all it is drawn "
       "hollow and labelled. Complete windows end on 2026-08-31 (months) and "
       "2026 Q2 (quarters)",
       int(day.partial_period.sum()))

sub("range of everything the daily file is divided by")
for c in ["trips_scheduled", "trips_operated"]:
    print(f"{c:<16} min {int(day[c].min()):>6,} max {int(day[c].max()):>6,}  zeros {(day[c] <= 0).sum()}")

sub("the year the register describes: 12 months to 2026-08-31")
win = day[(day.date >= WINDOW_START) & (day.date <= WINDOW_END)]
ret_year = int(win.boardings.sum())
print(f"boardings in the returns, 2025-09-01 to 2026-08-31: {ret_year:,}")
raw_win = pd.to_datetime(day_raw.date.where(is_iso), format="%Y-%m-%d", errors="coerce") \
    .fillna(pd.to_datetime(day_raw.date.where(~is_iso), format="%d/%m/%Y", errors="coerce"))
w_raw = day_raw.assign(d=raw_win, b=pd.to_numeric(day_raw.boardings))
w_raw = w_raw[(w_raw.d >= WINDOW_START) & (w_raw.d <= WINDOW_END)]
print(f"the same sum with the re-submitted rows left in:     {int(w_raw.b.sum()):,} "
      f"({(w_raw.b.sum() / ret_year - 1) * 100:+.2f}%)")

# ================================================== 4. THE FARE TABLE
head("4. fare_revenue.csv  (the ministry's published table)")
show_dtypes(fare_raw)
fare = fare_raw.copy()
print(f"rows {len(fare)}, months {fare.month.nunique()} "
      f"({fare.month.min()} to {fare.month.max()}), modes {sorted(fare['mode'].unique())}")
print("ticket_type:", fare.ticket_type.value_counts().to_dict())
print(f"key (month, mode, ticket_type) unique: {not fare.duplicated(['month', 'mode', 'ticket_type']).any()}")
months_full = pd.period_range(fare.month.min(), fare.month.max(), freq="M").astype(str)
print(f"calendar gaps in months: {sorted(set(months_full) - set(fare.month))}")
print(f"impossible values: {(fare[['trips', 'revenue_pkr']] <= 0).any(axis=1).sum()}")

sub("is a total filed among the parts?")
for v in ["trips", "revenue_pkr"]:
    dd = dashlib.drilldown_check(fare, "ticket_type", v, within=("month", "mode"),
                                 total_label="All tickets")
    print(f"{v:<12} parts {dd['parts_rows']} rows + totals {dd['total_rows']} rows; "
          f"sum of EVERY row = {dd['sum_all_pct']:.1f}% of the parts; "
          f"parts reconcile with the published total: {dd['reconciles']} "
          f"(worst gap {dd['worst_abs']:.0f})")
is_total = fare.ticket_type == "All tickets"
fare_parts = fare[~is_total].copy()
fare_tot = fare[is_total].drop(columns="ticket_type").copy()
print(f"journeys over 18 months: {int(fare_parts.trips.sum()):,}   "
      f"revenue: {int(fare_parts.revenue_pkr.sum()):,} PKR   "
      f"mean fare {fare_parts.revenue_pkr.sum() / fare_parts.trips.sum():.1f} PKR/journey")
decide("fare",
       "72 rows are `All tickets`, the ministry's own subtotal, filed in the "
       "same column as Single, Daily and Monthly: they are not parts",
       "Summing every row gives exactly 200.0% of the journeys and of the "
       "revenue; dashlib.drilldown_check() confirms the 216 parts match the "
       "72 totals to the rupee, every month, every mode",
       "Not wrong, but must not be in the sum. Split into clean/fare_parts.csv "
       "(216 rows) and clean/fare_published_totals.csv (72 rows, kept for "
       "reconciliation). Journeys are journeys, not boardings, and are never "
       "added to or drawn against them",
       int(is_total.sum()))
fare_parts["partial_period"] = fare_parts.month == "2026-09"
fare_tot["partial_period"] = fare_tot.month == "2026-09"
decide("fare",
       "The last month in the file, 2026-09, cannot be shown to be a whole month",
       "The daily returns show the same month ending early (two modes stopped "
       "filing on 2026-09-21), and Week 4's rule is that a final period is "
       "checked, not assumed",
       "Flag `partial_period`; every fare comparison uses the 17 complete "
       "months 2025-04 to 2026-08 (so +12.1% journeys, +26.9% revenue). I "
       "could not prove from the fare file alone that September is short, so "
       "I treat it as unverified and say so on the charts",
       int(fare_parts.partial_period.sum() + fare_tot.partial_period.sum()))

# =============================================== 5. THE FILES DISAGREE
head("5. where the files disagree (a finding, not an error to smooth over)")
print(f"register total, 24 districts after repair:        {reg_total:,}")
print(f"route table total, each route counted once:       {route_total:,}")
print(f"  difference: {route_total - reg_total:,} boardings "
      f"({(route_total / reg_total - 1) * 100:.5f}%) - the two agree")
print(f"daily returns, 12 months to 2026-08-31:           {ret_year:,}")
print(f"  coverage of the register total: {ret_year / reg_total * 100:.1f}%; "
      f"the missing {(1 - ret_year / reg_total) * 100:.1f}% = days nobody filed "
      f"({int((~cal[(cal.date >= WINDOW_START) & (cal.date <= WINDOW_END)].filed).sum())} "
      f"unfiled slots in that year)")
ratio = day.boardings.sum() / fare_parts.trips.sum()
ratio_p = (day[~day.partial_period].boardings.sum()
           / fare_parts[~fare_parts.partial_period].trips.sum())
print(f"boardings / journeys, whole file (daily returns / fare parts): {ratio:.3f}")
print(f"  ... over the 17 complete months only:                          {ratio_p:.3f}")
print("  -> about 1,300 boardings for every 1,000 journeys, because people "
      "change vehicles.\n     Boardings and journeys are two units. They are "
      "never summed and never share an axis.")
decide("cross-file",
       "Register total (873,564,130) vs route-table total (873,564,820)",
       "Both are boardings for the same 12 months",
       "Reported, not smoothed: they differ by 690 boardings, 0.00008%. "
       "That is how I know the register repairs are right",
       0)
decide("cross-file",
       "Register total vs what the daily returns account for (845,531,940, "
       "96.8%)",
       "Same 12 months, summed three ways",
       "Reported, not forced to match. The missing 3.2% is the days nobody "
       "filed, so daily-return totals are labelled as 'filed boardings', "
       "never as the year's total",
       0)
decide("cross-file",
       "Boardings (daily) and journeys (fare table) differ by a factor of 1.30",
       "Boardings / journeys over the file = 1.305 (1.307 on complete months)",
       "Two units, kept apart: no chart puts them on one axis, no sentence "
       "adds them, and every figure says in words which one it counts",
       0)

# ================================================= 6. WRITE THE CLEAN FILES
head("6. writing clean/")
reg = reg.sort_values("code").reset_index(drop=True)
reg.to_csv(os.path.join(CLEAN, "district_transit_clean.csv"), index=False)
rte.to_csv(os.path.join(CLEAN, "routes_clean.csv"), index=False)
out = day.sort_values(KEY).reset_index(drop=True)
out["date"] = out.date.dt.strftime("%Y-%m-%d")
out.to_csv(os.path.join(CLEAN, "ridership_daily_clean.csv"), index=False)
cal_out = cal.copy()
cal_out["date"] = cal_out.date.dt.strftime("%Y-%m-%d")
cal_out.to_csv(os.path.join(CLEAN, "ridership_calendar.csv"), index=False)
fare_parts.to_csv(os.path.join(CLEAN, "fare_parts.csv"), index=False)
fare_tot.to_csv(os.path.join(CLEAN, "fare_published_totals.csv"), index=False)
for f in sorted(os.listdir(CLEAN)):
    n = sum(1 for _ in open(os.path.join(CLEAN, f))) - 1
    print(f"clean/{f:<30} {n:>5,} rows")

# ================================================== 7. THE DECISIONS TABLE
head("7. decisions table (also written to partA_decisions.md)")
lines = ["# Part A: decisions", "",
         "Every change the script makes, with how I found it and the rule I "
         "applied. \"Rows\" counts the rows of the raw file the decision touches. "
         "Nothing in `data/` is modified; every fix below is a line in "
         "`partA_process.py`.", "",
         "| # | File | What | How I detected it | Rule I applied | Rows |",
         "|---|---|---|---|---|---|"]
for i, (a, w, h, r, n) in enumerate(DECISIONS, 1):
    lines.append(f"| {i} | {a} | {w} | {h} | {r} | {n} |")
lines += ["", "**Drop vs repair, counted.** Repaired (true value stated, with the "
          "reason): 2 keys, 3 boardings, 4 concession rates, 3 mode labels, "
          "7 on-time counts. Set to missing because the true value cannot be "
          "stated: 2 road_km, 3 punctuality, 2 cost recovery. Dropped: 1 "
          "register row (D00, does not belong), 30 duplicate returns (add "
          "nothing). Kept but excluded from sums by a rule: 72 fare totals, "
          "all of September 2026.", ""]
md = "\n".join(lines)
with open(os.path.join(HERE, "partA_decisions.md"), "w", encoding="utf-8") as fh:
    fh.write(md)
for i, (a, w, h, r, n) in enumerate(DECISIONS, 1):
    print(f"{i:>2}. [{a}] {w}\n      detected: {h}\n      rule:     {r}\n      rows:     {n}")

# ================================================== 8. CHECKS AGAINST TASKS.md
head("8. self-checks (these are asserts: the script stops if one is wrong)")
checks = [
    ("register rows out", len(reg), 24),
    ("population", int(reg.population.sum()), 57_857_000),
    ("households", int(reg.households.sum()), 8_908_512),
    ("register boardings", reg_total, 873_564_130),
    ("route table boardings", route_total, 873_564_820),
    ("routes per mode Bus", int((rte['mode'] == 'Bus').sum()), 22),
    ("daily rows after de-dup", len(day), 2129),
    ("unfiled slots", n_missing, 63),
    ("returns boardings, 12 months", ret_year, 845_531_940),
    ("fare part rows", len(fare_parts), 216),
    ("journeys", int(fare_parts.trips.sum()), 934_051_014),
    ("revenue PKR", int(fare_parts.revenue_pkr.sum()), 36_669_953_119),
]
for label, got, want in checks:
    flag = "ok" if got == want else "MISMATCH"
    print(f"  {label:<32} {got:>16,}   expected {want:>16,}   {flag}")
    assert got == want, label

sys.stdout = sys.__stdout__
with open(os.path.join(HERE, "partA_audit.txt"), "w", encoding="utf-8") as fh:
    fh.write("".join(tee.lines))
    fh.write("\n(Task D's channel_conflicts() and cvd_report() are appended below "
             "by partD_screen.py.)\n")
print("\nwrote partA_audit.txt, partA_decisions.md and clean/")
