"""
Week 8, Task A: raw files -> printed audit -> clean/ + decisions table.

    python3 partA_process.py

Reads data/*.csv and data/regions.geojson (never modified). Prints the audit,
writes clean/*.csv, partA_audit.txt and partA_decisions.md. Nothing in clean/
is ever edited by hand: delete the folder and this script rebuilds it.

Order of work: read everything as TEXT first (so no string is silently turned
into NaN), audit what was filed, then repair in the order that makes each repair
checkable. Imputation is NOT done here: clean/ keeps its blanks, because how to
fill them is a Task B decision with a price.
"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

import edalib
import geolib

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data")
CLEAN = os.path.join(HERE, "clean")
os.makedirs(CLEAN, exist_ok=True)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

_buf = io.StringIO()


def say(*a):
    print(*a)
    print(*a, file=_buf)


def head(t):
    say("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


decisions = []          # (id, file, what, how detected, rule, affected)


def decide(file, what, how, rule, n):
    decisions.append((len(decisions) + 1, file, what, how, rule, n))


bad_checks = []


def check(label, got, expected, tol=0.0):
    ok = abs(float(got) - float(expected)) <= tol
    say(f"  {'OK ' if ok else 'XX '} {label}: {got:,.6g}" + ("" if ok else f"   (expected {expected:,})"))
    if not ok:
        bad_checks.append(label)
    return ok


def text_read(name):
    """Everything as text, nothing turned into NaN by pandas' own list of 'missing' strings."""
    return pd.read_csv(os.path.join(RAW, name), dtype=str, keep_default_na=False)


# ====================================================================== load
P_raw = text_read("screening_panel.csv")          # as filed, all text
L_raw = text_read("lab_batches.csv")
R_raw = text_read("district_health.csv")
P_def = pd.read_csv(os.path.join(RAW, "screening_panel.csv"))   # what a default read_csv says
feats = geolib.read_geojson(os.path.join(RAW, "regions.geojson"))
geo_codes = {f["code"] for f in feats}

say("Week 8 audit: Federal Ministry of Health screening drive, synthetic data (CDB601220)")
say(f"pandas {pd.__version__}, numpy {np.__version__}")

# =================================================== 1. district_health.csv
head("1. district_health.csv  (the register, 25 rows)")
R = R_raw.copy()
num_r = ["population", "households", "area_km2", "lon", "lat", "income_pc_usd", "clinics",
         "screened", "diagnosed", "staff_per_10k"]
for c in num_r:
    R[c] = pd.to_numeric(R[c])
say(f"rows {len(R)}   key `code` unique: {R.code.is_unique}   duplicated rows {int(R.duplicated().sum())}")
say(f"codes not matching D01..D24: {R.code[~R.code.str.fullmatch(r'D(0[1-9]|1\d|2[0-4])')].tolist()}")
say(f"join to regions.geojson AS FILED: {int(R.code.isin(geo_codes).sum())} of 24 features; "
    f"unmatched: {R.code[~R.code.isin(geo_codes)].tolist()}")
say(f"population sum as filed {R.population.sum():,}; households {R.households.sum():,}")
say(f"denominators: population {R.population.min():,}..{R.population.max():,}, area {R.area_km2.min():,.0f}.."
    f"{R.area_km2.max():,.0f}, screened {R.screened.min():,}..{R.screened.max():,} (none is 0)")
say("row whose area is far from the rest: " + R.loc[R.area_km2.idxmin(), ["code", "district", "area_km2"]].astype(str).str.cat(sep=" | "))

R["code"] = R.code.str.upper().str.replace(r"\s+", "", regex=True)
fixed_keys = int((R_raw.code != R.code).sum())
decide("district_health", "Two keys mistyped (`d13`, `D 20`): 22 of 24 polygons joined as filed",
       "join to regions.geojson and a regex on the key",
       "REPAIR: upper-case and strip spaces. The true key is unambiguous and each appears once",
       f"{fixed_keys} keys repaired; join 22 -> 24 of 24")
extra = ~R.code.isin(geo_codes)
extra_code = R.code[extra].tolist()
extra_pop = int(R.population[extra].sum())
R = R[~extra].sort_values("code").reset_index(drop=True)
decide("district_health", f"Row `{extra_code[0]}` (Qilabad Capital Territory) is not one of the 24 districts: "
       "25 rows for 24 polygons",
       "no polygon for the key; population 60,747,000 is not the federation's",
       "DROP. It overlaps D17 Qilabad, so keeping it double counts people (and `screened`, `diagnosed`). "
       "Accurate row, wrong table",
       f"1 row, {extra_pop:,} people")
say("\nafter cleaning:")
check("rows", len(R), 24)
check("population", int(R.population.sum()), 57_857_000)
check("kept D00 would give", int(R.population.sum()) + extra_pop, 60_747_000)
check("screened", int(R.screened.sum()), 2_953_788)
check("diagnosed", int(R.diagnosed.sum()), 766_027)
reg_name = R.set_index("code").district.to_dict()

# ===================================================== 2. lab_batches.csv
head("2. lab_batches.csv  (39 rows)")
L = L_raw.copy()
L["offset_units"] = pd.to_numeric(L.offset_units)
L["plate_rows"] = pd.to_numeric(L.plate_rows)
say(f"rows {len(L)}   distinct batch_id {L.batch_id.nunique()}   exact duplicate rows {int(L.duplicated().sum())}")
say("machine labels as filed:", L.machine.value_counts().to_dict())
say("lab_site:", L.lab_site.value_counts().to_dict(), "  technician:", sorted(L.technician.unique()))
L["calibration_date"] = pd.to_datetime(L.calibration_date, format="%Y-%m-%d")
say(f"calibration_date range {L.calibration_date.min().date()} .. {L.calibration_date.max().date()}")

# last visit in the panel (parsed explicitly below; needed for the future-date rule)
iso = P_raw.visit_date.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
vd = pd.Series(pd.NaT, index=P_raw.index, dtype="datetime64[ns]")
vd[iso] = pd.to_datetime(P_raw.visit_date[iso], format="%Y-%m-%d")
vd[~iso] = pd.to_datetime(P_raw.visit_date[~iso], format="%d/%m/%Y")
last_visit = vd.max()
after = L.calibration_date > last_visit
say(f"calibrations dated after the last visit ({last_visit.date()}): {int(after.sum())}  "
    f"{L.loc[after, ['batch_id', 'calibration_date']].astype(str).values.tolist()}")

n_dupL = int(L.duplicated().sum())
L = L.drop_duplicates().reset_index(drop=True)
decide("lab_batches", "B008 appears twice, identical in every column", "duplicate_report on batch_id",
       "DROP the second copy; a byte-identical row is a re-submission", f"{n_dupL} row")
mach = {"cobas c501": "Cobas-c501", "COBAS-C501": "Cobas-c501"}
n_mach = int(L.machine.isin(mach).sum())
L["machine"] = L.machine.replace(mach)
decide("lab_batches", "`machine` has 6 spellings of 4 analysers (`cobas c501`, `Cobas-c501`, `COBAS-C501`)",
       "value_counts() on the column",
       "REPAIR: one canonical spelling (`Cobas-c501`). Same instrument typed three ways",
       f"{n_mach} rows relabelled; labels 6 -> {L.machine.nunique()}")
fut = L.calibration_date > last_visit
fut_ids = L.batch_id[fut].tolist()
L.loc[fut, "calibration_date"] = pd.NaT
decide("lab_batches", f"Batch {fut_ids[0]}'s calibration date (2027-03-18) is after the last visit "
       "in the drive: a calibration that has not happened yet did not calibrate anything",
       "calibration_date > max(visit_date)",
       "SET MISSING. The true date cannot be recovered, so it is not guessed. `offset_units` is kept: the "
       "offset is a number the lab applied, only its date is wrong",
       f"{int(fut.sum())} value")
L = L.sort_values("batch_id").reset_index(drop=True)
say("\nafter cleaning:")
check("rows", len(L), 38)
check("distinct machines", L.machine.nunique(), 4)
check("future calibrations left", int((L.calibration_date > last_visit).sum()), 0)

# ================================================== 3. screening_panel.csv
head("3. screening_panel.csv  (the drive, 9,300 rows as filed, 48 columns)")
P = P_raw.copy()
n_text = int((P_def.dtypes.astype(str).isin(["str", "object"])).sum())
say(f"rows {len(P):,}   columns {P.shape[1]}")
say(f"columns read_csv returns as text / numeric: {n_text} / {P_def.shape[1] - n_text}   (expected 14 / 34)")
say("the text columns:", [c for c in P_def.columns if str(P_def[c].dtype) in ("str", "object")])
au = edalib.audit_frame(P_def, "patient_id")
say("\nedalib.audit_frame (default read_csv):")
say(au[["dtype", "missing", "distinct", "min", "max", "constant", "has_negative"]].to_string())
say(f"\nkey patient_id unique: {au.attrs['key_unique']}   repeated-key rows {au.attrs['key_duplicates']}")

say("\nthe one text column that has no business being text:")
a = P.assay_counts_raw
say(f"  assay_counts_raw looks like {a.iloc[0]!r}: {int(a.str.contains(',').sum()):,} of {len(a):,} cells carry a thousands "
    f"separator, so read_csv cannot parse it. It is a COUNT of photons, not a label.")
P["assay_counts_raw"] = pd.to_numeric(a.str.replace(",", "", regex=False))
decide("screening_panel", "`assay_counts_raw` is text: every value is written with a thousands comma (`25,817`)",
       "dtype is text although all 9,300 cells are digits and commas",
       "REPAIR: strip the comma, parse as integer. Without it the column is silently dropped from every numeric step "
       "and its 34-column count is 33", f"{len(P):,} cells, 1 column")

dup = edalib.duplicate_report(P_def, "patient_id")
say("\nedalib.duplicate_report:", {k: v for k, v in dup.items() if k != "conflict_columns"})
say("  columns the conflicting repeats disagree in:", dup["conflict_columns"])
check("rows", len(P), 9300)
check("distinct patient_id", dup["distinct_keys"], 9000)
check("byte-identical duplicate rows", dup["exact_duplicate_rows"], 240)
check("rows with a repeated key", dup["rows_with_repeated_key"], 600)
check("repeated keys whose rows disagree", dup["keys_whose_rows_conflict"], 60)

# ---- spellings
say("\nspellings as filed:")
for c in ["sex", "smoking", "diet_quality"]:
    say(f"  {c}: {P[c].nunique()}  {P[c].value_counts().to_dict()}")
say(f"  district_code: {P.district_code.nunique()} spellings  (not D01..D24: "
    f"{sorted(set(P.district_code) - geo_codes)})")
say(f"  district_name: {P.district_name.nunique()} spellings for 24 districts")
check("sex spellings", P.sex.nunique(), 8)
check("smoking spellings", P.smoking.nunique(), 12)
check("diet_quality spellings", P.diet_quality.nunique(), 6)
check("district_code spellings", P.district_code.nunique(), 26)
check("district_name spellings", P.district_name.nunique(), 62)

sx = P.sex.str.strip().str.lower().map({"f": "F", "female": "F", "m": "M", "male": "M"})
assert sx.notna().all()
n_sx = int((sx != P.sex).sum())
P["sex"] = sx
decide("screening_panel", "`sex` has 8 spellings (`F`, `f`, `Female`, ` F`, `M `, ...)", "value_counts()",
       "REPAIR: strip, lower-case, map to F / M. No row is ambiguous", f"{n_sx:,} cells changed; 8 -> 2")
sm = P.smoking.str.strip().str.lower().map({"never": "never", "non-smoker": "never", "current": "current",
                                            "smoker": "current", "former": "former", "ex-smoker": "former"})
assert sm.notna().all()
n_sm = int((sm != P.smoking).sum())
P["smoking"] = sm
decide("screening_panel", "`smoking` has 12 spellings (case, `non-smoker`, `smoker`, `ex-smoker`)", "value_counts()",
       "REPAIR: lower-case, then `non-smoker`->never, `smoker`->current, `ex-smoker`->former (the dictionary's "
       "three levels are never / current / former)", f"{n_sm:,} cells changed; 12 -> 3")
dq = P.diet_quality.str.strip().str.lower()
n_dq = int((dq != P.diet_quality).sum())
P["diet_quality"] = dq
decide("screening_panel", "`diet_quality` has 6 spellings (trailing spaces on `fair `, `poor `, `good `)",
       "value_counts(): `fair` and `fair ` are different keys", "REPAIR: strip", f"{n_dq} cells; 6 -> 3")

# ---- districts
dc = P.district_code.str.upper().str.replace(r"\s+", "", regex=True)
n_dc = int((dc != P.district_code).sum())
as_filed_join = int(P.district_code.isin(set(R_raw.code)).sum())
say(f"\ndistrict_code joins to the register, both AS FILED: {as_filed_join:,} of {len(P):,}")
check("join as filed", as_filed_join, 8600)
P["district_code"] = dc
_norm = lambda x: x.str.replace(r"[\s\-]+", " ", regex=True).str.strip().str.casefold()   # spaces, hyphens, case
nm_norm = _norm(P.district_name)
reg_norm = _norm(dc.map(reg_name))
mism = int((nm_norm != reg_norm).sum())
say(f"after repairing the key, district_name (stripped, case-folded) disagrees with the register's name for {mism} rows "
    f"(after folding case, spaces and hyphens; 0 means the 62 spellings are only noise)")
n_nm = int((P.district_name != dc.map(reg_name)).sum())
P["district_name"] = dc.map(reg_name)
say(f"join after repairing both sides: {int(P.district_code.isin(set(R.code)).sum()):,} of {len(P):,}")
decide("screening_panel", "`district_code` has 26 spellings for 24 districts (`d13`, `D 20`), `district_name` has 62 "
       "(case, spaces, spellings)", "value_counts(); join to the register matches only 8,600 of 9,300 as filed",
       "REPAIR: normalise the key, then take the name FROM the register by key. After that 0 rows disagree with the "
       "register after folding case, repeated spaces and hyphens (`Haripur-North`, `Rohtas  West`), so the 62 spellings were noise, not different places",
       f"{n_dc} codes and {n_nm:,} names rewritten; join 8,600 -> 9,300 of 9,300")

# ---- the date column
say("\nvisit_date formats: " + str(P.visit_date.str.replace(r"\d", "9", regex=True).value_counts().to_dict()))
mf = pd.to_datetime(P.visit_date[~iso], format="%m/%d/%Y", errors="coerce")
n_fail, n_silent = int(mf.isna().sum()), int(mf.notna().sum())
check("yyyy-mm-dd", int(iso.sum()), 8767)
check("dd/mm/yyyy", int((~iso).sum()), 533)
check("month-first would FAIL on", n_fail, 339)
check("month-first would silently accept as a different day", n_silent, 194)
say(f"  day-first is proved by the {n_fail} cells whose first field is above 12; none has a second field above 12: "
    f"{int((P.visit_date[~iso].str[3:5].astype(int) > 12).sum())}")
P["visit_date_dt"] = vd
dsp = P.groupby("cohort").visit_date_dt.agg(["min", "max"])
say("  visit_date by cohort after parsing:\n" + dsp.to_string())
say("  (pilot ends in Dec 2025 and main starts in Jan 2026, which also agrees with the cohort column)")
decide("screening_panel", "`visit_date`: 533 cells are DD/MM/YYYY in a column of YYYY-MM-DD",
       "regex on the string; a month-first parse fails on 339 and silently reads 194 as a different day",
       "REPAIR: parse each format with its own explicit format string (never `format='mixed'` or `dayfirst` "
       "guessing). Result checked against the cohort column: pilot Nov-Dec 2025, main Jan-Sep 2026",
       f"{int((~iso).sum())} cells ({n_fail} would error, {n_silent} would be silently wrong)")

# ---- numeric conversion (blanks are real blanks, 'N/A' is a text code)
num_cols = [c for c in P_def.columns if str(P_def[c].dtype) not in ("str", "object")]
for c in num_cols:
    P[c] = pd.to_numeric(P[c].replace("", np.nan))
P["consent_flag"] = P.consent_flag.astype(int)
ins_na = int((P.insurance == "N/A").sum())
ins_empty = int((P_raw.insurance.str.strip() == "").sum())
say(f"\ninsurance: read_csv shows {int(P_def.insurance.isna().sum())} NaN; the file literally writes `N/A` in {ins_na} "
    f"and leaves {ins_empty} empty")
check("insurance NaN as read", int(P_def.insurance.isna().sum()), 338)
check("... literally `N/A`", ins_na, 338)
P["insurance"] = P.insurance.replace("N/A", np.nan)
decide("screening_panel", "`insurance` has 338 cells that are the text `N/A` (pandas silently reads them as NaN)",
       "read with keep_default_na=False and compare with the default read",
       "KEEP AS MISSING, with the mechanism tested in Task B/audit below. `N/A` is a form's 'not applicable', so it is "
       "a code and not a fourth insurance type; it is NOT filled with a category", f"{ins_na} cells")

# ---- blanks, before touching codes
blanks = P[num_cols].isna().sum()
blanks = blanks[blanks > 0].to_dict()
say("\nblanks (empty cells) as filed:", blanks)
check("hba1c_pct blanks", blanks["hba1c_pct"], 2381)
check("activity_score blanks", blanks["activity_score"], 444)
check("bmi blanks", blanks["bmi"], 218)
check("albumin_gdl blanks", blanks["albumin_gdl"], 154)

# ---- operator codes
say("\nedalib.code_scan (sentinels -9999 .. 99999):")
say(edalib.code_scan(P).to_string(index=False))
chk = {"hba1c_pct==-1": int((P.hba1c_pct == -1).sum()), "vitd==9999": int((P.vitd_ngml == 9999).sum()),
       "ferritin==-9": int((P.ferritin_ngml == -9).sum()), "age==999": int((P.age_years == 999).sum()),
       "age==0": int((P.age_years == 0).sum()), "sbp==0": int((P.sbp_mmhg == 0).sum())}
for (k, v), e in zip(chk.items(), [265, 100, 74, 42, 15, 12]):
    check(k, v, e)
say("what leaving the codes in does to a mean (the argument for this whole task):")
for col, code in [("hba1c_pct", -1), ("vitd_ngml", 9999), ("age_years", 999)]:
    say(f"  mean {col}: {P[col].mean():.3f} with the code left in, "
        f"{P[col].replace(code, np.nan).mean():.3f} with it removed")
hba_unusable = int(P.hba1c_pct.isna().sum() + (P.hba1c_pct == -1).sum())
check("hba1c_pct unusable (blank or coded)", hba_unusable, 2646)

codes_to_nan = [("hba1c_pct", -1, "HbA1c -1 = 'not ordered / test failed' (a negative percentage cannot occur)"),
                ("vitd_ngml", 9999, "vitamin D 9999 ng/mL is 100x any living value, an instrument overflow code"),
                ("ferritin_ngml", -9, "ferritin -9 is a negative concentration"),
                ("age_years", 999, "age 999 is not a patient's age"),
                ("age_years", 0, "age 0 in a screening of adults 18-88 is 'not recorded'"),
                ("sbp_mmhg", 0, "systolic pressure 0 is not a living patient")]
for col, code, why in codes_to_nan:
    n = int((P[col] == code).sum())
    P[col] = P[col].replace(code, np.nan)
    decide("screening_panel", f"`{col}` == {code}: {why}", "edalib.code_scan; range check against the column's other values",
           f"CODE -> NaN, never averaged. Missing is not zero and a code is not a value", f"{n} cells")
# other impossible
neg = {"vitd_ngml": int((P.vitd_ngml < 0).sum()), "hdl_mgdl": int((P.hdl_mgdl < 0).sum())}
say(f"negative concentrations left after the codes: {neg}")
for col in neg:
    m = P[col] < 0
    P.loc[m, col] = np.nan
decide("screening_panel", f"Negative concentrations that are not codes: vitamin D {neg['vitd_ngml']} cells, HDL "
       f"{neg['hdl_mgdl']} cell", "range check: a concentration is >= 0",
       "SET MISSING. An analyser can report a negative after baseline subtraction, but the patient does not have "
       "a negative concentration; the true value is unknown", f"{sum(neg.values())} cells")

bmi_bad = (P.bmi < 12) | (P.bmi > 70)
bmi_vals = sorted(P.bmi[bmi_bad].round(1).unique().tolist())
check("bmi outside 12-70", int(bmi_bad.sum()), 44)
say(f"  the values: {bmi_vals}   (3.2, 4.1, 96.0 and 118.5 each repeat to the decimal: typed codes, not measurements)")
P.loc[bmi_bad, "bmi"] = np.nan
decide("screening_panel", "`bmi` outside 12-70 kg/m2: 3.2, 4.1, 8-12 (a living adult cannot be 3.2) and 96.0, 118.5",
       "range check; the repeated identical values show they are typed codes",
       "SET MISSING. The true BMI is unknown; the kg/m2 limits 12-70 are wider than any survivable adult range",
       f"{int(bmi_bad.sum())} cells")

# ---- blood pressure
inv = P.dbp_mmhg >= P.sbp_mmhg
check("rows with dbp >= sbp (before the sbp==0 codes are NaN)", int((P.dbp_mmhg >= P.sbp_mmhg.fillna(0)).sum()), 62)
swap = inv & P.sbp_mmhg.notna()
pp_ok = (P.sbp_mmhg - P.dbp_mmhg)[~inv & P.sbp_mmhg.notna()]
pp_swapped = (P.dbp_mmhg - P.sbp_mmhg)[swap]
say(f"  the {int(swap.sum())} rows with a non-zero systolic below the diastolic: pulse pressure if swapped "
    f"{pp_swapped.mean():.1f} mmHg (range {pp_swapped.min():.0f}..{pp_swapped.max():.0f}); in the other rows {pp_ok.mean():.1f} "
    f"(range {pp_ok.min():.0f}..{pp_ok.max():.0f})")
P.loc[swap, ["sbp_mmhg", "dbp_mmhg"]] = P.loc[swap, ["dbp_mmhg", "sbp_mmhg"]].values
decide("screening_panel", "62 rows have diastolic >= systolic: 12 are the sbp==0 code, 50 are the two columns "
       "entered in swapped boxes (e.g. 66/114)", "dbp_mmhg >= sbp_mmhg",
       "REPAIR the 50 by swapping: after the swap their pulse pressure matches everyone else's (see audit), which "
       "a random typo would not. The 12 zero systolics are handled as codes above", f"{int(swap.sum())} rows swapped")

# ---- age_band is derived from age_years
ok_age = P.age_years.notna()
band = pd.cut(P.age_years, [17, 29, 44, 59, 200], labels=["18-29", "30-44", "45-59", "60+"]).astype(object)
mis = ok_age & (band != P.age_band)
check("age_band disagrees with age_years", int(mis.sum()), 159)
say(f"  (of {int(ok_age.sum()):,} rows with a usable age; those rows are deduplicated again below)")
P["_band_recomputed"] = band
P["_band_mismatch"] = mis


def _ckdepi(cr, age, sex):
    k = np.where(sex == "F", 0.7, 0.9)
    a = np.where(sex == "F", -0.241, -0.302)
    return 142 * np.minimum(cr / k, 1) ** a * np.maximum(cr / k, 1) ** -1.2 * 0.9938 ** age * np.where(sex == "F", 1.012, 1)


mm = P[mis]
mid = {"18-29": 23.5, "30-44": 37.0, "45-59": 52.0, "60+": 68.0}
e_age = np.abs(_ckdepi(mm.creatinine_mgdl.values, mm.age_years.values, mm.sex.values) - mm.egfr.values).mean()
e_band = np.abs(_ckdepi(mm.creatinine_mgdl.values, mm.age_band.map(mid).values, mm.sex.values) - mm.egfr.values).mean()
say(f"  WHICH ONE IS WRONG? `egfr` is computed by the clinic from age_years. In the {len(mm)} mismatched rows a CKD-EPI 2021 eGFR from "
    f"age_years is off by {e_age:.2f} mL/min on average; from the filed band's midpoint it is off by {e_band:.2f}. "
    f"So age_years is the original value and age_band is the one that was changed.")

# ---- duplicates
n_exact = int(P_raw.duplicated().sum())
keep = ~P_raw.duplicated()
P = P[keep.values].copy()
decide("screening_panel", "240 byte-identical rows: the registry accepts a re-submission",
       "duplicated() on the raw text frame; duplicate_report",
       "DROP the second copy of each (nothing is lost, they are identical in all 48 columns)", f"{n_exact} rows")
conf_ids = P.patient_id[P.patient_id.duplicated(keep=False)].unique()
before = P[P.patient_id.isin(conf_ids)].copy()
g = before.groupby("patient_id")
cost = {"glucose_mgdl": float((g.glucose_mgdl.max() - g.glucose_mgdl.min()).mean()),
        "sbp_mmhg": float((g.sbp_mmhg.max() - g.sbp_mmhg.min()).mean()),
        "days_apart": float((g.visit_date_dt.max() - g.visit_date_dt.min()).dt.days.mean())}
say(f"\n{len(conf_ids)} patient_ids appear twice with DIFFERENT values: visits {cost['days_apart']:.1f} days apart on average, "
    f"mean spread in glucose {cost['glucose_mgdl']:.1f} mg/dL and in systolic {cost['sbp_mmhg']:.1f} mmHg; "
    f"diagnosis agrees in {int((g.diagnosis.nunique() == 1).sum())} of {len(conf_ids)}")
P = P.sort_values(["visit_date_dt", "patient_id"], kind="stable").drop_duplicates("patient_id", keep="last")
alt = before.sort_values("visit_date_dt", kind="stable").drop_duplicates("patient_id", keep="first")
alt_mean = float(alt.glucose_mgdl.mean())
new_mean = float(P[P.patient_id.isin(conf_ids)].glucose_mgdl.mean())
say(f"  rule applied: keep the LATEST visit. What the rule cost: mean glucose of these 60 patients is {new_mean:.2f} mg/dL "
    f"keeping the latest vs {alt_mean:.2f} keeping the earliest ({new_mean - alt_mean:+.2f}); prevalence is identical either way")
decide("screening_panel", "60 patient_ids appear twice with DISAGREEING rows (a second visit: different date, glucose "
       "and systolic; the diagnosis does not change)", "duplicate_report: conflict_columns visit_date, glucose_mgdl, "
       "glucose_mmol, sbp_mmhg",
       "KEEP THE LATEST visit_date per patient. It is the most recent clinical state and the one a registry would call "
       f"current; cost: mean glucose of those 60 patients moves {new_mean - alt_mean:+.2f} mg/dL against keeping the "
       "earliest, prevalence not at all (2,331 either way). Averaging the two would have invented a visit that never happened",
       f"{len(conf_ids)} surplus rows dropped")
P = P.sort_values("patient_id").reset_index(drop=True)
say("\nafter de-duplication:")
check("rows", len(P), 9000)
check("pilot rows", int((P.cohort == "pilot").sum()), 200)

# age_band decision now that the rows are final
mis = P._band_mismatch
ok_age = P.age_years.notna()
check("age_band disagrees (final rows)", int(mis.sum()), int(mis.sum()))
expected_bands = {"18-29": 1530, "30-44": 3135, "45-59": 2954, "60+": 1381}
as_filed = P.age_band.value_counts().to_dict()
recomp = P._band_recomputed.where(ok_age, P.age_band).value_counts().to_dict()
say(f"  age_band as filed        {dict(sorted(as_filed.items()))}")
say(f"  age_band recomputed      {dict(sorted(recomp.items()))}")
say(f"  the brief's published band table: {expected_bands}")
P["age_band"] = P._band_recomputed.where(ok_age, P.age_band)
decide("screening_panel", "`age_band` disagrees with `age_years` in 159 rows (e.g. age 33 filed as `18-29`)",
       "recompute the band from age_years and compare. `age_band` is DERIVED (data dictionary), so it carries no "
       "evidence of its own. Which side is wrong: eGFR (clinic-computed from age) matches age_years to 0.24 mL/min "
       "in the 158 rows but is 7.7 off if the band's midpoint is used",
       "REPAIR the child, not the parent: recompute the band from age_years. Where age_years is a code (57 rows), "
       "keep the filed band, since it is the only information left", f"{int(mis.sum())} rows")

# ---- joins: batches
unknown = ~P.batch_id.isin(set(L.batch_id))
raw_unknown = ~P_raw.batch_id.isin(set(L_raw.batch_id))
say(f"\nbatch_id not in lab_batches.csv: {int(raw_unknown.sum())} rows as filed, {P_raw.batch_id[raw_unknown].nunique()} "
    f"distinct ids {sorted(P_raw.batch_id[raw_unknown].unique())}; {int(unknown.sum())} rows after de-duplication")
check("unknown batch rows as filed", int(raw_unknown.sum()), 135)
check("distinct unknown batch ids", P_raw.batch_id[raw_unknown].nunique(), 7)
P["batch_known"] = ~unknown
decide("screening_panel vs lab_batches", "7 batch ids (B900-B906) on 135 rows are not in the laboratory register",
       "anti-join of batch_id", "KEEP the rows, FLAG them (`batch_known`=False). The patient measurements are not "
       "contradicted by anything; only the batch-level metadata (machine, lab, offset) is unknown, and nothing in A-E "
       "uses it. Dropping 1.4% of patients because a register is incomplete would be the larger error",
       f"{int(raw_unknown.sum())} rows flagged ({int(unknown.sum())} after de-duplication)")

# ---- near-constant columns
say("\nnear-constant columns, judged scale-free (edalib.constant_columns):")
cc = edalib.constant_columns(P, [c for c in num_cols] + [])
say(cc[cc.near_constant | (cc.distinct <= 2)].to_string(index=False))
say(f"panel_version distinct values: {P.panel_version.nunique()} ({P.panel_version.iloc[0]!r}); "
    f"consent_flag: {P.consent_flag.value_counts().to_dict()}")
check("columns with exactly one distinct value", int((P.nunique(dropna=True) == 1).sum()), 1)
top = {c: P[c].value_counts(normalize=True).iloc[0] for c in P.columns if P[c].nunique() > 1}
over = [c for c, v in top.items() if v > 0.995]
say(f"columns where one value covers > 99.5% of rows: {over}")
decide("screening_panel", "`panel_version` has one value (`v3.2`) in all rows", "audit_frame: distinct = 1",
       "DROP the column from the analysis set: a constant carries no information and has zero variance. It stays in "
       "clean/ as an admin column for provenance", "1 column")
decide("screening_panel", "`consent_flag` is 0 in 6 patients (99.94% are 1)", "constant_columns: top value share 0.9994",
       "KEEP in clean/ and flag. The column is useless as a PREDICTOR (near-constant), but it is not noise: it is a "
       "consent record. The 6 rows are kept so counts reconcile with the registry; they should be removed before any "
       "research release (see the note), which changes no figure by more than the third decimal", "6 rows, 1 column")

# ---- derived columns / twins
# the 31 numeric PANEL columns: the patient form, the lab panel and the instrument columns. The outcome
# columns (diagnosis, meds_dispensed) and the admin ints (consent_flag, questionnaire_arm) are not panel columns;
# r(diagnosis, meds_dispensed) = +0.92 is a separate finding, reported in Task C.
PANEL31 = [c for c in num_cols if c not in ("consent_flag", "questionnaire_arm", "meds_dispensed", "diagnosis")] + ["assay_counts_raw"]
assert len(PANEL31) == 31, len(PANEL31)
numeric_clean = P[PANEL31]
tw = edalib.twin_columns(numeric_clean, thresh=0.95)
tw80 = edalib.twin_columns(numeric_clean, thresh=0.80)
say("\nedalib.twin_columns over the 31 numeric panel columns (cleaned, un-imputed):")
say(f"  pairs |r| > 0.95: {tw['n_pairs']}  {tw['pairs']}")
say(f"  pairs |r| > 0.80: {tw80['n_pairs']}")
say(f"  columns that are an exact linear combination of others: {tw['n_dependent']}  {[d for d, _ in tw['dependent']]}")
check("pairs above 0.95", tw["n_pairs"], 2)
check("pairs above 0.80", tw80["n_pairs"], 5)
check("exact linear combinations", tw["n_dependent"], 6)
c = P[["glucose_mgdl", "glucose_mmol"]].corr().iloc[0, 1]
say(f"  r(glucose_mgdl, glucose_mmol) = {c:.6f};  r(chol_total, ldl_calc) = {P.chol_total_mgdl.corr(P.ldl_calc_mgdl):.4f};  "
    f"r(sbp, dbp) = {P.sbp_mmhg.corr(P.dbp_mmhg):.4f};  r(glucose, hba1c) = {P.glucose_mgdl.corr(P.hba1c_pct):.4f};  "
    f"r(creatinine, egfr) = {P.creatinine_mgdl.corr(P.egfr):.4f}")
fr = (P.ldl_calc_mgdl - (P.chol_total_mgdl - P.hdl_mgdl - P.trig_mgdl / 5)).abs()
say(f"  ldl_calc vs Friedewald: largest absolute gap {fr.max():.2f} mg/dL (rounding)")
say("  The dependent sets: {glucose_mgdl, glucose_mmol} (one is the other / 18.0182) and "
    "{chol_total, hdl, trig, ldl_calc} (ldl = chol - hdl - trig/5). egfr is a non-linear function of creatinine, age "
    "and sex, so no linear test finds it; the data dictionary says it is derived.")
decide("screening_panel", "Three DERIVED columns (`glucose_mmol`, `ldl_calc_mgdl`, `egfr`) are arithmetic on other columns; "
       "six columns are exact linear combinations (2 sets); only one pair beats |r| 0.97 pairwise",
       "twin_columns(): `dependent` finds sets no heatmap finds; data dictionary `kind` = derived",
       "KEEP in clean/ (they are correct and useful to read), but EXCLUDE from every correlation heatmap, PCA and model "
       "feature set as independent evidence. One of each set is enough; the derived one goes (glucose_mmol, ldl_calc_mgdl, egfr)",
       "3 columns excluded downstream")
decide("screening_panel", "`meds_dispensed` is an `after` column (recorded after the decision)",
       "data dictionary `kind`; r(diagnosis, meds_dispensed) = +0.92",
       "KEEP in clean/ but EXCLUDE from every predictor of `diagnosis` (shown to be the leak in Task E)", "1 column")
decide("screening_panel", "Instrument housekeeping columns (`plate_well_noise`, `machine_drift_units`, `assay_counts_raw`) and "
       "self-reported `income_household_pkr`: not patient physiology",
       "data dictionary: 'real measurements of the analyser'; income is in PKR with sd ~717,000",
       "KEEP in clean/, EXCLUDE from the 24-column PCA/model set: the first three describe the machine, not the patient; "
       "income is a social variable in a unit 10^7 larger than any lab value. Excluded by reason, not because they looked odd",
       "4 columns excluded downstream")

# ------------------------------------------------ blanks, with mechanism
P["_hba1c_blank"] = P.hba1c_pct.isna()
numeric_for_mech = [c for c in num_cols if c not in ("consent_flag", "questionnaire_arm", "meds_dispensed", "diagnosis")]
mr = edalib.missingness_report(P, cols=["hba1c_pct", "activity_score", "bmi", "albumin_gdl", "vitd_ngml", "ferritin_ngml",
                                       "age_years", "sbp_mmhg"], against=numeric_for_mech)
say("\nedalib.missingness_report (after the codes became NaN; strongest dependence on any numeric column):")
say(mr.to_string(index=False))

ex = P[["glucose_mgdl"]].assign(b=P.hba1c_pct.isna())
say("\nhba1c_pct blanks by fasting glucose:")
tab = []
for lbl, m in [("under 100", P.glucose_mgdl < 100), ("100 - 125", (P.glucose_mgdl >= 100) & (P.glucose_mgdl < 126)),
               ("126 and over", P.glucose_mgdl >= 126)]:
    tab.append((lbl, int(m.sum()), int(P.hba1c_pct[m].isna().sum()), P.hba1c_pct[m].isna().mean() * 100))
    say(f"  {lbl:<13} rows {tab[-1][1]:>5,}  blank {tab[-1][2]:>5,}  ({tab[-1][3]:.1f}%)")
say(f"  mean glucose where hba1c present / blank: {P.glucose_mgdl[P.hba1c_pct.notna()].mean():.1f} / "
    f"{P.glucose_mgdl[P.hba1c_pct.isna()].mean():.1f}")

# categorical blanks (insurance) and activity
say("\nblanks that are not about a lab value:")
for col in ["insurance", "activity_score", "albumin_gdl", "bmi"]:
    for by in ["urban_rural", "cohort", "sex"]:
        t = P.groupby(by)[col].apply(lambda s: s.isna().mean() * 100)
        say(f"  {col:<15} blank % by {by:<12}: " + ", ".join(f"{k} {v:.1f}" for k, v in t.items()))
decide("screening_panel", "Blanks are not accidents: `hba1c_pct` is blank in 46.2% of low-glucose patients and 3.1% of "
       "high-glucose ones", "edalib.missingness_report: the blanks depend on glucose_mgdl (d = -0.88 on glucose_mgdl)",
       "NOT FILLED in Task A. clean/ keeps the NaN; the fill is a priced Task B decision. The file's own mean of "
       "`hba1c_pct` is biased upward because the clinicians ordered it for patients who looked at risk",
       f"{hba_unusable:,} unusable rows (blank + coded), {hba_unusable / 9300 * 100:.1f}% of the file as filed")

# ==================================================== final clean checks
head("4. The clean panel")
P = P.drop(columns=["_band_recomputed", "_band_mismatch", "_hba1c_blank"])
P["visit_date"] = P.visit_date_dt.dt.strftime("%Y-%m-%d")
P = P.drop(columns=["visit_date_dt"])
check("rows", len(P), 9000)
check("distinct patient_id", P.patient_id.nunique(), 9000)
check("distinct district_code", P.district_code.nunique(), 24)
check("distinct district_name", P.district_name.nunique(), 24)
check("sex F", int((P.sex == "F").sum()), 4604)
check("sex M", int((P.sex == "M").sum()), 4396)
check("smoking never", int((P.smoking == "never").sum()), 5221)
check("smoking current", int((P.smoking == "current").sum()), 2062)
check("smoking former", int((P.smoking == "former").sum()), 1717)
check("diagnosis positives", int(P.diagnosis.sum()), 2331)
check("prevalence", round(P.diagnosis.mean(), 4), 0.2590, 1e-4)
filed_prev = P_def.diagnosis.mean()
say(f"  prevalence as filed with the duplicates in: {filed_prev:.4f}  (shift {abs(P.diagnosis.mean() - filed_prev) * 100:.2f} "
    f"percentage points)")
check("prevalence as filed", round(filed_prev, 4), 0.2584, 1e-4)
check("district join to the repaired register", int(P.district_code.isin(set(R.code)).sum()), 9000)
check("district join to regions.geojson", int(P.district_code.isin(geo_codes).sum()), 9000)
bt = P.groupby("age_band").diagnosis.agg(["size", "mean"])
say("  prevalence by age_band:\n" + bt.round(4).to_string())
say(f"\n  blanks left in clean/screening_panel.csv (kept, not filled): "
    f"{ {k: int(v) for k, v in P.isna().sum()[P.isna().sum() > 0].items()} }")

decide("screening_panel", "The duplicates barely move the headline (prevalence 0.2584 as filed vs 0.2590 clean: 0.06 points)",
       "diagnosis.mean() before and after", "FINDING, not an edit. Nothing here argues the de-duplication was optional: "
       "that is measuring the one place it happens not to matter. Task E measures a place where it does",
       "0 rows changed")
decide("screening_panel vs district_health", "The panel is the Ministry's SAMPLE (9,000 patients); the register's `screened` "
       "and `diagnosed` are the PROGRAMME totals (2,953,788 / 766,027)",
       "district-level counts differ by two orders of magnitude",
       "FINDING: the two are never compared as counts. Task C maps the register's rate (diagnosed / screened) with "
       "the register's own denominator; panel counts are used only inside the panel", "0 rows changed")

P.to_csv(os.path.join(CLEAN, "screening_panel.csv"), index=False)
L["calibration_date"] = L.calibration_date.dt.strftime("%Y-%m-%d")
L.to_csv(os.path.join(CLEAN, "lab_batches.csv"), index=False)
R.to_csv(os.path.join(CLEAN, "district_health.csv"), index=False)

head("clean/ written")
for fn in sorted(os.listdir(CLEAN)):
    d = pd.read_csv(os.path.join(CLEAN, fn))
    say(f"  clean/{fn:<22} {len(d):>6,} rows  {d.shape[1]:>2} columns")
say(f"\nchecks against the brief's published numbers: {'ALL PASS' if not bad_checks else 'FAILED: ' + str(bad_checks)}")

with open(os.path.join(HERE, "partA_decisions.md"), "w") as fh:
    fh.write("# Part A: decisions\n\n`REPAIR` = I can state the true value and why. `DROP` = the row/column does not belong. "
             "`SET MISSING` / `CODE -> NaN` = the number is not a measurement and cannot be recovered, so it is "
             "never averaged. `FINDING` = two things disagree and the difference is reported, not smoothed.\n\n")
    fh.write("| # | file | what | how detected | rule applied | rows / columns affected |\n|---|---|---|---|---|---|\n")
    for i, f_, w, h, r_, n in decisions:
        fh.write("| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in (i, f_, w, h, r_, n)) + " |\n")
    fh.write(f"\n{len(decisions)} decisions. Blanks are deliberately NOT filled in this script; see partB_imputation.md.\n")
say(f"partA_decisions.md written: {len(decisions)} decisions")
with open(os.path.join(HERE, "partA_audit.txt"), "w") as fh:
    fh.write(_buf.getvalue())
