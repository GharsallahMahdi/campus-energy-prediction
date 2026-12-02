"""
simulate_data.py
-----------------
Creates fake (but now evidence-grounded) hourly electricity consumption
data for every building on campus, for a FULL YEAR, since real meter
data isn't available yet.

WHERE THE FACTORS COME FROM (this is the part the supervisor asked for
evidence on): the hourly usage shape and the weekend/weekday ratio are no
longer just assumed numbers. If you have run calibrate_from_real_data.py
(v2), this script uses the REAL empirical values it measured from actual
buildings in the ASHRAE/BDG2 dataset (Education buildings for
teaching/office types, Lodging/residential buildings for dormitories) -
the same real file you already downloaded for the separate ASHRAE
validation. If that calibration file doesn't exist yet, this falls back
to the original hand-picked values, clearly logged as such.

The SEASONAL swing is deliberately kept as the original assumed cosine
curve (DEFAULT_SEASONAL_AMPLITUDE), even when a calibration file exists.
Reason: the real monthly multipliers measured from ASHRAE/BDG2 came back
almost flat, because that dataset anonymizes building locations and
pools together buildings from many different US climate zones - the
real seasonal signal cancels out rather than reflecting Shanghai's
actual winter/summer swing. Using that flat real number would make the
simulation LESS realistic, not more, so the seasonal amplitude stays a
documented assumption rather than a real measured value.

Output: ../data/campus_energy_simulated.csv
Columns: building_id, timestamp, hour, day_of_week, is_weekend, month,
         season, is_break, consumption_kwh
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

np.random.seed(42)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"

buildings = pd.read_csv(DATA_DIR / "building_metadata.csv")

YEAR = 2026
timestamps = pd.date_range(start=f"{YEAR}-01-01", end=f"{YEAR}-12-31 23:00", freq="h")

# ---------- Original hand-picked shapes (the fallback, used only for a
# category with no real calibration available) ----------
DEFAULT_PATTERNS = {
    "academic": [0.1,0.1,0.1,0.1,0.1,0.15,0.3,0.6,0.9,1.0,1.0,0.95,
                 0.7,0.9,1.0,0.95,0.8,0.5,0.3,0.2,0.15,0.1,0.1,0.1],
    "dorm":     [0.5,0.4,0.3,0.3,0.3,0.35,0.5,0.6,0.4,0.3,0.3,0.35,
                 0.4,0.35,0.3,0.35,0.5,0.7,0.9,1.0,1.0,0.9,0.7,0.6],
    "sports":   [0.05,0.05,0.05,0.05,0.05,0.1,0.2,0.3,0.4,0.4,0.4,0.4,
                 0.5,0.4,0.4,0.5,0.7,1.0,1.0,0.9,0.6,0.3,0.1,0.05],
    "cafeteria":[0.1,0.1,0.1,0.1,0.1,0.2,0.6,1.0,0.6,0.3,0.3,0.9,
                 1.0,0.6,0.3,0.3,0.5,1.0,1.0,0.6,0.3,0.2,0.1,0.1],
    "library":  [0.2,0.2,0.2,0.2,0.2,0.2,0.3,0.6,0.9,1.0,1.0,1.0,
                 0.8,0.9,1.0,1.0,0.9,0.8,0.9,1.0,0.9,0.6,0.4,0.3],
    "admin":    [0.1,0.1,0.1,0.1,0.1,0.15,0.3,0.6,0.9,1.0,1.0,0.9,
                 0.6,0.9,1.0,0.9,0.6,0.3,0.15,0.1,0.1,0.1,0.1,0.1],
}
DEFAULT_WEEKEND_RATIO = {"dorm": 0.72, "_other": 0.6}
# Kept as an assumption for everyone - see note at the top of this file on
# why the real measured seasonal signal isn't usable here.
DEFAULT_SEASONAL_AMPLITUDE = 0.35

# ---------- Load real calibration if available (v2 schema:
# hourly_shape_mean / weekend_ratio_mean - NOT the old v1 keys
# hourly_shape / weekend_ratio / seasonal_amplitude) ----------
calib_path = DATA_DIR / "real_calibration_factors.json"
calibration = {}
if calib_path.exists():
    with open(calib_path) as f:
        calibration = json.load(f)
    print(f"[calibration] Found {calib_path.name} - using REAL measured factors "
         f"where available: {list(calibration.keys())}")
else:
    print(f"[calibration] No {calib_path.name} found - using the original hand-picked "
         f"factors for everything. Run calibrate_from_real_data.py for evidence-based values.")

patterns = dict(DEFAULT_PATTERNS)
weekend_ratio = dict(DEFAULT_WEEKEND_RATIO)
# Seasonal amplitude is ALWAYS the assumed value - never overwritten by
# calibration, by design (see module docstring).
seasonal_amplitude_by_type = {t: DEFAULT_SEASONAL_AMPLITUDE for t in DEFAULT_PATTERNS}

if "teaching" in calibration:
    c = calibration["teaching"]
    patterns["academic"] = c["hourly_shape_mean"]
    weekend_ratio["_other"] = c["weekend_ratio_mean"]
    print(f"  academic/teaching: REAL (from {c['n_buildings_used']} {c['source_category']} "
         f"buildings, {c['measurement_period']}) - weekend_ratio={c['weekend_ratio_mean']} "
         f"(std across buildings: {c['weekend_ratio_std_across_buildings']}); "
         f"seasonal amplitude kept as the {DEFAULT_SEASONAL_AMPLITUDE} assumption "
         f"(real monthly signal was unreliable - climate-pooled dataset)")
else:
    print(f"  academic/teaching: using default assumed values (no real calibration found)")

if "dormitory" in calibration:
    c = calibration["dormitory"]
    patterns["dorm"] = c["hourly_shape_mean"]
    weekend_ratio["dorm"] = c["weekend_ratio_mean"]
    print(f"  dorm: REAL (from {c['n_buildings_used']} {c['source_category']} "
         f"buildings, {c['measurement_period']}) - weekend_ratio={c['weekend_ratio_mean']} "
         f"(std across buildings: {c['weekend_ratio_std_across_buildings']}); "
         f"seasonal amplitude kept as the {DEFAULT_SEASONAL_AMPLITUDE} assumption "
         f"(real monthly signal was unreliable - climate-pooled dataset)")
else:
    print(f"  dorm: using default assumed values (no real calibration found)")


def season_of(month):
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "fall"


day_of_year = timestamps.dayofyear.values

rows = []
for _, b in buildings.iterrows():
    base_load = b["floor_area_m2"] / 100
    btype = b["building_type"]
    shape = patterns.get(btype, patterns["academic"])
    shape_arr = np.array(shape)[timestamps.hour]

    # Seasonal multiplier - same two-peak cosine shape as before, always
    # the assumed amplitude (never replaced by a real measured value -
    # see module docstring for why).
    amp = seasonal_amplitude_by_type.get(btype, DEFAULT_SEASONAL_AMPLITUDE)
    seasonal_factor = 1.0 + amp * np.cos((day_of_year - 15) / 365 * 4 * np.pi)

    # Weekend factor - real measured ratio when available, instead of
    # always assuming 0.6 (non-dorm) / 0.72 (dorm).
    is_weekend_ts = timestamps.dayofweek >= 5
    w_ratio = weekend_ratio.get("dorm" if btype == "dorm" else "_other", DEFAULT_WEEKEND_RATIO["_other"])
    weekday_factor = np.where(is_weekend_ts, w_ratio, 1.0)

    # Dorms (and other buildings) are much emptier during academic breaks
    is_break = ((timestamps.month == 1) | (timestamps.month == 7) | (timestamps.month == 8))
    break_factor = np.where(is_break & (btype == "dorm"), 0.4, 1.0)
    break_factor = np.where(is_break & (btype != "dorm"), 0.3, break_factor)

    noise = np.random.normal(1.0, 0.08, len(timestamps))

    consumption = (base_load * shape_arr * weekday_factor
                  * seasonal_factor * break_factor * noise)
    consumption = np.maximum(consumption, 0)

    rows.append(pd.DataFrame({
        "building_id": b["building_id"],
        "timestamp": timestamps,
        "hour": timestamps.hour,
        "day_of_week": timestamps.dayofweek,
        "is_weekend": (timestamps.dayofweek >= 5).astype(int),
        "month": timestamps.month,
        "season": [season_of(m) for m in timestamps.month],
        "is_break": is_break.astype(int),
        "consumption_kwh": np.round(consumption, 2),
    }))

df = pd.concat(rows, ignore_index=True)

# ---------- Inject a few realistic anomalies, for testing the anomaly
# detector later. Clearly flagged (is_injected_anomaly) so they're never
# confused with real problems. ----
df["is_injected_anomaly"] = 0
rng2 = np.random.RandomState(99)


def inject(building_id, start, end, multiplier, note):
    mask = (df["building_id"] == building_id) & \
          (df["timestamp"] >= start) & (df["timestamp"] <= end)
    df.loc[mask, "consumption_kwh"] = (df.loc[mask, "consumption_kwh"] * multiplier).round(2)
    df.loc[mask, "is_injected_anomaly"] = 1
    print(f"  Injected: {note}")


print("\nInjecting test anomalies (for the anomaly-detector demo):")
inject("H", f"{YEAR}-11-16 12:00", f"{YEAR}-11-16 14:00", 2.4,
      "Building H, Nov 16, 12-14h: AC left on during lunch (2.4x normal)")
inject("3", f"{YEAR}-11-20 00:00", f"{YEAR}-11-23 23:00", 1.8,
      "Dormitory 3, Nov 20-23: sustained high usage, +80% (e.g. faulty appliance)")
inject("J", f"{YEAR}-12-05 01:00", f"{YEAR}-12-05 05:00", 6.0,
      "Building J, Dec 5, 01-05h: equipment left running overnight")
inject("17", f"{YEAR}-12-10 18:00", f"{YEAR}-12-10 18:00", 3.5,
      "Dormitory 17, Dec 10, 18h: brief sharp spike")
inject("4", f"{YEAR}-12-26 00:00", f"{YEAR}-12-31 23:00", 1.7,
      "Dormitory 4, Dec 26-31: sustained high usage (+70%), for the monthly-bill alert demo")

df.to_csv(DATA_DIR / "campus_energy_simulated.csv", index=False)
print(f"\nCreated campus_energy_simulated.csv with {len(df):,} rows "
     f"for {buildings.shape[0]} buildings over the full year {YEAR}.")
print(df.head(3))
print("\nSeasonal average consumption (sanity check):")
print(df.groupby("season")["consumption_kwh"].mean().round(2))
