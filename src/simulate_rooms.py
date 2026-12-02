"""
simulate_rooms.py
-------------------
Generates realistic hourly electricity data for individual ROOMS inside
one chosen dormitory building, since the supervisor asked to be able to
select individual rooms within the dormitory, not just the whole building.

Uses the SAME real-data-calibrated dormitory factors as simulate_data.py
(hourly shape, weekend ratio), when calibrate_from_real_data.py (v2) has
been run - so a room's pattern is grounded in the same evidence as the
whole building's, not a separate set of guesses.

The SEASONAL swing is deliberately kept as the original assumed cosine
curve (DEFAULT_SEASONAL_AMPLITUDE), even when a calibration file exists -
same reason as simulate_data.py: the real monthly multipliers measured
from ASHRAE/BDG2 came back almost flat because that dataset pools
buildings from many different, anonymized US climate zones, canceling
out the real seasonal signal. Using that flat real number would make the
simulation less realistic for Shanghai, not more, so it stays a
documented assumption.

Reads:  ../data/building_metadata.csv (for the chosen dorm's floor area)
       ../data/real_calibration_factors.json (if present)
Writes: ../data/rooms_simulated.csv

Run from the project root:  python3 src/simulate_rooms.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

np.random.seed(123)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"

DORM_BUILDING_ID = "9"
ROOMS_PER_BUILDING = 20

buildings = pd.read_csv(DATA_DIR / "building_metadata.csv", dtype={"building_id": str})
dorm = buildings[buildings.building_id == DORM_BUILDING_ID].iloc[0]

YEAR = 2026
timestamps = pd.date_range(start=f"{YEAR}-01-01", end=f"{YEAR}-12-31 23:00", freq="h")

DEFAULT_DORM_PATTERN = [0.5,0.4,0.3,0.3,0.3,0.35,0.5,0.6,0.4,0.3,0.3,0.35,
                        0.4,0.35,0.3,0.35,0.5,0.7,0.9,1.0,1.0,0.9,0.7,0.6]
DEFAULT_WEEKEND_RATIO = 0.72
# Kept as an assumption - see module docstring on why the real measured
# seasonal signal isn't usable here.
DEFAULT_SEASONAL_AMPLITUDE = 0.35

# v2 calibration schema: hourly_shape_mean / weekend_ratio_mean (NOT the
# old v1 keys hourly_shape / weekend_ratio / seasonal_amplitude).
calib_path = DATA_DIR / "real_calibration_factors.json"
dorm_pattern = DEFAULT_DORM_PATTERN
weekend_ratio = DEFAULT_WEEKEND_RATIO
seasonal_amplitude = DEFAULT_SEASONAL_AMPLITUDE
if calib_path.exists():
    with open(calib_path) as f:
        calibration = json.load(f)
    if "dormitory" in calibration:
        c = calibration["dormitory"]
        dorm_pattern = c["hourly_shape_mean"]
        weekend_ratio = c["weekend_ratio_mean"]
        print(f"[calibration] Using REAL measured dorm factors from "
             f"{c['n_buildings_used']} {c['source_category']} buildings "
             f"({c['measurement_period']}) - weekend_ratio={weekend_ratio} "
             f"(std across buildings: {c['weekend_ratio_std_across_buildings']}). "
             f"Seasonal amplitude kept as the {DEFAULT_SEASONAL_AMPLITUDE} assumption "
             f"(real monthly signal was unreliable - climate-pooled dataset).")
    else:
        print("[calibration] real_calibration_factors.json found, but no 'dormitory' "
             "entry in it - using default assumed values instead.")
else:
    print("[calibration] No real_calibration_factors.json found - using default "
         "assumed values. Run calibrate_from_real_data.py for evidence-based factors.")


def season_of(month):
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "fall"


day_of_year = timestamps.dayofyear.values
seasonal_factor = 1.0 + seasonal_amplitude * np.cos((day_of_year - 15) / 365 * 4 * np.pi)
is_break = ((timestamps.month == 1) | (timestamps.month == 7) | (timestamps.month == 8))
break_factor = np.where(is_break, 0.4, 1.0)
weekend_factor = np.where(timestamps.dayofweek >= 5, weekend_ratio, 1.0)

room_base_load = (dorm["floor_area_m2"] / ROOMS_PER_BUILDING) / 100

rows = []
for room_num in range(1, ROOMS_PER_BUILDING + 1):
    room_id = f"{DORM_BUILDING_ID}-{100 + room_num}"
    shape = np.array(dorm_pattern)[timestamps.hour]

    room_intensity = np.random.normal(1.0, 0.18)
    noise = np.random.normal(1.0, 0.10, len(timestamps))

    consumption = room_base_load * shape * seasonal_factor * break_factor * weekend_factor * room_intensity * noise
    consumption = np.maximum(consumption, 0)

    rows.append(pd.DataFrame({
        "room_id": room_id,
        "building_id": DORM_BUILDING_ID,
        "room_number": 100 + room_num,
        "timestamp": timestamps,
        "hour": timestamps.hour,
        "day_of_week": timestamps.dayofweek,
        "is_weekend": (timestamps.dayofweek >= 5).astype(int),
        "month": timestamps.month,
        "season": [season_of(m) for m in timestamps.month],
        "is_break": is_break.astype(int),
        "consumption_kwh": np.round(consumption, 3),
    }))

df = pd.concat(rows, ignore_index=True)

# ---------- Inject two DIFFERENT realistic anomalies, simulating a real
# 4-room floor: two normal rooms (9-101, 9-110) as comparison baselines,
# and two rooms with distinct problem types. ----
df["is_injected_anomaly"] = 0


def inject(room_id, start, end, multiplier, note):
    mask = (df["room_id"] == room_id) & \
          (df["timestamp"] >= start) & (df["timestamp"] <= end)
    df.loc[mask, "consumption_kwh"] = (df.loc[mask, "consumption_kwh"] * multiplier).round(3)
    df.loc[mask, "is_injected_anomaly"] = 1
    print(f"  Injected: {note} ({mask.sum()} hours affected)")


print("\nInjecting floor anomaly scenarios (4 tracked rooms):")
inject(f"{DORM_BUILDING_ID}-105", f"{YEAR}-12-27 00:00", f"{YEAR}-12-29 23:00", 2.3,
      "Room 105, Dec 27-29, +130% all hours (AC left on)")

mask_nights = (df["room_id"] == f"{DORM_BUILDING_ID}-115") & \
    (df["timestamp"].dt.hour >= 1) & (df["timestamp"].dt.hour <= 5) & \
    (df["timestamp"] >= f"{YEAR}-12-20 00:00") & (df["timestamp"] <= f"{YEAR}-12-24 23:00")
df.loc[mask_nights, "consumption_kwh"] = (df.loc[mask_nights, "consumption_kwh"] * 1.9).round(3)
df.loc[mask_nights, "is_injected_anomaly"] = 1
print(f"  Injected: Room 115, Dec 20-24, 01:00-05:00 only, +90% "
     f"(equipment left running overnight) ({mask_nights.sum()} hours affected)")
print("Rooms 9-101 and 9-110 kept clean as normal comparison baselines")

df.to_csv(DATA_DIR / "rooms_simulated.csv", index=False)
print(f"\nCreated rooms_simulated.csv with {len(df):,} rows "
     f"for {ROOMS_PER_BUILDING} rooms in Dormitory {DORM_BUILDING_ID}.")
print(f"Avg per room: {df['consumption_kwh'].mean():.3f} kWh/hour")
