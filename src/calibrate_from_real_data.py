"""
calibrate_from_real_data.py  (v2 - revised after methodology review)
-----------------------------------------------------------------------
Derives the SIMULATION FACTORS (hourly usage shape, weekend/weekday
ratio, monthly seasonal multipliers) from REAL building data, instead of
hand-picked values. Uses two real categories from the SAME ASHRAE/BDG2
file already downloaded for the separate validation experiment:
  - "Education"           -> calibrates the TEACHING/OFFICE factor
  - "Lodging/residential" -> calibrates the DORMITORY factor (the
                              closest real category to a dorm)

CHANGES FROM v1, based on methodology review:

 1. SEASONALITY IS NO LONGER FORCED INTO A SHAPE. v1 measured a single
    "amplitude" number and forced it into a two-peak cosine curve,
    which assumes the real data has that exact shape. This version
    instead reports 12 REAL monthly multipliers, measured directly -
    whatever shape the real data actually has (one peak, two peaks, or
    something else) comes through as-is.

 2. EQUAL WEIGHT PER BUILDING, not per hour. v1 pooled every building's
    hours together before averaging, which gives more influence to
    buildings with more complete data. This version computes each
    building's OWN normalized profile first, then averages ACROSS
    buildings - every building counts equally regardless of how many
    hours of data it has.

 3. NO ARTIFICIAL RESCALING. v1 stretched the measured hourly shape into
    a fixed 0.1-1.0 band, which distorts the real ratio between quiet
    and busy hours. This version reports the real measured ratios
    (normalized so the mean = 1.0), with no forced floor or ceiling.

 4. UNCERTAINTY AND PROVENANCE are now recorded for every factor: the
    standard deviation ACROSS buildings (so you can see how much
    buildings disagree with each other, not just the average), the
    measurement period, and how many buildings were excluded and why.

This script does NOT change simulate_data.py or simulate_rooms.py -
by design, so the new calibration numbers can be reviewed before being
used anywhere.

Reads:  data/ashrae/train.csv, data/ashrae/building_metadata.csv
Writes: data/real_calibration_factors.json

Run from the project root:  python3 src/calibrate_from_real_data.py
NOTE: this can take a minute or two, since it reads the full train.csv.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
ASHRAE_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "data" / "ashrae"
DATA_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJECT / "data"

CATEGORIES = {
    "teaching": "Education",
    "dormitory": "Lodging/residential",
}
MIN_BUILDINGS = 5
MIN_HOURS = 8000  # ~a year's worth; buildings below this are excluded (see note in output)

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

for name in ["train.csv", "building_metadata.csv"]:
    if not (ASHRAE_DIR / name).exists():
        sys.exit(f"Missing file: {ASHRAE_DIR / name}\n"
                 f"This needs the same ASHRAE files ashrae_experiment.py uses.")

meta = pd.read_csv(ASHRAE_DIR / "building_metadata.csv")
results = {}

for factor_name, primary_use in CATEGORIES.items():
    print(f"\n{'=' * 60}\n{factor_name.upper()}  (real category: {primary_use})\n{'=' * 60}")
    cat_meta = meta[meta["primary_use"] == primary_use]
    print(f"{primary_use} buildings in the dataset: {len(cat_meta)}")
    if len(cat_meta) < MIN_BUILDINGS:
        print(f"  Too few to calibrate from - skipping '{factor_name}'.")
        continue

    cat_ids = set(cat_meta["building_id"])
    print("  Reading train.csv (this can take a minute)...")
    chunks = []
    for chunk in pd.read_csv(
        ASHRAE_DIR / "train.csv",
        usecols=["building_id", "meter", "timestamp", "meter_reading"],
        dtype={"building_id": "int32", "meter": "int8", "meter_reading": "float32"},
        chunksize=2_000_000,
    ):
        chunk = chunk[(chunk["meter"] == 0) & (chunk["building_id"].isin(cat_ids))]
        chunks.append(chunk)
    raw = pd.concat(chunks, ignore_index=True)
    if len(raw) == 0:
        print(f"  No electricity readings found - skipping '{factor_name}'.")
        continue
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw[raw["meter_reading"] > 0]

    # Data-quality filter, EXPLICITLY documented: buildings need at least
    # MIN_HOURS positive readings to be included. This can exclude
    # buildings with genuine long shutdowns - noted here rather than
    # silently hidden.
    counts = raw.groupby("building_id").size()
    n_before = counts.shape[0]
    good_buildings = counts[counts >= MIN_HOURS].index
    n_excluded = n_before - len(good_buildings)
    raw = raw[raw["building_id"].isin(good_buildings)]
    n_used = raw["building_id"].nunique()
    print(f"  {n_used} buildings kept, {n_excluded} excluded for having fewer than "
         f"{MIN_HOURS:,} positive hourly readings (may include buildings with real "
         f"extended shutdowns, not just bad data).")
    if n_used < MIN_BUILDINGS:
        print(f"  Still too few after cleaning - skipping '{factor_name}'.")
        continue

    period_start = str(raw["timestamp"].min().date())
    period_end = str(raw["timestamp"].max().date())

    raw["hour"] = raw["timestamp"].dt.hour
    raw["dayofweek"] = raw["timestamp"].dt.dayofweek
    raw["is_weekend"] = raw["dayofweek"] >= 5
    raw["month"] = raw["timestamp"].dt.month

    # ---------- FIX: compute each building's OWN profile first, then
    # average ACROSS buildings (equal weight per building, not per hour) ----
    per_building_hourly = []     # one row per building: 24 hourly values
    per_building_weekend_ratio = []
    per_building_monthly = []    # one row per building: 12 monthly values

    for bid, bdf in raw.groupby("building_id"):
        b_mean = bdf["meter_reading"].mean()
        if b_mean <= 0:
            continue
        bdf = bdf.copy()
        bdf["normalized"] = bdf["meter_reading"] / b_mean

        weekday = bdf[~bdf["is_weekend"]]
        if len(weekday) < 24:
            continue
        hourly = weekday.groupby("hour")["normalized"].mean().reindex(range(24))
        per_building_hourly.append(hourly.values)

        wd_mean = weekday["normalized"].mean()
        we = bdf[bdf["is_weekend"]]["normalized"].mean()
        if pd.notna(we) and wd_mean > 0:
            per_building_weekend_ratio.append(we / wd_mean)

        monthly = bdf.groupby("month")["normalized"].mean().reindex(range(1, 13))
        per_building_monthly.append(monthly.values)

    hourly_matrix = np.array(per_building_hourly, dtype=float)     # shape (n_buildings, 24)
    monthly_matrix = np.array(per_building_monthly, dtype=float)   # shape (n_buildings, 12)

    # Mean AND standard deviation ACROSS buildings (equal weight each) -
    # the std tells you how much real buildings disagree with each other.
    hourly_shape_mean = np.nanmean(hourly_matrix, axis=0)
    hourly_shape_std = np.nanstd(hourly_matrix, axis=0)
    monthly_mean = np.nanmean(monthly_matrix, axis=0)
    monthly_std = np.nanstd(monthly_matrix, axis=0)

    weekend_ratio_mean = float(np.mean(per_building_weekend_ratio))
    weekend_ratio_std = float(np.std(per_building_weekend_ratio))

    # No artificial rescaling to a fixed band - report the real measured
    # shape as-is (it is already centered near 1.0 since each building
    # was normalized to its own mean).
    results[factor_name] = {
        "source_category": primary_use,
        "n_buildings_in_dataset": int(len(cat_meta)),
        "n_buildings_used": int(n_used),
        "n_buildings_excluded_incomplete": int(n_excluded),
        "min_hours_required": MIN_HOURS,
        "measurement_period": f"{period_start} to {period_end}",
        "hourly_shape_mean": [round(float(v), 3) for v in hourly_shape_mean],
        "hourly_shape_std_across_buildings": [round(float(v), 3) for v in hourly_shape_std],
        "weekend_ratio_mean": round(weekend_ratio_mean, 3),
        "weekend_ratio_std_across_buildings": round(weekend_ratio_std, 3),
        "monthly_multiplier_mean": {MONTH_NAMES[i]: round(float(monthly_mean[i]), 3) for i in range(12)},
        "monthly_multiplier_std_across_buildings": {MONTH_NAMES[i]: round(float(monthly_std[i]), 3) for i in range(12)},
        "method": "Each building normalized to its own mean, then averaged "
                 "with EQUAL WEIGHT per building (not pooled by hour). No "
                 "rescaling applied to the hourly shape or monthly values.",
    }

    print(f"\n  Measured from {n_used} real buildings, {period_start} to {period_end}:")
    print(f"  weekend_ratio = {weekend_ratio_mean:.3f} (std across buildings: {weekend_ratio_std:.3f})")
    print(f"  Monthly multipliers (1.0 = that building's own yearly average):")
    for i in range(12):
        print(f"    {MONTH_NAMES[i]}: {monthly_mean[i]:.3f}  (std: {monthly_std[i]:.3f})")

with open(DATA_DIR / "real_calibration_factors.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'=' * 60}")
print(f"Saved {DATA_DIR / 'real_calibration_factors.json'}")
print(f"Factors calibrated from real data: {list(results.keys())}")
missing = [k for k in CATEGORIES if k not in results]
if missing:
    print(f"NOT calibrated (too little real data): {missing}")
print("\nThis file is NOT yet used by simulate_data.py or simulate_rooms.py -")
print("review the numbers above first, then decide how to integrate them.")
