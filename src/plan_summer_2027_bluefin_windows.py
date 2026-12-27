import math
import warnings
from datetime import datetime, timedelta

import ephem
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

# ============================================================
# 2027 SUMMER BLUEFIN WINDOW PLANNER
#
# Purpose:
# Rank future summer fishing windows BEFORE real weather forecasts
# exist.
#
# Model:
#   ReLU MLP with one hidden layer of 16 neurons
#   Across 2023-2026 combined, this method only tied the past average for
#   each trip length (see check_planner.py). Treat the ranking as a rough
#   guide, not a booking tool.
#
# Future environmental inputs:
#   Historical monthly climatology from Tanner + Clemente NOAA
#   because actual 2027 weather is unknown months in advance.
#
# IMPORTANT:
# These are PLANNING predictions, not final trip forecasts.
# Once a trip is 5-10 days away, replace climatology with the
# actual marine forecast and rerank.
# ============================================================

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"

# Edit these if you want a different break window.
START_DATE = "2027-06-01"
END_DATE = "2027-08-31"

OUTPUT_ALL = "data/summer_2027_bluefin_all_predictions.csv"
OUTPUT_DATE_RANKINGS = "data/summer_2027_bluefin_date_rankings.csv"
OUTPUT_TOP = "data/summer_2027_bluefin_top_windows.csv"

PACIFIC_TZ = "America/Los_Angeles"

# Same standard trip definitions used in the project.
TRIP_HOURS = {
    "1.5 Day Trip": 36,
    "2 Day Trip": 44,
    "2.5 Day Trip": 60,
    "3 Day Trip": 68,
}

CAT_FEATURES = [
    "Boat",
    "TripType",
    "FishingMonth",
]

NUM_FEATURES = [
    "Anglers",
    "MoonAgeMidDays",
    "MoonIllumMeanPct",
    "MoonWaxing",
    "MoonPhaseSin",
    "MoonPhaseCos",
    "MoonAboveHorizonFraction",
    "MoonlightProxyMean",
    "Regional_WindMeanKt",
    "Regional_WindMaxKt",
    "Regional_WaveMeanFt",
    "Regional_WaveMaxFt",
    "Regional_DomPeriodMeanSec",
    "Regional_AvgPeriodMeanSec",
    "Regional_WaveSteepnessMean",
    "Regional_WaveSteepnessMax",
    "Regional_PressureMeanHPa",
]

FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET = "BluefinPerAngler"

# Representative offshore observer used in the moon-engineering work.
OBSERVER_LAT = "32.5"
OBSERVER_LON = "-118.5"

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ------------------------------------------------------------
# Moon calculations
# ------------------------------------------------------------
def to_utc(dt_local):
    ts = pd.Timestamp(dt_local)
    if ts.tzinfo is None:
        ts = ts.tz_localize(PACIFIC_TZ)
    return ts.tz_convert("UTC").to_pydatetime()

def moon_age_days(dt_utc):
    e = ephem.Date(dt_utc)
    prev_new = ephem.previous_new_moon(e)
    next_new = ephem.next_new_moon(e)
    age = float(e - prev_new)
    cycle = float(next_new - prev_new)
    return age, cycle

def moon_illum_pct(dt_utc):
    obs = ephem.Observer()
    obs.lat = OBSERVER_LAT
    obs.lon = OBSERVER_LON
    obs.date = ephem.Date(dt_utc)
    moon = ephem.Moon(obs)
    return float(moon.phase)

def moon_alt_deg(dt_utc):
    obs = ephem.Observer()
    obs.lat = OBSERVER_LAT
    obs.lon = OBSERVER_LON
    obs.date = ephem.Date(dt_utc)
    moon = ephem.Moon(obs)
    return math.degrees(float(moon.alt))

def moon_features(fishing_start_local, fishing_end_local):
    start_utc = to_utc(fishing_start_local)
    end_utc = to_utc(fishing_end_local)
    midpoint_utc = start_utc + (end_utc - start_utc) / 2

    age, cycle = moon_age_days(midpoint_utc)
    phase_angle = 2 * math.pi * (age / cycle)

    # Waxing if midpoint age is in first half of lunar cycle.
    waxing = 1 if age <= cycle / 2 else 0

    # Sample every 2 hours across the fishing window,
    # matching the earlier feature engineering approach.
    sample_times = []
    t = start_utc
    while t <= end_utc:
        sample_times.append(t)
        t += timedelta(hours=2)

    if sample_times[-1] < end_utc:
        sample_times.append(end_utc)

    illum = np.array([moon_illum_pct(x) for x in sample_times], dtype=float)
    alt = np.array([moon_alt_deg(x) for x in sample_times], dtype=float)

    above = alt > 0
    above_fraction = float(above.mean())

    # Same conceptual proxy: illumination weighted by positive altitude.
    alt_weight = np.clip(np.sin(np.radians(alt)), 0, None)
    moonlight_proxy = (illum / 100.0) * alt_weight

    return {
        "MoonAgeMidDays": age,
        "MoonIllumMeanPct": float(illum.mean()),
        "MoonWaxing": waxing,
        "MoonPhaseSin": math.sin(phase_angle),
        "MoonPhaseCos": math.cos(phase_angle),
        "MoonAboveHorizonFraction": above_fraction,
        "MoonlightProxyMean": float(moonlight_proxy.mean()),
    }

# ------------------------------------------------------------
# Fishing window engineering
# ------------------------------------------------------------
def fishing_window(return_date, trip_type):
    """
    Historical assumption:
      report Date = return date
      estimated return = 06:00 local
      8 h transit each way
    """
    trip_hours = TRIP_HOURS[trip_type]

    estimated_return = pd.Timestamp(return_date).tz_localize(PACIFIC_TZ) + pd.Timedelta(hours=6)
    estimated_departure = estimated_return - pd.Timedelta(hours=trip_hours)

    fishing_start = estimated_departure + pd.Timedelta(hours=8)
    fishing_end = estimated_return - pd.Timedelta(hours=8)

    return fishing_start, fishing_end

def fishing_month(return_date, trip_type):
    """Month of the fishing midpoint, the same rule engineer_moon_features.py uses."""
    fishing_start, fishing_end = fishing_window(return_date, trip_type)
    return (fishing_start + (fishing_end - fishing_start) / 2).month

def main():
    # ------------------------------------------------------------
    # Load historical data
    # ------------------------------------------------------------
    df = pd.read_csv(INPUT_FILE)

    required = FEATURES + [TARGET, "FishingYear"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    model_df = df.dropna(subset=required).copy()

    print("=" * 92)
    print("2027 SUMMER BLUEFIN WINDOW PLANNER")
    print("=" * 92)
    print(f"Training trips available: {len(model_df):,}")

    # ------------------------------------------------------------
    # Choose boats with enough recent history
    # ------------------------------------------------------------
    boat_counts = model_df.groupby("Boat").size()
    recent_counts = (
        model_df[model_df["FishingYear"] >= 2025]
        .groupby("Boat")
        .size()
    )

    eligible_boats = [
        boat for boat in boat_counts.index
        if boat_counts.get(boat, 0) >= 50
        and recent_counts.get(boat, 0) >= 10
    ]

    if not eligible_boats:
        raise RuntimeError("No boats passed the history thresholds.")

    print(f"Eligible boats with adequate history: {len(eligible_boats)}")
    print(", ".join(sorted(eligible_boats)))

    # ------------------------------------------------------------
    # Monthly environmental climatology
    # ------------------------------------------------------------
    env_cols = [c for c in NUM_FEATURES if c.startswith("Regional_")]

    monthly_env = (
        model_df.groupby("FishingMonth")[env_cols]
        .median()
    )

    # Passenger medians by boat/trip type with fallbacks.
    boat_trip_anglers = (
        model_df.groupby(["Boat", "TripType"])["Anglers"]
        .median()
    )

    trip_anglers = (
        model_df.groupby("TripType")["Anglers"]
        .median()
    )

    # ------------------------------------------------------------
    # Fit the small MLP on ALL available history
    # through 2026 for 2027 deployment.
    # ------------------------------------------------------------
    prep = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_FEATURES,
            ),
            ("num", StandardScaler(), NUM_FEATURES),
        ],
        sparse_threshold=0,
    )

    X_train = prep.fit_transform(model_df[FEATURES])
    y_train = model_df[TARGET].to_numpy()

    mlp = MLPRegressor(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="adam",
        alpha=0.01,
        batch_size=128,
        learning_rate_init=0.001,
        max_iter=1,
        shuffle=True,
        random_state=42,
        warm_start=False,
    )

    # Fixed from prior chronological model selection.
    for _ in range(10):
        mlp.partial_fit(X_train, y_train)

    # ------------------------------------------------------------
    # Build future candidate trips
    # ------------------------------------------------------------
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    rows = []

    for return_date in dates:
        for trip_type in TRIP_HOURS:
            month = fishing_month(return_date, trip_type)

            if month not in monthly_env.index:
                continue

            env = monthly_env.loc[month]

            fishing_start, fishing_end = fishing_window(return_date, trip_type)
            moon = moon_features(fishing_start, fishing_end)

            for boat in eligible_boats:
                anglers = boat_trip_anglers.get((boat, trip_type), np.nan)

                if pd.isna(anglers):
                    anglers = trip_anglers.get(trip_type, np.nan)

                if pd.isna(anglers):
                    continue

                row = {
                    "ReturnDate": return_date.date().isoformat(),
                    "Boat": boat,
                    "TripType": trip_type,
                    "FishingMonth": month,
                    "Anglers": float(anglers),
                    "FishingStart": fishing_start.isoformat(),
                    "FishingEnd": fishing_end.isoformat(),
                }

                row.update(moon)

                for col in env_cols:
                    row[col] = float(env[col])

                rows.append(row)

    future = pd.DataFrame(rows)

    if future.empty:
        raise RuntimeError("No future candidate rows were created.")

    future["PredictedBluefinPerAngler"] = mlp.predict(prep.transform(future[FEATURES]))

    # ------------------------------------------------------------
    # Rank each boat/trip/date candidate
    # ------------------------------------------------------------
    future["OverallPercentile"] = (
        future["PredictedBluefinPerAngler"]
        .rank(pct=True)
        .mul(100)
    )

    # Percentile inside each trip type makes 1.5d vs 3d comparisons fairer.
    future["TripTypePercentile"] = (
        future.groupby("TripType")["PredictedBluefinPerAngler"]
        .rank(pct=True)
        .mul(100)
    )

    future = future.sort_values(
        "PredictedBluefinPerAngler",
        ascending=False,
    )

    future.to_csv(OUTPUT_ALL, index=False)

    # ------------------------------------------------------------
    # Date-level score:
    # Average across eligible boats for each date + trip type.
    # This isolates the calendar window from choosing a specific boat.
    # ------------------------------------------------------------
    date_rank = (
        future.groupby(["ReturnDate", "TripType"], as_index=False)
        .agg(
            MeanPredictedBluefinPerAngler=("PredictedBluefinPerAngler", "mean"),
            MedianPredictedBluefinPerAngler=("PredictedBluefinPerAngler", "median"),
            BestBoatPrediction=("PredictedBluefinPerAngler", "max"),
            BoatsScored=("Boat", "nunique"),
            MoonIllumMeanPct=("MoonIllumMeanPct", "mean"),
            MoonAgeMidDays=("MoonAgeMidDays", "mean"),
            Regional_WindMeanKt=("Regional_WindMeanKt", "mean"),
            Regional_WaveMeanFt=("Regional_WaveMeanFt", "mean"),
            Regional_DomPeriodMeanSec=("Regional_DomPeriodMeanSec", "mean"),
        )
    )

    date_rank["TripTypePercentile"] = (
        date_rank.groupby("TripType")["MeanPredictedBluefinPerAngler"]
        .rank(pct=True)
        .mul(100)
    )

    date_rank = date_rank.sort_values(
        ["TripType", "MeanPredictedBluefinPerAngler"],
        ascending=[True, False],
    )

    date_rank.to_csv(OUTPUT_DATE_RANKINGS, index=False)

    # ------------------------------------------------------------
    # Top 10 calendar windows per trip type
    # ------------------------------------------------------------
    top = (
        date_rank.groupby("TripType", group_keys=False)
        .head(10)
        .copy()
    )

    top.to_csv(OUTPUT_TOP, index=False)

    print("\n" + "=" * 92)
    print("TOP 10 SUMMER WINDOWS BY TRIP TYPE")
    print("=" * 92)

    for trip_type in TRIP_HOURS:
        z = top[top["TripType"] == trip_type].copy()

        print(f"\n{trip_type}")
        print(
            z[
                [
                    "ReturnDate",
                    "MeanPredictedBluefinPerAngler",
                    "TripTypePercentile",
                    "MoonIllumMeanPct",
                ]
            ]
            .head(10)
            .to_string(index=False)
        )

    print("\n" + "=" * 92)
    print("IMPORTANT")
    print("=" * 92)
    print(
        "These are long-range planning scores using historical monthly environmental "
        "climatology, NOT actual 2027 weather. Use them to identify promising calendar "
        "windows. Re-run with real wind/wave forecasts once a trip is close enough for "
        "marine forecasting."
    )

    print("\nCreated:")
    print(OUTPUT_ALL)
    print(OUTPUT_DATE_RANKINGS)
    print(OUTPUT_TOP)


if __name__ == "__main__":
    main()
