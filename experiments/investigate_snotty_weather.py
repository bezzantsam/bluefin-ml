import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ============================================================
# INVESTIGATE "SNOTTY WEATHER = BETTER BLUEFIN FISHING?"
#
# Input:
#   bluefin_sd_moon_environment_2020_2026.csv
#
# Chronological evaluation:
#   Train:      2020-2024
#   Validation: 2025
#   Test:       2026
#
# IMPORTANT:
# Baseline and environmental models are evaluated on THE SAME
# complete-case rows so the comparison is apples-to-apples.
# ============================================================

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"
TARGET = "BluefinPerAngler"

CAT_FEATURES = [
    "Boat",
    "TripType",
    "FishingMonth",
]

BASE_NUM = [
    "Anglers",
    "MoonAgeMidDays",
    "MoonIllumMeanPct",
    "MoonWaxing",
    "MoonPhaseSin",
    "MoonPhaseCos",
    "MoonAboveHorizonFraction",
    "MoonlightProxyMean",
]

DURING_ENV = [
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

PRE12_ENV = [
    "Regional_Pre12_WindMeanKt",
    "Regional_Pre12_WindMaxKt",
    "Regional_Pre12_WaveMeanFt",
    "Regional_Pre12_WaveMaxFt",
    "Regional_Pre12_DomPeriodMeanSec",
    "Regional_Pre12_AvgPeriodMeanSec",
    "Regional_Pre12_WaveSteepnessMean",
    "Regional_Pre12_WaveSteepnessMax",
    "Regional_Pre12_PressureMeanHPa",
]

PRE24_ENV = [
    "Regional_Pre24_WindMeanKt",
    "Regional_Pre24_WindMaxKt",
    "Regional_Pre24_WaveMeanFt",
    "Regional_Pre24_WaveMaxFt",
    "Regional_Pre24_DomPeriodMeanSec",
    "Regional_Pre24_AvgPeriodMeanSec",
    "Regional_Pre24_WaveSteepnessMean",
    "Regional_Pre24_WaveSteepnessMax",
    "Regional_Pre24_PressureMeanHPa",
]

def metrics(y_true, pred):
    return {
        "RMSE": mean_squared_error(y_true, pred) ** 0.5,
        "MAE": mean_absolute_error(y_true, pred),
        "R2": r2_score(y_true, pred),
    }

def make_pipeline(model, numeric_features):
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
            ("num", "passthrough", numeric_features),
        ]
    )
    return Pipeline([
        ("prep", prep),
        ("model", model),
    ])

def evaluate_model(name, model, numeric_features, df):
    feature_cols = CAT_FEATURES + numeric_features

    train = df[df["FishingYear"] <= 2024].copy()
    val = df[df["FishingYear"] == 2025].copy()
    test = df[df["FishingYear"] == 2026].copy()

    pipe = make_pipeline(model, numeric_features)
    pipe.fit(train[feature_cols], train[TARGET])

    pred_train = pipe.predict(train[feature_cols])
    pred_val = pipe.predict(val[feature_cols])
    pred_test = pipe.predict(test[feature_cols])

    out = []
    for split_name, y, pred in [
        ("Train 2020-2024", train[TARGET], pred_train),
        ("Validation 2025", val[TARGET], pred_val),
        ("Test 2026", test[TARGET], pred_test),
    ]:
        m = metrics(y, pred)
        out.append({
            "Model": name,
            "Split": split_name,
            "N": len(y),
            **m,
        })

    return pipe, pd.DataFrame(out), val, test, pred_val, pred_test

# ------------------------------------------------------------
# Load + fair complete-case dataset
# ------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

needed = (
    ["FishingYear", "Boat", "TripType", "FishingMonth", TARGET, "AnyBluefin"]
    + CAT_FEATURES
    + BASE_NUM
    + DURING_ENV
    + PRE12_ENV
    + PRE24_ENV
)

missing = sorted(set(c for c in needed if c not in df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")

# One shared row set for EVERY model comparison.
all_required = list(dict.fromkeys(
    CAT_FEATURES + BASE_NUM + DURING_ENV + PRE12_ENV + PRE24_ENV + [TARGET]
))

model_df = df.dropna(subset=all_required).copy()

print("=" * 88)
print("SNOTTY WEATHER INVESTIGATION")
print("=" * 88)
print(f"Total trips in merged file: {len(df):,}")
print(f"Trips with complete baseline + environmental data: {len(model_df):,}")
print("\nRows by year used in ALL model comparisons:")
print(model_df.groupby("FishingYear").size().to_string())

# ------------------------------------------------------------
# 1) Raw descriptive relationship
# ------------------------------------------------------------
print("\n" + "=" * 88)
print("RAW RELATIONSHIPS — DESCRIPTIVE ONLY")
print("=" * 88)

# Wind bins
wind_bins = [-np.inf, 8, 12, 15, 18, 22, np.inf]
wind_labels = [
    "<8 kt",
    "8-12 kt",
    "12-15 kt",
    "15-18 kt",
    "18-22 kt",
    "22+ kt",
]
model_df["WindBin"] = pd.cut(
    model_df["Regional_WindMeanKt"],
    bins=wind_bins,
    labels=wind_labels,
    right=False,
)

wind_raw = (
    model_df.groupby("WindBin", observed=True)
    .agg(
        Trips=("Boat", "size"),
        AvgFishPerAngler=(TARGET, "mean"),
        MedianFishPerAngler=(TARGET, "median"),
        SuccessPct=("AnyBluefin", lambda s: 100 * s.mean()),
        AvgWaveFt=("Regional_WaveMeanFt", "mean"),
        AvgPeriodSec=("Regional_DomPeriodMeanSec", "mean"),
    )
    .reset_index()
)
print("\nWIND BINS")
print(wind_raw.to_string(index=False))

# Wave bins
wave_bins = [-np.inf, 3, 4, 5, 6, 7, 8, np.inf]
wave_labels = [
    "<3 ft",
    "3-4 ft",
    "4-5 ft",
    "5-6 ft",
    "6-7 ft",
    "7-8 ft",
    "8+ ft",
]
model_df["WaveBin"] = pd.cut(
    model_df["Regional_WaveMeanFt"],
    bins=wave_bins,
    labels=wave_labels,
    right=False,
)

wave_raw = (
    model_df.groupby("WaveBin", observed=True)
    .agg(
        Trips=("Boat", "size"),
        AvgFishPerAngler=(TARGET, "mean"),
        MedianFishPerAngler=(TARGET, "median"),
        SuccessPct=("AnyBluefin", lambda s: 100 * s.mean()),
        AvgWindKt=("Regional_WindMeanKt", "mean"),
        AvgPeriodSec=("Regional_DomPeriodMeanSec", "mean"),
    )
    .reset_index()
)
print("\nWAVE-HEIGHT BINS")
print(wave_raw.to_string(index=False))

# Steepness quartiles based ONLY on training years.
train_steep = model_df.loc[
    model_df["FishingYear"] <= 2024,
    "Regional_WaveSteepnessMean",
].dropna()

q1, q2, q3 = train_steep.quantile([0.25, 0.50, 0.75]).tolist()

steep_bins = [-np.inf, q1, q2, q3, np.inf]
steep_labels = [
    "Q1 smoothest",
    "Q2",
    "Q3",
    "Q4 steepest/choppiest",
]

model_df["SteepnessQuartile"] = pd.cut(
    model_df["Regional_WaveSteepnessMean"],
    bins=steep_bins,
    labels=steep_labels,
    include_lowest=True,
)

steep_raw = (
    model_df.groupby("SteepnessQuartile", observed=True)
    .agg(
        Trips=("Boat", "size"),
        AvgFishPerAngler=(TARGET, "mean"),
        MedianFishPerAngler=(TARGET, "median"),
        SuccessPct=("AnyBluefin", lambda s: 100 * s.mean()),
        AvgWindKt=("Regional_WindMeanKt", "mean"),
        AvgWaveFt=("Regional_WaveMeanFt", "mean"),
        AvgPeriodSec=("Regional_DomPeriodMeanSec", "mean"),
    )
    .reset_index()
)
print("\nWAVE-STEEPNESS QUARTILES")
print(f"Training thresholds: {q1:.6f}, {q2:.6f}, {q3:.6f}")
print(steep_raw.to_string(index=False))

# Save raw summaries
wind_raw.to_csv("results/snotty_weather_raw_wind_bins.csv", index=False)
wave_raw.to_csv("results/snotty_weather_raw_wave_bins.csv", index=False)
steep_raw.to_csv("results/snotty_weather_raw_steepness_quartiles.csv", index=False)

# ------------------------------------------------------------
# 2) Model ablation test
# ------------------------------------------------------------
print("\n" + "=" * 88)
print("CHRONOLOGICAL MODEL TEST")
print("Same rows for every model: 2020-24 train, 2025 validation, 2026 test")
print("=" * 88)

feature_sets = {
    "Baseline": BASE_NUM,
    "Baseline + during env": BASE_NUM + DURING_ENV,
    "Baseline + during + pre12": BASE_NUM + DURING_ENV + PRE12_ENV,
    "Baseline + during + pre12 + pre24": BASE_NUM + DURING_ENV + PRE12_ENV + PRE24_ENV,
}

results = []

saved_future = None

for feature_name, nums in feature_sets.items():
    # Linear
    _, r, *_ = evaluate_model(
        f"Linear | {feature_name}",
        LinearRegression(),
        nums,
        model_df,
    )
    results.append(r)

    # Random forest
    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=14,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )

    pipe, r, val, test, pred_val, pred_test = evaluate_model(
        f"RF | {feature_name}",
        rf,
        nums,
        model_df,
    )
    results.append(r)

    # Save baseline RF future residuals for the adjusted weather test.
    if feature_name == "Baseline":
        val_resid = val.copy()
        val_resid["Prediction"] = pred_val
        val_resid["Residual"] = val_resid[TARGET] - pred_val

        test_resid = test.copy()
        test_resid["Prediction"] = pred_test
        test_resid["Residual"] = test_resid[TARGET] - pred_test

        saved_future = pd.concat([val_resid, test_resid], ignore_index=True)

results = pd.concat(results, ignore_index=True)
results.to_csv("results/snotty_weather_model_comparison.csv", index=False)

for split in ["Validation 2025", "Test 2026"]:
    print(f"\n{split}")
    z = results[results["Split"] == split].copy()
    print(
        z[["Model", "N", "RMSE", "MAE", "R2"]]
        .sort_values("R2", ascending=False)
        .to_string(index=False)
    )

# ------------------------------------------------------------
# 3) Adjusted future-period residual test
# ------------------------------------------------------------
print("\n" + "=" * 88)
print("ADJUSTED WEATHER TEST — 2025 + 2026 ONLY")
print("Residual = actual fish/angler - baseline RF expected fish/angler")
print("Positive residual = fishing beat expectation after boat/trip/month/moon controls")
print("=" * 88)

saved_future["WindBin"] = pd.cut(
    saved_future["Regional_WindMeanKt"],
    bins=wind_bins,
    labels=wind_labels,
    right=False,
)
saved_future["WaveBin"] = pd.cut(
    saved_future["Regional_WaveMeanFt"],
    bins=wave_bins,
    labels=wave_labels,
    right=False,
)
saved_future["SteepnessQuartile"] = pd.cut(
    saved_future["Regional_WaveSteepnessMean"],
    bins=steep_bins,
    labels=steep_labels,
    include_lowest=True,
)

def residual_summary(col):
    return (
        saved_future.groupby(col, observed=True)
        .agg(
            Trips=("Boat", "size"),
            ActualAvg=(TARGET, "mean"),
            BaselineExpected=("Prediction", "mean"),
            AdjustedLift=("Residual", "mean"),
            SuccessPct=("AnyBluefin", lambda s: 100 * s.mean()),
        )
        .reset_index()
    )

adj_wind = residual_summary("WindBin")
adj_wave = residual_summary("WaveBin")
adj_steep = residual_summary("SteepnessQuartile")

print("\nADJUSTED BY WIND")
print(adj_wind.to_string(index=False))

print("\nADJUSTED BY WAVE HEIGHT")
print(adj_wave.to_string(index=False))

print("\nADJUSTED BY WAVE STEEPNESS")
print(adj_steep.to_string(index=False))

adj_wind.to_csv("results/snotty_weather_adjusted_wind_2025_2026.csv", index=False)
adj_wave.to_csv("results/snotty_weather_adjusted_wave_2025_2026.csv", index=False)
adj_steep.to_csv("results/snotty_weather_adjusted_steepness_2025_2026.csv", index=False)

# ------------------------------------------------------------
# 4) Compact answer
# ------------------------------------------------------------
print("\n" + "=" * 88)
print("WHAT TO LOOK FOR")
print("=" * 88)
print("1. Does adding environmental data improve 2025/2026 R² and RMSE?")
print("2. Do higher wind / wave / steepness bins have positive AdjustedLift?")
print("3. If only steepness helps, 'snotty' may mean short/steep chop rather than big swell.")
print("4. If pre12/pre24 improves prediction, weather before the trip may matter more than weather during it.")

print("\nCreated:")
print("results/snotty_weather_raw_wind_bins.csv")
print("results/snotty_weather_raw_wave_bins.csv")
print("results/snotty_weather_raw_steepness_quartiles.csv")
print("results/snotty_weather_model_comparison.csv")
print("results/snotty_weather_adjusted_wind_2025_2026.csv")
print("results/snotty_weather_adjusted_wave_2025_2026.csv")
print("results/snotty_weather_adjusted_steepness_2025_2026.csv")
