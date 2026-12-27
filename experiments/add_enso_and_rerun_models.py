import io
import warnings

import numpy as np
import pandas as pd
import requests

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.exceptions import ConvergenceWarning

# ============================================================
# ADD ENSO / EL NINO SIGNAL AND RE-RUN CURRENT MODELS
#
# Input:
#   bluefin_sd_moon_environment_2020_2026.csv
#
# NOAA source:
#   Monthly Relative ERSSTv6 Nino-3.4 anomaly
#
# IMPORTANT:
# The model uses the PREVIOUS MONTH'S index (Lag1), not the
# same month's value. This avoids using an ocean index that
# would only be finalized after the fishing month was underway.
#
# Chronological evaluation remains:
#   Train:      2020-2024
#   Validation: 2025
#   Test:       2026
#
# This is the "add ENSO first" experiment.
# The next experiment can change the neural-net internal
# validation to a chronological 2024 holdout.
# ============================================================

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"
ENSO_URL = "https://www.cpc.ncep.noaa.gov/data/indices/Rnino34.ascii.txt"

ENSO_OUTPUT = "data/raw/noaa_relative_nino34_monthly.csv"
MERGED_OUTPUT = "data/bluefin_sd_moon_environment_enso_2020_2026.csv"
RESULTS_OUTPUT = "results/bluefin_enso_model_comparison.csv"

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

# Same complete-case restriction used by the last comparison.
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

ENV_NUM = BASE_NUM + DURING_ENV
ENSO_NUM = ENV_NUM + ["ENSO_Nino34_Lag1"]

def scores(y_true, pred):
    return {
        "RMSE": mean_squared_error(y_true, pred) ** 0.5,
        "MAE": mean_absolute_error(y_true, pred),
        "R2": r2_score(y_true, pred),
    }

def fetch_enso():
    print("Downloading monthly Relative Nino-3.4 index from NOAA CPC...")
    r = requests.get(
        ENSO_URL,
        timeout=60,
        headers={"User-Agent": "IEE520-Bluefin-Project/1.0"},
    )
    r.raise_for_status()

    enso = pd.read_csv(io.StringIO(r.text), sep=r"\s+")
    enso.columns = [c.strip() for c in enso.columns]

    enso = enso.rename(columns={
        "YR": "Year",
        "MTH": "Month",
        "ANOM": "ENSO_Nino34_Current",
    })

    enso["Year"] = pd.to_numeric(enso["Year"], errors="coerce")
    enso["Month"] = pd.to_numeric(enso["Month"], errors="coerce")
    enso["ENSO_Nino34_Current"] = pd.to_numeric(
        enso["ENSO_Nino34_Current"], errors="coerce"
    )

    enso = enso.dropna().copy()
    enso["Year"] = enso["Year"].astype(int)
    enso["Month"] = enso["Month"].astype(int)
    enso["MonthDate"] = pd.to_datetime(
        dict(year=enso["Year"], month=enso["Month"], day=1)
    )

    enso = enso.sort_values("MonthDate").reset_index(drop=True)

    # Previous month's value: forecast-safe-ish regime signal.
    enso["ENSO_Nino34_Lag1"] = enso["ENSO_Nino34_Current"].shift(1)

    # Descriptive label only. Model uses the continuous value.
    def regime(v):
        if pd.isna(v):
            return pd.NA
        if v >= 0.5:
            return "Warm / El Nino-like"
        if v <= -0.5:
            return "Cool / La Nina-like"
        return "Neutral"

    enso["ENSO_Regime_Lag1"] = enso["ENSO_Nino34_Lag1"].apply(regime)
    enso.to_csv(ENSO_OUTPUT, index=False)

    return enso

def preprocessor(numeric_features, scale_numeric):
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_FEATURES,
            ),
            (
                "num",
                StandardScaler() if scale_numeric else "passthrough",
                numeric_features,
            ),
        ],
        sparse_threshold=0,
    )

def make_models(numeric_features):
    linear = Pipeline([
        ("prep", preprocessor(numeric_features, False)),
        ("model", LinearRegression()),
    ])

    rf = Pipeline([
        ("prep", preprocessor(numeric_features, False)),
        (
            "model",
            RandomForestRegressor(
                n_estimators=500,
                max_depth=14,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    mlp = Pipeline([
        ("prep", preprocessor(numeric_features, True)),
        (
            "model",
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=0.001,
                batch_size=128,
                learning_rate_init=0.001,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=40,
                random_state=42,
                verbose=False,
            ),
        ),
    ])

    return {
        "Linear": linear,
        "Random forest": rf,
        "ReLU MLP 64-32": mlp,
    }

def evaluate_model(name, pipe, numeric_features, train, val, test):
    features = CAT_FEATURES + numeric_features

    pipe.fit(train[features], train[TARGET])

    rows = []
    for split_name, frame in [
        ("Train 2020-2024", train),
        ("Validation 2025", val),
        ("Test 2026", test),
    ]:
        pred = pipe.predict(frame[features])
        m = scores(frame[TARGET], pred)

        rows.append({
            "Model": name,
            "Split": split_name,
            "N": len(frame),
            **m,
        })

    return rows, pipe

# ------------------------------------------------------------
# Load and merge ENSO
# ------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)
enso = fetch_enso()

join_cols = enso[
    [
        "Year",
        "Month",
        "ENSO_Nino34_Current",
        "ENSO_Nino34_Lag1",
        "ENSO_Regime_Lag1",
    ]
].copy()

df = df.merge(
    join_cols,
    left_on=["FishingYear", "FishingMonth"],
    right_on=["Year", "Month"],
    how="left",
)

df = df.drop(columns=["Year", "Month"])
df.to_csv(MERGED_OUTPUT, index=False)

print("\nENSO values present in fishing data:")
print(
    df.groupby(["FishingYear", "FishingMonth"])[
        ["ENSO_Nino34_Current", "ENSO_Nino34_Lag1"]
    ]
    .first()
    .tail(24)
    .to_string()
)

# ------------------------------------------------------------
# Use identical rows for ENV-only and ENV+ENSO comparisons.
# ------------------------------------------------------------
required = list(dict.fromkeys(
    CAT_FEATURES
    + BASE_NUM
    + DURING_ENV
    + PRE12_ENV
    + PRE24_ENV
    + ["ENSO_Nino34_Lag1", "FishingYear", TARGET]
))

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

model_df = df.dropna(subset=required).copy()

train = model_df[model_df["FishingYear"] <= 2024].copy()
val = model_df[model_df["FishingYear"] == 2025].copy()
test = model_df[model_df["FishingYear"] == 2026].copy()

print("\n" + "=" * 92)
print("ENSO / EL NINO EXPERIMENT")
print("=" * 92)
print(f"Rows used: {len(model_df):,}")
print(model_df.groupby("FishingYear").size().to_string())

print("\nMean lagged Nino-3.4 signal by fishing year:")
print(
    model_df.groupby("FishingYear")["ENSO_Nino34_Lag1"]
    .agg(["mean", "min", "max"])
    .to_string()
)

print("\nRaw catch by lagged ENSO regime (descriptive only):")
raw_regime = (
    model_df.groupby("ENSO_Regime_Lag1", dropna=False)
    .agg(
        Trips=("Boat", "size"),
        AvgFishPerAngler=(TARGET, "mean"),
        MedianFishPerAngler=(TARGET, "median"),
        SuccessPct=("AnyBluefin", lambda s: 100 * s.mean()),
    )
    .reset_index()
)
print(raw_regime.to_string(index=False))

# ------------------------------------------------------------
# Run models WITHOUT and WITH ENSO.
# ------------------------------------------------------------
warnings.filterwarnings("ignore", category=ConvergenceWarning)

result_rows = []
trained = {}

for label, nums in [
    ("Environment only", ENV_NUM),
    ("Environment + ENSO", ENSO_NUM),
]:
    models = make_models(nums)

    for model_name, pipe in models.items():
        name = f"{model_name} | {label}"
        rows, fitted = evaluate_model(
            name,
            pipe,
            nums,
            train,
            val,
            test,
        )
        result_rows.extend(rows)
        trained[name] = fitted

results = pd.DataFrame(result_rows)
results.to_csv(RESULTS_OUTPUT, index=False)

print("\n" + "=" * 92)
print("MODEL COMPARISON")
print("=" * 92)

for split in ["Validation 2025", "Test 2026"]:
    print(f"\n{split}")
    z = results[results["Split"] == split].copy()
    print(
        z[["Model", "N", "RMSE", "MAE", "R2"]]
        .sort_values("R2", ascending=False)
        .to_string(index=False)
    )

print("\n" + "=" * 92)
print("CHANGE FROM ADDING ENSO")
print("=" * 92)

for family in ["Linear", "Random forest", "ReLU MLP 64-32"]:
    for split in ["Validation 2025", "Test 2026"]:
        a = results[
            (results["Model"] == f"{family} | Environment only")
            & (results["Split"] == split)
        ].iloc[0]

        b = results[
            (results["Model"] == f"{family} | Environment + ENSO")
            & (results["Split"] == split)
        ].iloc[0]

        print(
            f"{family:18s} {split:16s} "
            f"R2 {a['R2']:.4f} -> {b['R2']:.4f} "
            f"(delta {b['R2'] - a['R2']:+.4f}), "
            f"RMSE {a['RMSE']:.4f} -> {b['RMSE']:.4f}"
        )

# MLP training details
for name in [
    "ReLU MLP 64-32 | Environment only",
    "ReLU MLP 64-32 | Environment + ENSO",
]:
    mlp = trained[name].named_steps["model"]
    print(f"\n{name}")
    print(f"Iterations: {mlp.n_iter_}")
    print(f"Final loss: {mlp.loss_:.6f}")
    print(f"Best internal random-validation R2: {mlp.best_validation_score_:.6f}")

print("\nCreated:")
print(ENSO_OUTPUT)
print(MERGED_OUTPUT)
print(RESULTS_OUTPUT)
