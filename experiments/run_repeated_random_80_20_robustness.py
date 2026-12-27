import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.exceptions import ConvergenceWarning

# ============================================================
# REPEATED RANDOM 80/20 ROBUSTNESS TEST
#
# Purpose:
# Check whether the strong randomized performance of the 64->32
# ReLU MLP is stable across many different random train/test splits,
# rather than being a lucky single holdout.
#
# Models:
#   Linear regression
#   Random forest
#   ReLU MLP 16
#   ReLU MLP 64->32
#
# Repeats:
#   10 different random seeds
# ============================================================

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"
OUTPUT_DETAIL = "results/bluefin_repeated_random_80_20_detail.csv"
OUTPUT_SUMMARY = "results/bluefin_repeated_random_80_20_summary.csv"

TARGET = "BluefinPerAngler"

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

FEATURES = CAT_FEATURES + NUM_FEATURES
SEEDS = list(range(10))

warnings.filterwarnings("ignore", category=ConvergenceWarning)

def metrics(y_true, pred):
    return {
        "RMSE": mean_squared_error(y_true, pred) ** 0.5,
        "MAE": mean_absolute_error(y_true, pred),
        "R2": r2_score(y_true, pred),
    }

def make_preprocessor(scale_numeric=False):
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_FEATURES,
            ),
            (
                "num",
                StandardScaler() if scale_numeric else "passthrough",
                NUM_FEATURES,
            ),
        ],
        sparse_threshold=0,
    )

def make_models(seed):
    return {
        "Linear regression": Pipeline([
            ("prep", make_preprocessor(False)),
            ("model", LinearRegression()),
        ]),
        "Random forest": Pipeline([
            ("prep", make_preprocessor(False)),
            ("model", RandomForestRegressor(
                n_estimators=500,
                max_depth=14,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "ReLU MLP 16": Pipeline([
            ("prep", make_preprocessor(True)),
            ("model", MLPRegressor(
                hidden_layer_sizes=(16,),
                activation="relu",
                solver="adam",
                alpha=0.01,
                batch_size=128,
                learning_rate_init=0.001,
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=40,
                random_state=seed,
            )),
        ]),
        "ReLU MLP 64-32": Pipeline([
            ("prep", make_preprocessor(True)),
            ("model", MLPRegressor(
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
                random_state=seed,
            )),
        ]),
    }

df = pd.read_csv(INPUT_FILE)

required = list(dict.fromkeys(
    FEATURES + PRE12_ENV + PRE24_ENV + [TARGET]
))

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

print("=" * 92)
print("REPEATED RANDOM 80/20 ROBUSTNESS TEST")
print("=" * 92)
print(f"Usable trips: {len(df):,}")
print(f"Random splits: {len(SEEDS)}")

rows = []

for seed in SEEDS:
    print(f"\nSeed {seed}")

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=seed,
        shuffle=True,
    )

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    for name, model in make_models(seed).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        m = metrics(y_test, pred)

        rows.append({
            "Seed": seed,
            "Model": name,
            "N_Train": len(train_df),
            "N_Test": len(test_df),
            **m,
        })

        print(
            f"  {name:18s} "
            f"R² {m['R2']:.4f} | "
            f"RMSE {m['RMSE']:.4f}"
        )

detail = pd.DataFrame(rows)
detail.to_csv(OUTPUT_DETAIL, index=False)

summary = (
    detail.groupby("Model", as_index=False)
    .agg(
        MeanR2=("R2", "mean"),
        StdR2=("R2", "std"),
        MinR2=("R2", "min"),
        MaxR2=("R2", "max"),
        MeanRMSE=("RMSE", "mean"),
        StdRMSE=("RMSE", "std"),
        MeanMAE=("MAE", "mean"),
    )
    .sort_values("MeanR2", ascending=False)
)

summary.to_csv(OUTPUT_SUMMARY, index=False)

print("\n" + "=" * 92)
print("10-SPLIT SUMMARY")
print("=" * 92)
print(summary.to_string(index=False))

# Count head-to-head wins by seed
pivot = detail.pivot(index="Seed", columns="Model", values="R2")

print("\n" + "=" * 92)
print("HEAD-TO-HEAD RANDOM-SPLIT WINS")
print("=" * 92)

models = list(pivot.columns)
for a in models:
    for b in models:
        if a >= b:
            continue
        wins_a = int((pivot[a] > pivot[b]).sum())
        wins_b = int((pivot[b] > pivot[a]).sum())
        print(f"{a} vs {b}: {wins_a}-{wins_b}")

print("\nCreated:")
print(OUTPUT_DETAIL)
print(OUTPUT_SUMMARY)
