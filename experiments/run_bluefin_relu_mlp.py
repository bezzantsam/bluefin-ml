import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.exceptions import ConvergenceWarning

# ============================================================
# BLUEFIN ReLU NEURAL NETWORK
#
# Same chronological experiment:
#   Train:      2020-2024
#   Validation: 2025
#   Test:       2026
#
# Uses the best-supported feature set so far:
# boat + trip type + anglers + month + moon + DURING-trip
# wind/waves/period/steepness/pressure.
#
# For apples-to-apples comparison with the previous environmental
# experiment, all models use the SAME complete-case rows.
#
# Neural network:
#   input -> 64 ReLU -> 32 ReLU -> 1 linear output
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

# These are NOT model inputs. We require them only so this script uses
# the same rows as the earlier snotty-weather comparison.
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

MODEL_NUM = BASE_NUM + DURING_ENV
MODEL_FEATURES = CAT_FEATURES + MODEL_NUM

def score(y_true, pred):
    return {
        "RMSE": mean_squared_error(y_true, pred) ** 0.5,
        "MAE": mean_absolute_error(y_true, pred),
        "R2": r2_score(y_true, pred),
    }

def build_preprocessor(scale_numeric):
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CAT_FEATURES,
            ),
            ("num", numeric_transformer, MODEL_NUM),
        ],
        sparse_threshold=0,
    )

def evaluate(name, pipe, train, val, test):
    pipe.fit(train[MODEL_FEATURES], train[TARGET])

    rows = []
    predictions = {}

    for split_name, frame in [
        ("Train 2020-2024", train),
        ("Validation 2025", val),
        ("Test 2026", test),
    ]:
        pred = pipe.predict(frame[MODEL_FEATURES])
        predictions[split_name] = pred

        m = score(frame[TARGET], pred)
        rows.append({
            "Model": name,
            "Split": split_name,
            "N": len(frame),
            **m,
        })

    return pd.DataFrame(rows), predictions

# ------------------------------------------------------------
# Load
# ------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

all_required = list(dict.fromkeys(
    CAT_FEATURES
    + BASE_NUM
    + DURING_ENV
    + PRE12_ENV
    + PRE24_ENV
    + ["FishingYear", TARGET]
))

missing = [c for c in all_required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

model_df = df.dropna(subset=all_required).copy()

train = model_df[model_df["FishingYear"] <= 2024].copy()
val = model_df[model_df["FishingYear"] == 2025].copy()
test = model_df[model_df["FishingYear"] == 2026].copy()

print("=" * 86)
print("BLUEFIN ReLU NEURAL NETWORK")
print("=" * 86)
print(f"Rows used: {len(model_df):,}")
print("\nRows by year:")
print(model_df.groupby("FishingYear").size().to_string())

print("\nArchitecture:")
print("input -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, linear)")
print("\nCategorical features:", ", ".join(CAT_FEATURES))
print("Numeric features:", ", ".join(MODEL_NUM))

# ------------------------------------------------------------
# 1) Linear regression
# ------------------------------------------------------------
linear = Pipeline([
    ("prep", build_preprocessor(scale_numeric=False)),
    ("model", LinearRegression()),
])

linear_results, linear_pred = evaluate(
    "Linear + during env",
    linear,
    train,
    val,
    test,
)

# ------------------------------------------------------------
# 2) Random forest
# ------------------------------------------------------------
rf = Pipeline([
    ("prep", build_preprocessor(scale_numeric=False)),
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

rf_results, rf_pred = evaluate(
    "Random forest + during env",
    rf,
    train,
    val,
    test,
)

# ------------------------------------------------------------
# 3) ReLU MLP
#
# Standardization is important for gradient-based neural networks.
# Early stopping uses only a random validation fraction drawn from
# the 2020-2024 training set. 2025 and 2026 remain untouched.
# ------------------------------------------------------------
mlp = Pipeline([
    ("prep", build_preprocessor(scale_numeric=True)),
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

warnings.filterwarnings("ignore", category=ConvergenceWarning)

mlp_results, mlp_pred = evaluate(
    "ReLU MLP 64-32 + during env",
    mlp,
    train,
    val,
    test,
)

# ------------------------------------------------------------
# Results
# ------------------------------------------------------------
results = pd.concat(
    [linear_results, rf_results, mlp_results],
    ignore_index=True,
)

results.to_csv("results/bluefin_relu_model_comparison.csv", index=False)

print("\n" + "=" * 86)
print("MODEL COMPARISON")
print("=" * 86)

for split in ["Train 2020-2024", "Validation 2025", "Test 2026"]:
    print(f"\n{split}")
    z = results[results["Split"] == split].copy()
    print(
        z[["Model", "N", "RMSE", "MAE", "R2"]]
        .sort_values("R2", ascending=False)
        .to_string(index=False)
    )

# MLP training details
trained_mlp = mlp.named_steps["model"]

print("\n" + "=" * 86)
print("NEURAL NETWORK TRAINING DETAILS")
print("=" * 86)
print(f"Iterations completed: {trained_mlp.n_iter_}")
print(f"Final training loss: {trained_mlp.loss_:.6f}")
print(f"Best internal validation score: {trained_mlp.best_validation_score_:.6f}")

# Save 2025/2026 predictions for inspection.
future = pd.concat([val, test], ignore_index=True).copy()
future["LinearPrediction"] = np.concatenate([
    linear_pred["Validation 2025"],
    linear_pred["Test 2026"],
])
future["RandomForestPrediction"] = np.concatenate([
    rf_pred["Validation 2025"],
    rf_pred["Test 2026"],
])
future["ReLUPrediction"] = np.concatenate([
    mlp_pred["Validation 2025"],
    mlp_pred["Test 2026"],
])
future["ReLUResidual"] = future[TARGET] - future["ReLUPrediction"]

keep = [
    "Date",
    "FishingYear",
    "Boat",
    "TripType",
    "Anglers",
    TARGET,
    "LinearPrediction",
    "RandomForestPrediction",
    "ReLUPrediction",
    "ReLUResidual",
    "Regional_WindMeanKt",
    "Regional_WaveMeanFt",
    "Regional_DomPeriodMeanSec",
    "Regional_WaveSteepnessMean",
]
keep = [c for c in keep if c in future.columns]

future[keep].to_csv(
    "data/bluefin_relu_predictions_2025_2026.csv",
    index=False,
)

print("\nCreated:")
print("results/bluefin_relu_model_comparison.csv")
print("data/bluefin_relu_predictions_2025_2026.csv")
