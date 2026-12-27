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
# FINAL APPLES-TO-APPLES 2026 COMPARISON
#
# Train all models on 2020-2025
# Test all models on the exact same 2026 trips
#
# ReLU architecture/hyperparameters were selected WITHOUT using
# 2026:
#   one hidden layer with 16 ReLU neurons
#   alpha = 0.01
#   10 epochs, selected using 2025 as the chronological stop year
# ============================================================

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"
OUTPUT_FILE = "results/bluefin_final_2026_model_comparison.csv"
PREDICTIONS_FILE = "data/bluefin_final_2026_predictions.csv"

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

# Keep same complete-case row universe as the prior robustness sweep.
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

def metrics(y, pred):
    return {
        "RMSE": mean_squared_error(y, pred) ** 0.5,
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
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

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ------------------------------------------------------------
# Load same usable rows as previous sweep
# ------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

required = list(dict.fromkeys(
    FEATURES + PRE12_ENV + PRE24_ENV + ["FishingYear", TARGET]
))

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

train = df[df["FishingYear"] <= 2025].copy()
test = df[df["FishingYear"] == 2026].copy()

print("=" * 88)
print("FINAL APPLES-TO-APPLES 2026 MODEL COMPARISON")
print("=" * 88)
print(f"Training trips 2020-2025: {len(train):,}")
print(f"2026 test trips: {len(test):,}")

y_train = train[TARGET].to_numpy()
y_test = test[TARGET].to_numpy()

# ------------------------------------------------------------
# Naive baseline: predict training mean for every 2026 trip
# ------------------------------------------------------------
naive_pred = np.repeat(y_train.mean(), len(test))

# ------------------------------------------------------------
# Linear regression
# ------------------------------------------------------------
linear = Pipeline([
    ("prep", make_preprocessor(scale_numeric=False)),
    ("model", LinearRegression()),
])

linear.fit(train[FEATURES], train[TARGET])
linear_pred = linear.predict(test[FEATURES])

# ------------------------------------------------------------
# Random forest
# ------------------------------------------------------------
rf = Pipeline([
    ("prep", make_preprocessor(scale_numeric=False)),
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

rf.fit(train[FEATURES], train[TARGET])
rf_pred = rf.predict(test[FEATURES])

# ------------------------------------------------------------
# Selected small ReLU network
#
# Hyperparameters and epoch count were chosen in the prior
# rolling chronological sweep without seeing 2026.
# ------------------------------------------------------------
mlp_prep = make_preprocessor(scale_numeric=True)

X_train = mlp_prep.fit_transform(train[FEATURES])
X_test = mlp_prep.transform(test[FEATURES])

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

SELECTED_EPOCHS = 10

for _ in range(SELECTED_EPOCHS):
    mlp.partial_fit(X_train, y_train)

mlp_pred = mlp.predict(X_test)

# ------------------------------------------------------------
# Results
# ------------------------------------------------------------
rows = []

for name, pred in [
    ("Naive training mean", naive_pred),
    ("Linear + during env", linear_pred),
    ("Random forest + during env", rf_pred),
    ("ReLU 16 + during env", mlp_pred),
]:
    m = metrics(y_test, pred)
    rows.append({
        "Model": name,
        "TrainYears": "2020-2025",
        "TestYear": 2026,
        "N_Test": len(test),
        **m,
    })

results = pd.DataFrame(rows).sort_values("R2", ascending=False)
results.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 88)
print("2026 RESULTS")
print("=" * 88)
print(results[["Model", "N_Test", "RMSE", "MAE", "R2"]].to_string(index=False))

# Pairwise deltas against linear
lin_row = results[results["Model"] == "Linear + during env"].iloc[0]

print("\n" + "=" * 88)
print("DIFFERENCE VS LINEAR")
print("=" * 88)

for model_name in ["Random forest + during env", "ReLU 16 + during env"]:
    row = results[results["Model"] == model_name].iloc[0]
    print(
        f"{model_name}: "
        f"delta R² {row['R2'] - lin_row['R2']:+.4f}, "
        f"delta RMSE {row['RMSE'] - lin_row['RMSE']:+.4f}"
    )

# Save trip-level predictions
preds = test.copy()
preds["NaivePrediction"] = naive_pred
preds["LinearPrediction"] = linear_pred
preds["RandomForestPrediction"] = rf_pred
preds["ReLU16Prediction"] = mlp_pred

preds["LinearResidual"] = preds[TARGET] - preds["LinearPrediction"]
preds["RandomForestResidual"] = preds[TARGET] - preds["RandomForestPrediction"]
preds["ReLU16Residual"] = preds[TARGET] - preds["ReLU16Prediction"]

keep = [
    "Date",
    "Boat",
    "TripType",
    "Anglers",
    "FishingMonth",
    TARGET,
    "NaivePrediction",
    "LinearPrediction",
    "RandomForestPrediction",
    "ReLU16Prediction",
    "LinearResidual",
    "RandomForestResidual",
    "ReLU16Residual",
    "Regional_WindMeanKt",
    "Regional_WaveMeanFt",
    "Regional_DomPeriodMeanSec",
    "Regional_WaveSteepnessMean",
]
keep = [c for c in keep if c in preds.columns]

preds[keep].to_csv(PREDICTIONS_FILE, index=False)

print("\nCreated:")
print(OUTPUT_FILE)
print(PREDICTIONS_FILE)
