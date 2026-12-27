import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.exceptions import ConvergenceWarning

# ============================================================
# RANDOMIZED 80/20 + 5-FOLD CROSS-VALIDATION
#
# Models:
#   1) Linear regression
#   2) Random forest
#   3) Small ReLU MLP: 16 neurons
#   4) Large ReLU MLP: 64 -> 32
#   5) Naive mean baseline on final 20% holdout
#
# Procedure:
#   A) Randomly split all usable trips 80% train / 20% final holdout
#   B) Run shuffled 5-fold CV ONLY inside the 80% training set
#   C) Fit each model on the full 80%
#   D) Evaluate once on the untouched random 20%
#
# This is intentionally different from our chronological test.
# It measures performance when years are mixed together.
# ============================================================

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"

CV_OUTPUT = "results/bluefin_random_80_20_5fold_cv.csv"
HOLDOUT_OUTPUT = "results/bluefin_random_80_20_holdout_results.csv"
PREDICTIONS_OUTPUT = "data/bluefin_random_80_20_holdout_predictions.csv"

TARGET = "BluefinPerAngler"
RANDOM_STATE = 42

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

# Keep the same complete-case universe used in our earlier comparisons.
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

warnings.filterwarnings("ignore", category=ConvergenceWarning)

def regression_metrics(y_true, pred):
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

def make_models():
    return {
        "Linear regression": Pipeline([
            ("prep", make_preprocessor(scale_numeric=False)),
            ("model", LinearRegression()),
        ]),

        "Random forest": Pipeline([
            ("prep", make_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=500,
                    max_depth=14,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]),

        "ReLU MLP 16": Pipeline([
            ("prep", make_preprocessor(scale_numeric=True)),
            (
                "model",
                MLPRegressor(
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
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "ReLU MLP 64-32": Pipeline([
            ("prep", make_preprocessor(scale_numeric=True)),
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
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
    }

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

required = list(dict.fromkeys(
    FEATURES + PRE12_ENV + PRE24_ENV + [TARGET]
))

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=required).copy()

print("=" * 94)
print("RANDOMIZED 80/20 SPLIT + 5-FOLD CROSS-VALIDATION")
print("=" * 94)
print(f"Usable trips: {len(df):,}")

# ------------------------------------------------------------
# Random 80 / 20 split
# ------------------------------------------------------------
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_STATE,
    shuffle=True,
)

print(f"Randomized training set: {len(train_df):,} trips (80%)")
print(f"Randomized holdout set:  {len(test_df):,} trips (20%)")

print("\nYear mix in randomized 80% training set:")
print(
    train_df["FishingYear"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
    .to_string()
)

print("\nYear mix in randomized 20% holdout set:")
print(
    test_df["FishingYear"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
    .to_string()
)

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# ------------------------------------------------------------
# 5-fold shuffled CV inside training 80%
# ------------------------------------------------------------
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

scoring = {
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
}

models = make_models()

cv_rows = []
holdout_rows = []
prediction_frame = test_df.copy()

for name, model in models.items():
    print("\n" + "-" * 94)
    print(name)
    print("-" * 94)
    print("Running 5-fold CV...")

    cv_result = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,  # safer with MLP pipelines
    )

    for fold in range(5):
        cv_rows.append({
            "Model": name,
            "Fold": fold + 1,
            "Train_R2": cv_result["train_r2"][fold],
            "Validation_R2": cv_result["test_r2"][fold],
            "Train_RMSE": -cv_result["train_rmse"][fold],
            "Validation_RMSE": -cv_result["test_rmse"][fold],
            "Train_MAE": -cv_result["train_mae"][fold],
            "Validation_MAE": -cv_result["test_mae"][fold],
        })

    mean_r2 = np.mean(cv_result["test_r2"])
    std_r2 = np.std(cv_result["test_r2"])
    mean_rmse = np.mean(-cv_result["test_rmse"])

    print(
        f"5-fold validation R²: "
        f"{mean_r2:.4f} ± {std_r2:.4f}"
    )
    print(f"5-fold validation RMSE: {mean_rmse:.4f}")

    print("Fitting full randomized 80%...")
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    m = regression_metrics(y_test, pred)

    holdout_rows.append({
        "Model": name,
        "TrainPct": 80,
        "TestPct": 20,
        "N_Train": len(train_df),
        "N_Test": len(test_df),
        "FiveFoldMeanValidationR2": mean_r2,
        "FiveFoldStdValidationR2": std_r2,
        "FiveFoldMeanValidationRMSE": mean_rmse,
        "Holdout_RMSE": m["RMSE"],
        "Holdout_MAE": m["MAE"],
        "Holdout_R2": m["R2"],
    })

    safe_name = (
        name.replace(" ", "")
        .replace("-", "")
        .replace("/", "")
    )
    prediction_frame[f"{safe_name}_Prediction"] = pred

# ------------------------------------------------------------
# Naive mean baseline for final 20%
# ------------------------------------------------------------
naive_pred = np.repeat(y_train.mean(), len(y_test))
naive_m = regression_metrics(y_test, naive_pred)

holdout_rows.append({
    "Model": "Naive training mean",
    "TrainPct": 80,
    "TestPct": 20,
    "N_Train": len(train_df),
    "N_Test": len(test_df),
    "FiveFoldMeanValidationR2": np.nan,
    "FiveFoldStdValidationR2": np.nan,
    "FiveFoldMeanValidationRMSE": np.nan,
    "Holdout_RMSE": naive_m["RMSE"],
    "Holdout_MAE": naive_m["MAE"],
    "Holdout_R2": naive_m["R2"],
})

prediction_frame["NaivePrediction"] = naive_pred

# ------------------------------------------------------------
# Save + print
# ------------------------------------------------------------
cv_df = pd.DataFrame(cv_rows)
holdout_df = pd.DataFrame(holdout_rows)

cv_df.to_csv(CV_OUTPUT, index=False)
holdout_df.to_csv(HOLDOUT_OUTPUT, index=False)
prediction_frame.to_csv(PREDICTIONS_OUTPUT, index=False)

print("\n" + "=" * 94)
print("5-FOLD CV SUMMARY — RANDOMIZED 80% TRAINING SET")
print("=" * 94)

cv_summary = (
    cv_df.groupby("Model", as_index=False)
    .agg(
        MeanTrainR2=("Train_R2", "mean"),
        MeanValidationR2=("Validation_R2", "mean"),
        StdValidationR2=("Validation_R2", "std"),
        MeanValidationRMSE=("Validation_RMSE", "mean"),
        MeanValidationMAE=("Validation_MAE", "mean"),
    )
    .sort_values("MeanValidationR2", ascending=False)
)

print(cv_summary.to_string(index=False))

print("\n" + "=" * 94)
print("FINAL RANDOMIZED 20% HOLDOUT")
print("=" * 94)

print(
    holdout_df[
        [
            "Model",
            "N_Test",
            "FiveFoldMeanValidationR2",
            "Holdout_RMSE",
            "Holdout_MAE",
            "Holdout_R2",
        ]
    ]
    .sort_values("Holdout_R2", ascending=False)
    .to_string(index=False)
)

print("\nIMPORTANT:")
print(
    "These randomized results are NOT a replacement for the chronological 2026 test. "
    "They answer a different question: how well the models generalize when trips from "
    "all years are mixed across training and testing."
)

print("\nCreated:")
print(CV_OUTPUT)
print(HOLDOUT_OUTPUT)
print(PREDICTIONS_OUTPUT)
