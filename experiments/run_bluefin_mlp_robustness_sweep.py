import copy
import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.exceptions import ConvergenceWarning

# ============================================================
# BLUEFIN MLP ROBUSTNESS SWEEP
#
# Goal:
# 1) Test smaller / more regularized ReLU networks
# 2) Judge them with ROLLING CHRONOLOGICAL generalization
# 3) Also run ONE shuffled split as a diagnostic only
#
# We deliberately EXCLUDE ENSO because it hurt future prediction.
#
# Chronological folds:
#   stop on 2022 -> score 2023
#   stop on 2023 -> score 2024
#   stop on 2024 -> score 2025
#
# Then:
#   choose the best config from those folds
#   stop on 2025
#   retrain through 2025
#   test once on 2026
#
# The shuffled split is NOT used to choose the final model.
# A better shuffled score is NOT evidence that the fishery changed:
# trips from nearby days land on both sides of a shuffled split.
# See src/check_shuffled_splits.py.
# ============================================================

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"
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

# Keep same row universe as the earlier comparison.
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

# Deliberately compact sweep: smaller + stronger regularization.
CONFIGS = [
    {"name": "16",       "hidden": (16,),     "alpha": 0.01,  "lr": 0.001},
    {"name": "16-8",     "hidden": (16, 8),   "alpha": 0.01,  "lr": 0.001},
    {"name": "32-8",     "hidden": (32, 8),   "alpha": 0.01,  "lr": 0.001},
    {"name": "32-16",    "hidden": (32, 16),  "alpha": 0.01,  "lr": 0.001},
    {"name": "32-8-hiL2","hidden": (32, 8),   "alpha": 0.10,  "lr": 0.001},
]

MAX_EPOCHS = 250
PATIENCE = 25
MIN_DELTA = 1e-5

warnings.filterwarnings("ignore", category=ConvergenceWarning)

def metrics(y, pred):
    return {
        "RMSE": mean_squared_error(y, pred) ** 0.5,
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
    }

def make_preprocessor():
    return ColumnTransformer(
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

def make_mlp(cfg, seed=42):
    return MLPRegressor(
        hidden_layer_sizes=cfg["hidden"],
        activation="relu",
        solver="adam",
        alpha=cfg["alpha"],
        batch_size=128,
        learning_rate_init=cfg["lr"],
        max_iter=1,
        shuffle=True,
        random_state=seed,
        warm_start=False,
    )

def tune_epoch(train_df, stop_df, cfg):
    prep = make_preprocessor()
    X_train = prep.fit_transform(train_df[FEATURES])
    X_stop = prep.transform(stop_df[FEATURES])

    y_train = train_df[TARGET].to_numpy()
    y_stop = stop_df[TARGET].to_numpy()

    mlp = make_mlp(cfg)

    best_epoch = 1
    best_r2 = -np.inf
    best_state = None
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        mlp.partial_fit(X_train, y_train)

        pred = mlp.predict(X_stop)
        r2 = r2_score(y_stop, pred)

        if r2 > best_r2 + MIN_DELTA:
            best_r2 = r2
            best_epoch = epoch
            best_state = copy.deepcopy(mlp)
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= PATIENCE:
            break

    return best_epoch, best_r2

def refit_exact_epochs(train_df, score_df, cfg, epochs):
    prep = make_preprocessor()
    X_train = prep.fit_transform(train_df[FEATURES])
    X_score = prep.transform(score_df[FEATURES])

    y_train = train_df[TARGET].to_numpy()
    y_score = score_df[TARGET].to_numpy()

    mlp = make_mlp(cfg)

    for _ in range(epochs):
        mlp.partial_fit(X_train, y_train)

    pred = mlp.predict(X_score)
    return metrics(y_score, pred)

# ------------------------------------------------------------
# Load
# ------------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

required = list(dict.fromkeys(
    FEATURES + PRE12_ENV + PRE24_ENV + ["FishingYear", TARGET]
))
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

print("=" * 94)
print("BLUEFIN MLP ROBUSTNESS SWEEP")
print("=" * 94)
print("\nRows by year:")
print(df.groupby("FishingYear").size().to_string())

# ------------------------------------------------------------
# Rolling chronological evaluation
#
# For each scored year:
#   internal stop year = score_year - 1
#   training years end at stop_year - 1
# Then refit through stop_year for the chosen epoch count
# and score the next year.
# ------------------------------------------------------------
fold_rows = []

score_years = [2023, 2024, 2025]

for cfg in CONFIGS:
    print("\n" + "-" * 94)
    print(
        f"Config {cfg['name']} | hidden={cfg['hidden']} "
        f"| alpha={cfg['alpha']} | lr={cfg['lr']}"
    )
    print("-" * 94)

    for score_year in score_years:
        stop_year = score_year - 1

        tune_train = df[df["FishingYear"] <= stop_year - 1].copy()
        stop_df = df[df["FishingYear"] == stop_year].copy()

        refit_train = df[df["FishingYear"] <= stop_year].copy()
        score_df = df[df["FishingYear"] == score_year].copy()

        best_epoch, stop_r2 = tune_epoch(tune_train, stop_df, cfg)
        m = refit_exact_epochs(refit_train, score_df, cfg, best_epoch)

        print(
            f"score {score_year}: stop on {stop_year}, "
            f"epoch {best_epoch:3d}, stop R² {stop_r2: .3f}, "
            f"future R² {m['R2']: .3f}, RMSE {m['RMSE']:.3f}"
        )

        fold_rows.append({
            "Config": cfg["name"],
            "Hidden": str(cfg["hidden"]),
            "Alpha": cfg["alpha"],
            "LearningRate": cfg["lr"],
            "ScoreYear": score_year,
            "StopYear": stop_year,
            "SelectedEpoch": best_epoch,
            "StopYearR2": stop_r2,
            **m,
        })

folds = pd.DataFrame(fold_rows)
folds.to_csv("results/bluefin_mlp_rolling_chrono_folds.csv", index=False)

summary = (
    folds.groupby(["Config", "Hidden", "Alpha", "LearningRate"], as_index=False)
    .agg(
        MeanFutureR2=("R2", "mean"),
        MedianFutureR2=("R2", "median"),
        MeanFutureRMSE=("RMSE", "mean"),
        WorstFutureR2=("R2", "min"),
        MeanSelectedEpoch=("SelectedEpoch", "mean"),
    )
    .sort_values(
        ["MeanFutureR2", "WorstFutureR2"],
        ascending=False,
    )
)

summary.to_csv("results/bluefin_mlp_rolling_chrono_summary.csv", index=False)

print("\n" + "=" * 94)
print("ROLLING CHRONOLOGICAL SUMMARY")
print("=" * 94)
print(summary.to_string(index=False))

best_name = summary.iloc[0]["Config"]
best_cfg = next(c for c in CONFIGS if c["name"] == best_name)

print("\nSelected config from 2023-2025 rolling performance:")
print(best_cfg)

# ------------------------------------------------------------
# Final 2026 test
#
# Tune epoch on:
#   train <= 2024, stop = 2025
# Then refit <= 2025 and score 2026.
# ------------------------------------------------------------
final_tune_train = df[df["FishingYear"] <= 2024].copy()
final_stop = df[df["FishingYear"] == 2025].copy()
final_refit = df[df["FishingYear"] <= 2025].copy()
final_test = df[df["FishingYear"] == 2026].copy()

final_epoch, final_stop_r2 = tune_epoch(
    final_tune_train,
    final_stop,
    best_cfg,
)

final_metrics = refit_exact_epochs(
    final_refit,
    final_test,
    best_cfg,
    final_epoch,
)

print("\n" + "=" * 94)
print("FINAL 2026 TEST")
print("=" * 94)
print(f"Selected config: {best_cfg['name']} {best_cfg['hidden']}")
print(f"alpha: {best_cfg['alpha']}")
print(f"Selected epoch from 2025 stop year: {final_epoch}")
print(f"2025 stop-year R²: {final_stop_r2:.4f}")
print(f"2026 RMSE: {final_metrics['RMSE']:.4f}")
print(f"2026 MAE:  {final_metrics['MAE']:.4f}")
print(f"2026 R²:   {final_metrics['R2']:.4f}")

# ------------------------------------------------------------
# One shuffled diagnostic using the selected config.
# This is intentionally NOT used for model selection.
# ------------------------------------------------------------
hist = df[df["FishingYear"] <= 2025].copy()

train_rand, test_rand = train_test_split(
    hist,
    test_size=0.20,
    random_state=42,
    shuffle=True,
)

# Use an 80/20 split of random-train as the stop set.
subtrain_rand, stop_rand = train_test_split(
    train_rand,
    test_size=0.20,
    random_state=43,
    shuffle=True,
)

rand_epoch, rand_stop_r2 = tune_epoch(
    subtrain_rand,
    stop_rand,
    best_cfg,
)

rand_metrics = refit_exact_epochs(
    train_rand,
    test_rand,
    best_cfg,
    rand_epoch,
)

print("\n" + "=" * 94)
print("SHUFFLED DIAGNOSTIC ONLY")
print("=" * 94)
print("Do NOT treat this as the real future performance estimate.")
print(f"Random holdout R²:   {rand_metrics['R2']:.4f}")
print(f"Random holdout RMSE: {rand_metrics['RMSE']:.4f}")
print(f"Chronological 2026 R²: {final_metrics['R2']:.4f}")
print(
    f"Random minus chronological R² gap: "
    f"{rand_metrics['R2'] - final_metrics['R2']:+.4f}"
)

final_out = pd.DataFrame([{
    "SelectedConfig": best_cfg["name"],
    "Hidden": str(best_cfg["hidden"]),
    "Alpha": best_cfg["alpha"],
    "LearningRate": best_cfg["lr"],
    "SelectedEpoch": final_epoch,
    "Stop2025_R2": final_stop_r2,
    "Test2026_RMSE": final_metrics["RMSE"],
    "Test2026_MAE": final_metrics["MAE"],
    "Test2026_R2": final_metrics["R2"],
    "RandomHoldout_RMSE": rand_metrics["RMSE"],
    "RandomHoldout_R2": rand_metrics["R2"],
    "RandomMinusChrono_R2Gap": rand_metrics["R2"] - final_metrics["R2"],
}])

final_out.to_csv("results/bluefin_mlp_robustness_final.csv", index=False)

print("\nCreated:")
print("results/bluefin_mlp_rolling_chrono_folds.csv")
print("results/bluefin_mlp_rolling_chrono_summary.csv")
print("results/bluefin_mlp_robustness_final.csv")
