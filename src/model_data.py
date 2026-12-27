"""Feature lists, trip loading and models shared by the compare_ and check_ scripts."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

INPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"
TARGET = "BluefinPerAngler"

CATEGORIES = ["Boat", "TripType", "FishingMonth"]
TRIP_AND_MOON = [
    "Anglers",
    "MoonAgeMidDays",
    "MoonIllumMeanPct",
    "MoonWaxing",
    "MoonPhaseSin",
    "MoonPhaseCos",
    "MoonAboveHorizonFraction",
    "MoonlightProxyMean",
]
WEATHER_KINDS = [
    "WindMeanKt",
    "WindMaxKt",
    "WaveMeanFt",
    "WaveMaxFt",
    "DomPeriodMeanSec",
    "AvgPeriodMeanSec",
    "WaveSteepnessMean",
    "WaveSteepnessMax",
    "PressureMeanHPa",
]
WEATHER = [f"Regional_{k}" for k in WEATHER_KINDS]
WEATHER_BEFORE_TRIP = [f"Regional_{w}_{k}" for w in ("Pre12", "Pre24") for k in WEATHER_KINDS]

# Training passes for the 16-neuron network, chosen by
# experiments/run_bluefin_mlp_robustness_sweep.py on the year before each test year.
PASSES = {2023: 22, 2024: 17, 2025: 10, 2026: 10}


def load_trips():
    """Trips with complete weather, the same rows every saved experiment used."""
    trips = pd.read_csv(INPUT_FILE, low_memory=False)
    needed = CATEGORIES + TRIP_AND_MOON + WEATHER + WEATHER_BEFORE_TRIP + [TARGET, "FishingYear"]
    trips = trips.dropna(subset=needed).copy()
    trips["Week"] = pd.to_datetime(trips["Date"]).dt.strftime("%G-%V")
    return trips


def encode(train, test, numbers, scale):
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
            ("num", StandardScaler() if scale else "passthrough", numbers),
        ],
        sparse_threshold=0,
    )
    return prep.fit_transform(train), prep.transform(test)


def trip_length_average(train, test):
    return test["TripType"].map(train.groupby("TripType")[TARGET].mean()).to_numpy()


def linear(train, test, numbers):
    x, z = encode(train, test, numbers, scale=False)
    return LinearRegression().fit(x, train[TARGET]).predict(z)


def forest(train, test, numbers, seed=42):
    x, z = encode(train, test, numbers, scale=False)
    model = RandomForestRegressor(
        n_estimators=500, max_depth=14, min_samples_leaf=5,
        max_features="sqrt", random_state=seed, n_jobs=-1,
    )
    return model.fit(x, train[TARGET]).predict(z)


def small_network(train, test, numbers, passes, seed=42):
    x, z = encode(train, test, numbers, scale=True)
    model = MLPRegressor(
        hidden_layer_sizes=(16,), alpha=0.01, batch_size=128,
        learning_rate_init=0.001, random_state=seed,
    )
    y = train[TARGET].to_numpy()
    for _ in range(passes):
        model.partial_fit(x, y)
    return model.predict(z)


def large_network(train, test, numbers, seed=42):
    x, z = encode(train, test, numbers, scale=True)
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32), alpha=0.001, batch_size=128,
        learning_rate_init=0.001, max_iter=1000, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=40, random_state=seed,
    )
    return model.fit(x, train[TARGET]).predict(z)


def lead_range(actual, first, second, weeks, draws=4000):
    """95% range for R2(first) - R2(second), resampling whole weeks of trips.

    Trips in the same week share fish and weather, so they are not independent.
    """
    rng = np.random.default_rng(0)
    actual = np.asarray(actual)
    _, week_of = np.unique(weeks, return_inverse=True)
    groups = [np.where(week_of == i)[0] for i in range(week_of.max() + 1)]
    leads = []
    for _ in range(draws):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        y = actual[rows]
        error_gap = ((y - second[rows]) ** 2).sum() - ((y - first[rows]) ** 2).sum()
        leads.append(error_gap / ((y - y.mean()) ** 2).sum())
    return np.percentile(leads, [2.5, 97.5])
