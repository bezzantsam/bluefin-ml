import numpy as np
import pandas as pd

# ============================================================
# BLUEFIN + NOAA ENVIRONMENT MERGE
#
# Fixes the zero-match bug by using pandas DatetimeIndex.searchsorted
# directly instead of comparing integer timestamps with potentially
# different time units (microseconds vs nanoseconds).
# ============================================================

TRIPS_FILE = "data/bluefin_sd_moon_features_2020_2026.csv"
ENV_FILE = "data/raw/ndbc_bluefin_environment_2020_2026.csv"

OUTPUT_FILE = "data/bluefin_sd_moon_environment_2020_2026.csv"
COVERAGE_FILE = "results/bluefin_environment_merge_coverage.csv"

PACIFIC_TZ = "America/Los_Angeles"
G = 9.80665

STATIONS = {
    "46047": "Tanner",
    "46086": "Clemente",
}

SUMMARY_COLS = [
    "WindMeanKt",
    "WindMaxKt",
    "WindStdKt",
    "GustMaxKt",
    "WaveMeanFt",
    "WaveMaxFt",
    "WaveMedianFt",
    "DomPeriodMeanSec",
    "DomPeriodMinSec",
    "DomPeriodMaxSec",
    "AvgPeriodMeanSec",
    "AvgPeriodMinSec",
    "PressureMeanHPa",
    "SeaTempMeanC",
    "WaveSteepnessMean",
    "WaveSteepnessMax",
    "WindObs",
    "WaveObs",
]

def parse_trip_time_to_utc(series):
    parsed = pd.to_datetime(series, errors="coerce")

    try:
        if parsed.dt.tz is not None:
            return parsed.dt.tz_convert("UTC")
    except Exception:
        pass

    return (
        parsed.dt.tz_localize(
            PACIFIC_TZ,
            ambiguous="NaT",
            nonexistent="shift_forward",
        )
        .dt.tz_convert("UTC")
    )

def finite_values(series):
    x = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return x[np.isfinite(x)]

def summarize_chunk(s):
    out = {c: np.nan for c in SUMMARY_COLS}
    out["WindObs"] = 0
    out["WaveObs"] = 0

    wind = finite_values(s["WindSpeedKnots"])
    gust = finite_values(s["WindGustKnots"])
    wave_ft = finite_values(s["SigWaveHeightFt"])
    dpd = finite_values(s["DominantWavePeriodSec"])
    apd = finite_values(s["AverageWavePeriodSec"])
    pressure = finite_values(s["PressureHPa"])
    sst = finite_values(s["SeaTempC"])

    out["WindObs"] = len(wind)
    out["WaveObs"] = len(wave_ft)

    if len(wind):
        out["WindMeanKt"] = float(wind.mean())
        out["WindMaxKt"] = float(wind.max())
        out["WindStdKt"] = float(wind.std(ddof=0))

    if len(gust):
        out["GustMaxKt"] = float(gust.max())

    if len(wave_ft):
        out["WaveMeanFt"] = float(wave_ft.mean())
        out["WaveMaxFt"] = float(wave_ft.max())
        out["WaveMedianFt"] = float(np.median(wave_ft))

    if len(dpd):
        out["DomPeriodMeanSec"] = float(dpd.mean())
        out["DomPeriodMinSec"] = float(dpd.min())
        out["DomPeriodMaxSec"] = float(dpd.max())

    if len(apd):
        out["AvgPeriodMeanSec"] = float(apd.mean())
        out["AvgPeriodMinSec"] = float(apd.min())

    if len(pressure):
        out["PressureMeanHPa"] = float(pressure.mean())

    if len(sst):
        out["SeaTempMeanC"] = float(sst.mean())

    # Deep-water steepness H/L where L = gT^2/(2*pi)
    h = pd.to_numeric(s["SigWaveHeightM"], errors="coerce").to_numpy(dtype=float)
    t = pd.to_numeric(s["DominantWavePeriodSec"], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(h) & np.isfinite(t) & (t > 0)
    if valid.any():
        steep = (2 * np.pi * h[valid]) / (G * t[valid] ** 2)
        out["WaveSteepnessMean"] = float(steep.mean())
        out["WaveSteepnessMax"] = float(steep.max())

    return out

def blank_record():
    rec = {c: np.nan for c in SUMMARY_COLS}
    rec["WindObs"] = 0
    rec["WaveObs"] = 0
    return rec

def summarize_station_windows(station_df, starts, ends, prefix):
    station_df = (
        station_df.dropna(subset=["TimeUTC"])
        .sort_values("TimeUTC")
        .reset_index(drop=True)
    )

    # IMPORTANT FIX:
    # Search directly on timezone-aware timestamps. This avoids integer
    # time-unit mismatches between datetime64[us] and Timestamp nanoseconds.
    times = pd.DatetimeIndex(station_df["TimeUTC"])

    records = []

    for start, end in zip(starts, ends):
        if pd.isna(start) or pd.isna(end) or end <= start:
            records.append(blank_record())
            continue

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        left = times.searchsorted(start, side="left")
        right = times.searchsorted(end, side="right")

        if right <= left:
            records.append(blank_record())
        else:
            records.append(summarize_chunk(station_df.iloc[left:right]))

    out = pd.DataFrame.from_records(records, columns=SUMMARY_COLS)
    out.columns = [f"{prefix}{c}" for c in out.columns]
    return out

print("Loading trips...")
trips = pd.read_csv(TRIPS_FILE)

print("Loading NOAA observations...")
env = pd.read_csv(ENV_FILE)

env["StationID"] = (
    env["StationID"]
    .astype(str)
    .str.replace(r"\.0$", "", regex=True)
    .str.strip()
)
env["TimeUTC"] = pd.to_datetime(env["TimeUTC"], utc=True, errors="coerce")

print("\nSanity check:")
print("NOAA range:", env["TimeUTC"].min(), "through", env["TimeUTC"].max())
print("NOAA station IDs:", sorted(env["StationID"].dropna().unique().tolist()))
print("NOAA TimeUTC dtype:", env["TimeUTC"].dtype)

print("\nConverting fishing windows to UTC...")
trips["FishingStartUTC"] = parse_trip_time_to_utc(trips["FishingStart"])
trips["FishingEndUTC"] = parse_trip_time_to_utc(trips["FishingEnd"])

print(
    "Trip-window range:",
    trips["FishingStartUTC"].min(),
    "through",
    trips["FishingEndUTC"].max(),
)
print(
    "Valid fishing windows:",
    int(
        (
            trips["FishingStartUTC"].notna()
            & trips["FishingEndUTC"].notna()
        ).sum()
    ),
    "/",
    len(trips),
)

trips["Pre12StartUTC"] = trips["FishingStartUTC"] - pd.Timedelta(hours=12)
trips["Pre24StartUTC"] = trips["FishingStartUTC"] - pd.Timedelta(hours=24)

feature_blocks = []

for station_id, label in STATIONS.items():
    s = env[env["StationID"] == station_id].copy()

    if s.empty:
        raise RuntimeError(f"No NOAA rows found for station {station_id}")

    print(f"\n{label}: {len(s):,} NOAA rows")

    print("  fishing window...")
    during = summarize_station_windows(
        s,
        trips["FishingStartUTC"],
        trips["FishingEndUTC"],
        f"{label}_",
    )

    print("  12 h before fishing...")
    pre12 = summarize_station_windows(
        s,
        trips["Pre12StartUTC"],
        trips["FishingStartUTC"],
        f"{label}_Pre12_",
    )

    print("  24 h before fishing...")
    pre24 = summarize_station_windows(
        s,
        trips["Pre24StartUTC"],
        trips["FishingStartUTC"],
        f"{label}_Pre24_",
    )

    trips_with_wind = int((during[f"{label}_WindObs"] > 0).sum())
    trips_with_wave = int((during[f"{label}_WaveObs"] > 0).sum())

    print(f"  matched trips with wind:  {trips_with_wind:,}/{len(trips):,}")
    print(f"  matched trips with waves: {trips_with_wave:,}/{len(trips):,}")

    if trips_with_wind == 0:
        raise RuntimeError(
            f"{label} still matched zero trips. Stopping before writing bad output."
        )

    feature_blocks.extend([during, pre12, pre24])

features = pd.concat(feature_blocks, axis=1)
merged = pd.concat(
    [trips.reset_index(drop=True), features.reset_index(drop=True)],
    axis=1,
)

# ------------------------------------------------------------
# Regional composites
# ------------------------------------------------------------
print("\nBuilding regional composite...")

regional_data = {}

REGIONAL_BASE = [
    "WindMeanKt",
    "WindMaxKt",
    "WindStdKt",
    "GustMaxKt",
    "WaveMeanFt",
    "WaveMaxFt",
    "WaveMedianFt",
    "DomPeriodMeanSec",
    "DomPeriodMinSec",
    "DomPeriodMaxSec",
    "AvgPeriodMeanSec",
    "AvgPeriodMinSec",
    "PressureMeanHPa",
    "SeaTempMeanC",
    "WaveSteepnessMean",
    "WaveSteepnessMax",
]

for window in ["", "Pre12_", "Pre24_"]:
    for feat in REGIONAL_BASE:
        a = f"Tanner_{window}{feat}"
        b = f"Clemente_{window}{feat}"
        out = f"Regional_{window}{feat}"

        regional_data[out] = merged[[a, b]].mean(axis=1, skipna=True)

regional_df = pd.DataFrame(regional_data)
merged = pd.concat([merged, regional_df], axis=1)

def wind_bucket(x):
    if pd.isna(x):
        return pd.NA
    if x < 8:
        return "Calm <8 kt"
    if x < 15:
        return "Moderate 8-15 kt"
    if x < 22:
        return "Snotty 15-22 kt"
    return "Rough 22+ kt"

def wave_bucket(x):
    if pd.isna(x):
        return pd.NA
    if x < 3:
        return "Low <3 ft"
    if x < 5:
        return "Moderate 3-5 ft"
    if x < 7:
        return "Snotty 5-7 ft"
    return "Rough 7+ ft"

merged["Regional_WindBucket"] = merged["Regional_WindMeanKt"].apply(wind_bucket)
merged["Regional_WaveBucket"] = merged["Regional_WaveMeanFt"].apply(wave_bucket)

# ------------------------------------------------------------
# Coverage report
# ------------------------------------------------------------
coverage_rows = []

for source in ["Tanner", "Clemente", "Regional"]:
    for year, g in merged.groupby("FishingYear"):
        coverage_rows.append({
            "Source": source,
            "FishingYear": int(year),
            "Trips": len(g),
            "WindMean_AvailablePct":
                100 * g[f"{source}_WindMeanKt"].notna().mean(),
            "WaveMean_AvailablePct":
                100 * g[f"{source}_WaveMeanFt"].notna().mean(),
            "Period_AvailablePct":
                100 * g[f"{source}_DomPeriodMeanSec"].notna().mean(),
            "Steepness_AvailablePct":
                100 * g[f"{source}_WaveSteepnessMean"].notna().mean(),
        })

coverage = pd.DataFrame(coverage_rows)

merged.to_csv(OUTPUT_FILE, index=False)
coverage.to_csv(COVERAGE_FILE, index=False)

print("\n" + "=" * 84)
print("DONE")
print("=" * 84)
print(f"Merged trips: {len(merged):,}")
print(f"Columns: {len(merged.columns):,}")

print("\nREGIONAL COVERAGE BY YEAR")
print(
    coverage[coverage["Source"] == "Regional"]
    .to_string(index=False)
)

print("\nSNOTTY-WEATHER QUICK LOOK: WIND")
wind_summary = (
    merged.groupby("Regional_WindBucket", dropna=False)
    .agg(
        Trips=("Boat", "size"),
        AvgBluefinPerAngler=("BluefinPerAngler", "mean"),
        MedianBluefinPerAngler=("BluefinPerAngler", "median"),
        SuccessPct=("AnyBluefin", lambda s: 100 * s.mean()),
    )
    .reset_index()
)
print(wind_summary.to_string(index=False))

print("\nSNOTTY-WEATHER QUICK LOOK: WAVES")
wave_summary = (
    merged.groupby("Regional_WaveBucket", dropna=False)
    .agg(
        Trips=("Boat", "size"),
        AvgBluefinPerAngler=("BluefinPerAngler", "mean"),
        MedianBluefinPerAngler=("BluefinPerAngler", "median"),
        SuccessPct=("AnyBluefin", lambda s: 100 * s.mean()),
    )
    .reset_index()
)
print(wave_summary.to_string(index=False))

print("\nCreated:")
print(OUTPUT_FILE)
print(COVERAGE_FILE)
