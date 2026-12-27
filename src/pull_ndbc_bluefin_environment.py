import io
import time
from urllib.parse import quote

import pandas as pd
import requests

# ============================================================
# BLUEFIN OFFSHORE ENVIRONMENT DOWNLOAD
# NOAA NDBC observations via NOAA CoastWatch ERDDAP
#
# Period:
#   2020-01-01 through 2026-09-17
#
# Stations:
#   46086 = San Clemente Basin
#   46047 = Tanner Bank
#
# Outputs:
#   ndbc_bluefin_environment_2020_2026.csv
#   ndbc_bluefin_environment_coverage_2020_2026.csv
# ============================================================

START_DATE = "2020-01-01"
END_DATE = "2026-09-17"

STATIONS = {
    "46086": {
        "StationName": "San Clemente Basin",
        "Latitude": 32.504,
        "Longitude": -118.029,
    },
    "46047": {
        "StationName": "Tanner Bank",
        "Latitude": 32.418,
        "Longitude": -119.535,
    },
}

BASE_URL = (
    "https://coastwatch.pfeg.noaa.gov/erddap/"
    "tabledap/cwwcNDBCMet.csv"
)

# IMPORTANT: ERDDAP variable names are case-sensitive.
VARIABLES = [
    "station",
    "time",
    "longitude",
    "latitude",
    "WD",
    "WSPD",
    "GST",
    "WVHT",
    "DPD",
    "APD",
    "MWD",
    "BAR",
    "ATMP",
    "WTMP",
    "DEWP",
]

session = requests.Session()
session.headers.update({"User-Agent": "IEE520-Bluefin-Project/1.0"})

def month_periods(start_date, end_date):
    start = pd.Timestamp(start_date).to_period("M")
    end = pd.Timestamp(end_date).to_period("M")
    return pd.period_range(start, end, freq="M")

def build_url(station, start_ts, end_ts):
    variable_part = ",".join(VARIABLES)
    station_value = quote(f'"{station}"', safe="")
    start_value = start_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_value = end_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

    return (
        f"{BASE_URL}?{variable_part}"
        f"&station={station_value}"
        f"&time%3E={start_value}"
        f"&time%3C={end_value}"
    )

def download_chunk(station, start_ts, end_ts, max_attempts=4):
    url = build_url(station, start_ts, end_ts)

    for attempt in range(1, max_attempts + 1):
        try:
            r = session.get(url, timeout=90)

            if r.status_code == 404:
                return pd.DataFrame()

            if r.status_code >= 400:
                # Show NOAA's actual error message if anything is still wrong.
                msg = r.text[:1200].replace("\n", " ")
                raise RuntimeError(f"HTTP {r.status_code}: {msg}")

            # ERDDAP CSV has a header row then a units row.
            df = pd.read_csv(io.StringIO(r.text), skiprows=[1])
            return df

        except Exception as e:
            if attempt == max_attempts:
                raise RuntimeError(
                    f"Failed station {station}, "
                    f"{start_ts.date()} to {end_ts.date()}: {e}"
                )
            wait = 2 ** attempt
            print(f"  retry {attempt}/{max_attempts} after {wait}s: {e}")
            time.sleep(wait)

def clean_chunk(df, station):
    if df.empty:
        return df

    df = df.rename(columns={
        "station": "StationID",
        "time": "TimeUTC",
        "longitude": "Longitude",
        "latitude": "Latitude",
        "WD": "WindDirDeg",
        "WSPD": "WindSpeedMS",
        "GST": "WindGustMS",
        "WVHT": "SigWaveHeightM",
        "DPD": "DominantWavePeriodSec",
        "APD": "AverageWavePeriodSec",
        "MWD": "MeanWaveDirDeg",
        "BAR": "PressureHPa",
        "ATMP": "AirTempC",
        "WTMP": "SeaTempC",
        "DEWP": "DewPointC",
    })

    df["TimeUTC"] = pd.to_datetime(df["TimeUTC"], utc=True, errors="coerce")

    numeric_cols = [
        "Longitude", "Latitude",
        "WindDirDeg", "WindSpeedMS", "WindGustMS",
        "SigWaveHeightM", "DominantWavePeriodSec",
        "AverageWavePeriodSec", "MeanWaveDirDeg",
        "PressureHPa", "AirTempC", "SeaTempC", "DewPointC",
    ]
    for c in numeric_cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Remove ERDDAP/NDBC fill values and impossible direction values.
    for c in [
        "WindSpeedMS", "WindGustMS", "SigWaveHeightM",
        "DominantWavePeriodSec", "AverageWavePeriodSec",
        "PressureHPa", "AirTempC", "SeaTempC", "DewPointC",
    ]:
        if c in df:
            df.loc[df[c] <= -9999, c] = pd.NA

    for c in ["WindDirDeg", "MeanWaveDirDeg"]:
        if c in df:
            df.loc[(df[c] < 0) | (df[c] > 359), c] = pd.NA

    df["StationID"] = station
    df["StationName"] = STATIONS[station]["StationName"]

    # Fishing-friendly units.
    df["WindSpeedKnots"] = df["WindSpeedMS"] * 1.943844
    df["WindGustKnots"] = df["WindGustMS"] * 1.943844
    df["SigWaveHeightFt"] = df["SigWaveHeightM"] * 3.28084

    df["YearUTC"] = df["TimeUTC"].dt.year
    df["MonthUTC"] = df["TimeUTC"].dt.month
    df["DateUTC"] = df["TimeUTC"].dt.strftime("%Y-%m-%d")

    keep = [
        "StationID", "StationName", "TimeUTC",
        "Latitude", "Longitude",
        "WindDirDeg", "WindSpeedMS", "WindSpeedKnots",
        "WindGustMS", "WindGustKnots",
        "SigWaveHeightM", "SigWaveHeightFt",
        "DominantWavePeriodSec", "AverageWavePeriodSec",
        "MeanWaveDirDeg",
        "PressureHPa", "AirTempC", "SeaTempC", "DewPointC",
        "YearUTC", "MonthUTC", "DateUTC",
    ]
    return df[[c for c in keep if c in df.columns]]

all_parts = []
periods = month_periods(START_DATE, END_DATE)

for station, meta in STATIONS.items():
    print("\n" + "=" * 72)
    print(f"{station}  {meta['StationName']}")
    print("=" * 72)

    for period in periods:
        month_start = period.start_time.tz_localize("UTC")
        next_month = (period + 1).start_time.tz_localize("UTC")

        requested_start = pd.Timestamp(START_DATE, tz="UTC")
        requested_end_exclusive = pd.Timestamp(END_DATE, tz="UTC") + pd.Timedelta(days=1)

        chunk_start = max(month_start, requested_start)
        chunk_end = min(next_month, requested_end_exclusive)

        if chunk_start >= chunk_end:
            continue

        print(
            f"Downloading {chunk_start.strftime('%Y-%m')} ...",
            end=" ",
            flush=True,
        )

        df = download_chunk(station, chunk_start, chunk_end)
        df = clean_chunk(df, station)

        if len(df):
            print(f"{len(df):,} rows")
            all_parts.append(df)
        else:
            print("no rows")

        time.sleep(0.15)

if not all_parts:
    raise RuntimeError("No environmental data downloaded.")

env = pd.concat(all_parts, ignore_index=True)

env = (
    env.dropna(subset=["TimeUTC"])
       .drop_duplicates(subset=["StationID", "TimeUTC"], keep="last")
       .sort_values(["StationID", "TimeUTC"])
       .reset_index(drop=True)
)

start_utc = pd.Timestamp(START_DATE, tz="UTC")
end_utc = pd.Timestamp(END_DATE, tz="UTC") + pd.Timedelta(days=1)
env = env[(env["TimeUTC"] >= start_utc) & (env["TimeUTC"] < end_utc)].copy()

OUTPUT = "data/raw/ndbc_bluefin_environment_2020_2026.csv"
env.to_csv(OUTPUT, index=False)

# Coverage summary.
measure_cols = [
    "WindSpeedKnots",
    "WindGustKnots",
    "SigWaveHeightFt",
    "DominantWavePeriodSec",
    "AverageWavePeriodSec",
    "PressureHPa",
    "SeaTempC",
]

coverage_rows = []
for (station_id, station_name, year), g in env.groupby(
    ["StationID", "StationName", "YearUTC"], dropna=False
):
    row = {
        "StationID": station_id,
        "StationName": station_name,
        "Year": int(year),
        "Rows": len(g),
        "FirstObservationUTC": g["TimeUTC"].min(),
        "LastObservationUTC": g["TimeUTC"].max(),
    }
    for c in measure_cols:
        row[f"{c}_AvailablePct"] = 100 * g[c].notna().mean()
    coverage_rows.append(row)

coverage = pd.DataFrame(coverage_rows).sort_values(["StationID", "Year"])
COVERAGE_OUTPUT = "data/raw/ndbc_bluefin_environment_coverage_2020_2026.csv"
coverage.to_csv(COVERAGE_OUTPUT, index=False)

print("\n" + "=" * 72)
print("DONE")
print("=" * 72)
print(f"Rows: {len(env):,}")
print(f"Time range: {env['TimeUTC'].min()} through {env['TimeUTC'].max()}")

print("\nRows by station:")
print(env.groupby(["StationID", "StationName"]).size().to_string())

print("\nCoverage:")
show_cols = [
    "StationID", "StationName", "Year", "Rows",
    "WindSpeedKnots_AvailablePct",
    "SigWaveHeightFt_AvailablePct",
    "DominantWavePeriodSec_AvailablePct",
]
print(coverage[show_cols].to_string(index=False))

print("\nCreated:")
print(OUTPUT)
print(COVERAGE_OUTPUT)
