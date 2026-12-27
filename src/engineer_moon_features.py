import pandas as pd
import numpy as np
import ephem
import math

# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "data/bluefin_sd_fishing_windows_2020_2026.csv"
OUTPUT_FILE = "data/bluefin_sd_moon_features_2020_2026.csv"

# Representative offshore Southern California point.
#
# IMPORTANT:
# Moon phase / illumination barely depend on this location.
# Location mainly matters for moon altitude and whether the moon
# is above or below the horizon.
#
# We can sensitivity-test this location later.
OBS_LAT = "32.5"
OBS_LON = "-118.5"

LOCAL_TIMEZONE = "America/Los_Angeles"

# Sample moon conditions every 2 hours during the fishing window.
SAMPLE_EVERY_HOURS = 2


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

datetime_cols = [
    "EstimatedDeparture",
    "EstimatedReturn",
    "FishingStart",
    "FishingEnd",
    "FishingMidpoint"
]

for col in datetime_cols:
    df[col] = pd.to_datetime(df[col])


# ============================================================
# BASIC FISHING FEATURES
# ============================================================

trip_days = {
    "1.5 Day Trip": 1.5,
    "2 Day Trip": 2.0,
    "2.5 Day Trip": 2.5,
    "3 Day Trip": 3.0
}

df["TripDays"] = df["TripType"].map(trip_days)

# Use actual estimated fishing midpoint rather than dock return date.
df["FishingYear"] = df["FishingMidpoint"].dt.year
df["FishingMonth"] = df["FishingMidpoint"].dt.month
df["FishingDayOfYear"] = df["FishingMidpoint"].dt.dayofyear
df["FishingDayOfWeek"] = df["FishingMidpoint"].dt.dayofweek


# ============================================================
# TIME CONVERSION
#
# Our boat schedules are local Pacific time.
# PyEphem expects UTC.
# ============================================================

def local_to_utc(local_datetime):

    ts = pd.Timestamp(local_datetime)

    ts = ts.tz_localize(
        LOCAL_TIMEZONE,
        nonexistent="shift_forward",
        ambiguous=False
    )

    ts = ts.tz_convert("UTC")

    return ts.tz_localize(None).to_pydatetime()


# ============================================================
# MOON OBSERVER
# ============================================================

observer = ephem.Observer()
observer.lat = OBS_LAT
observer.lon = OBS_LON
observer.elevation = 0


# ============================================================
# FAST MOON CALCULATION
#
# Used repeatedly across the fishing window.
# ============================================================

def moon_basic(local_datetime):

    utc_datetime = local_to_utc(local_datetime)

    observer.date = ephem.Date(utc_datetime)

    moon = ephem.Moon(observer)

    illumination = float(moon.phase)

    altitude_deg = math.degrees(float(moon.alt))

    above_horizon = 1 if altitude_deg > 0 else 0

    # Heuristic moonlight exposure proxy:
    # more illumination + higher moon = more potential moonlight.
    #
    # 0 = moon below horizon / essentially no exposure
    # approaching 1 = bright moon high overhead
    moonlight_proxy = (
        illumination / 100.0
        * max(math.sin(math.radians(altitude_deg)), 0)
    )

    return {
        "illumination": illumination,
        "altitude": altitude_deg,
        "above": above_horizon,
        "moonlight_proxy": moonlight_proxy
    }


# ============================================================
# DETAILED MOON CALCULATION
#
# Used for start, midpoint and end.
# ============================================================

def moon_detailed(local_datetime):

    basic = moon_basic(local_datetime)

    utc_datetime = local_to_utc(local_datetime)

    current = ephem.Date(utc_datetime)

    previous_new = ephem.previous_new_moon(current)
    next_new = ephem.next_new_moon(current)

    previous_full = ephem.previous_full_moon(current)
    next_full = ephem.next_full_moon(current)

    # Actual lunar-cycle length surrounding this date
    cycle_days = float(next_new - previous_new)

    moon_age_days = float(current - previous_new)

    phase_fraction = moon_age_days / cycle_days

    phase_angle = 2 * math.pi * phase_fraction

    # Determine waxing vs waning using which event comes next
    next_full_distance = float(next_full - current)
    next_new_distance = float(next_new - current)

    waxing = 1 if next_full_distance < next_new_distance else 0

    # Distance to closest new moon
    days_from_new = min(
        abs(float(current - previous_new)),
        abs(float(next_new - current))
    )

    # Distance to closest full moon
    days_from_full = min(
        abs(float(current - previous_full)),
        abs(float(next_full - current))
    )

    basic.update({
        "age_days": moon_age_days,
        "cycle_days": cycle_days,
        "phase_fraction": phase_fraction,
        "phase_angle": phase_angle,
        "phase_sin": math.sin(phase_angle),
        "phase_cos": math.cos(phase_angle),
        "waxing": waxing,
        "days_from_new": days_from_new,
        "days_from_full": days_from_full
    })

    return basic


# ============================================================
# HUMAN-READABLE PHASE
# ============================================================

phase_names = [
    "New Moon",
    "Waxing Crescent",
    "First Quarter",
    "Waxing Gibbous",
    "Full Moon",
    "Waning Gibbous",
    "Last Quarter",
    "Waning Crescent"
]


def phase_name(phase_fraction):

    index = int(
        ((phase_fraction * 8) + 0.5) % 8
    )

    return phase_names[index]


def illumination_bin(value):

    value = min(max(value, 0), 99.999)

    low = int(value // 10) * 10

    high = low + 10

    return f"{low}-{high}%"


# ============================================================
# PROCESS EVERY TRIP
# ============================================================

moon_features = []

total = len(df)

for i, row in df.iterrows():

    start_time = row["FishingStart"]
    midpoint_time = row["FishingMidpoint"]
    end_time = row["FishingEnd"]

    # --------------------------------------------------------
    # START / MID / END MOON VALUES
    # --------------------------------------------------------

    start = moon_detailed(start_time)
    midpoint = moon_detailed(midpoint_time)
    end = moon_detailed(end_time)

    # --------------------------------------------------------
    # SAMPLE ENTIRE FISHING WINDOW
    # --------------------------------------------------------

    sample_times = list(
        pd.date_range(
            start=start_time,
            end=end_time,
            freq=f"{SAMPLE_EVERY_HOURS}h"
        )
    )

    # Make sure exact fishing end is included
    if not sample_times or sample_times[-1] != end_time:
        sample_times.append(end_time)

    samples = [
        moon_basic(t)
        for t in sample_times
    ]

    illuminations = np.array([
        x["illumination"]
        for x in samples
    ])

    altitudes = np.array([
        x["altitude"]
        for x in samples
    ])

    above = np.array([
        x["above"]
        for x in samples
    ])

    moonlight = np.array([
        x["moonlight_proxy"]
        for x in samples
    ])

    # --------------------------------------------------------
    # WINDOW SUMMARY FEATURES
    # --------------------------------------------------------

    mean_illum = illuminations.mean()

    above_fraction = above.mean()

    estimated_moon_above_hours = (
        above_fraction * row["FishableHours"]
    )

    features = {

        # ----------------------------------------------------
        # MIDPOINT LUNAR CYCLE
        # ----------------------------------------------------

        "MoonAgeMidDays":
            midpoint["age_days"],

        "MoonCycleLengthDays":
            midpoint["cycle_days"],

        "MoonPhaseFraction":
            midpoint["phase_fraction"],

        "MoonPhaseAngleRad":
            midpoint["phase_angle"],

        "MoonPhaseSin":
            midpoint["phase_sin"],

        "MoonPhaseCos":
            midpoint["phase_cos"],

        "MoonWaxing":
            midpoint["waxing"],

        "MoonWaxingLabel":
            "Waxing" if midpoint["waxing"] else "Waning",

        "MoonPhaseName":
            phase_name(midpoint["phase_fraction"]),

        "MoonDaysFromNew":
            midpoint["days_from_new"],

        "MoonDaysFromFull":
            midpoint["days_from_full"],


        # ----------------------------------------------------
        # ILLUMINATION START / MID / END
        # ----------------------------------------------------

        "MoonIllumStartPct":
            start["illumination"],

        "MoonIllumMidPct":
            midpoint["illumination"],

        "MoonIllumEndPct":
            end["illumination"],

        "MoonIllumChangePct":
            end["illumination"]
            - start["illumination"],


        # ----------------------------------------------------
        # ILLUMINATION DURING ENTIRE FISHING WINDOW
        # ----------------------------------------------------

        "MoonIllumMeanPct":
            mean_illum,

        "MoonIllumMinPct":
            illuminations.min(),

        "MoonIllumMaxPct":
            illuminations.max(),

        "MoonIllumStdPct":
            illuminations.std(),

        "MoonIllumRangePct":
            illuminations.max()
            - illuminations.min(),

        "MoonIllumBin10":
            illumination_bin(mean_illum),


        # ----------------------------------------------------
        # ALTITUDE / HORIZON
        # ----------------------------------------------------

        "MoonAltStartDeg":
            start["altitude"],

        "MoonAltMidDeg":
            midpoint["altitude"],

        "MoonAltEndDeg":
            end["altitude"],

        "MoonAltMeanDeg":
            altitudes.mean(),

        "MoonAltMinDeg":
            altitudes.min(),

        "MoonAltMaxDeg":
            altitudes.max(),

        "MoonAboveHorizonFraction":
            above_fraction,

        "MoonAboveHorizonHours":
            estimated_moon_above_hours,


        # ----------------------------------------------------
        # MOONLIGHT PROXY
        # ----------------------------------------------------

        "MoonlightProxyMean":
            moonlight.mean(),

        "MoonlightProxyMax":
            moonlight.max(),

        "MoonlightProxyStart":
            start["moonlight_proxy"],

        "MoonlightProxyMid":
            midpoint["moonlight_proxy"],

        "MoonlightProxyEnd":
            end["moonlight_proxy"],


        # ----------------------------------------------------
        # SAME ILLUMINATION BUT DIFFERENT DIRECTION
        #
        # Example:
        # +30 = 30% waxing
        # -30 = 30% waning
        # ----------------------------------------------------

        "MoonIllumSignedWaxWane":
            midpoint["illumination"]
            if midpoint["waxing"]
            else -midpoint["illumination"]
    }

    moon_features.append(features)

    if (i + 1) % 500 == 0:
        print(
            f"Processed {i + 1:,} / {total:,} trips"
        )


# ============================================================
# ADD FEATURES TO DATAFRAME
# ============================================================

moon_df = pd.DataFrame(moon_features)

df = pd.concat(
    [
        df.reset_index(drop=True),
        moon_df.reset_index(drop=True)
    ],
    axis=1
)


# ============================================================
# SAVE FINAL FEATURE DATASET
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nDONE")
print("Created:", OUTPUT_FILE)
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# QUICK MOON SUMMARY
# ============================================================

print("\nMOON ILLUMINATION / WAX-WANE SUMMARY")

summary = (
    df.groupby(
        [
            "MoonIllumBin10",
            "MoonWaxingLabel"
        ],
        observed=True
    )
    .agg(
        Trips=("BluefinTuna", "size"),
        AvgBluefin=("BluefinTuna", "mean"),
        AvgBluefinPerAngler=("BluefinPerAngler", "mean"),
        SuccessPct=("AnyBluefin", "mean")
    )
)

summary["SuccessPct"] *= 100

print(
    summary
    .round(3)
    .to_string()
)


print("\nSAMPLE MOON FEATURES")

print(
    df[
        [
            "FishingMidpoint",
            "Boat",
            "TripType",
            "FishingMonth",
            "MoonPhaseName",
            "MoonWaxingLabel",
            "MoonIllumMidPct",
            "MoonIllumMeanPct",
            "MoonAgeMidDays",
            "MoonAboveHorizonFraction",
            "MoonlightProxyMean",
            "BluefinPerAngler"
        ]
    ]
    .head(20)
    .to_string(index=False)
)