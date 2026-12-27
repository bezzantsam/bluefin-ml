import pandas as pd

# ---------------------------------------------------------
# LOAD CANONICAL CLEAN DATASET
# ---------------------------------------------------------

df = pd.read_csv("data/bluefin_sd_clean_standard_trips_2020_2026.csv")
df["Date"] = pd.to_datetime(df["Date"])

# ---------------------------------------------------------
# NOMINAL TRIP DURATIONS
#
# Based on actual San Diego schedules:
#
# 1.5 Day = ~35-36 hours
# 2 Day   = commonly ~43-46 hours
# 2.5 Day = ~59-60 hours
# 3 Day   = ~68-70 hours
#
# We use one representative duration for each standard trip.
# ---------------------------------------------------------

trip_hours = {
    "1.5 Day Trip": 36,
    "2 Day Trip": 44,
    "2.5 Day Trip": 60,
    "3 Day Trip": 68
}

df["TripHours"] = df["TripType"].map(trip_hours)

# Safety check: there should be NO oddball trip types
if df["TripHours"].isna().any():
    print("UNKNOWN TRIP TYPES FOUND:")
    print(df.loc[df["TripHours"].isna(), "TripType"].value_counts())
    raise ValueError("Unexpected trip type in clean dataset.")

# ---------------------------------------------------------
# ESTIMATED RETURN
#
# Most of the schedules you supplied return around 6 AM.
# Treat dock-total Date as the return date.
# ---------------------------------------------------------

df["EstimatedReturn"] = df["Date"] + pd.Timedelta(hours=6)

# Back-calculate departure
df["EstimatedDeparture"] = (
    df["EstimatedReturn"]
    - pd.to_timedelta(df["TripHours"], unit="h")
)

# ---------------------------------------------------------
# ESTIMATED FISHING WINDOWS
#
# Main assumption:
# 8 hours transit OUT
# 8 hours transit BACK
#
# Also calculate 6h and 10h transit assumptions so later
# we can test whether results depend too much on this guess.
# ---------------------------------------------------------

for travel_hours in [6, 8, 10]:

    start_col = f"FishingStart_{travel_hours}h"
    end_col = f"FishingEnd_{travel_hours}h"
    hours_col = f"FishableHours_{travel_hours}h"
    midpoint_col = f"FishingMidpoint_{travel_hours}h"

    df[start_col] = (
        df["EstimatedDeparture"]
        + pd.Timedelta(hours=travel_hours)
    )

    df[end_col] = (
        df["EstimatedReturn"]
        - pd.Timedelta(hours=travel_hours)
    )

    df[hours_col] = (
        (df[end_col] - df[start_col])
        .dt.total_seconds()
        / 3600
    )

    df[midpoint_col] = (
        df[start_col]
        + (df[end_col] - df[start_col]) / 2
    )

# ---------------------------------------------------------
# MAIN 8-HOUR VERSION
# ---------------------------------------------------------

df["FishingStart"] = df["FishingStart_8h"]
df["FishingEnd"] = df["FishingEnd_8h"]
df["FishableHours"] = df["FishableHours_8h"]
df["FishingMidpoint"] = df["FishingMidpoint_8h"]

# ---------------------------------------------------------
# EFFORT-ADJUSTED TARGETS
# ---------------------------------------------------------

df["BluefinPerAngler"] = (
    df["BluefinTuna"] / df["Anglers"]
)

df["BluefinPerAnglerHour"] = (
    df["BluefinTuna"]
    / (df["Anglers"] * df["FishableHours"])
)

df["AnyBluefin"] = (df["BluefinTuna"] > 0).astype(int)

# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------

output = "data/bluefin_sd_fishing_windows_2020_2026.csv"
df.to_csv(output, index=False)

print("\nCREATED:", output)
print("Trips:", len(df))

print("\nTRIP LENGTH / FISHING WINDOW SUMMARY")

summary = (
    df.groupby("TripType")
    .agg(
        Trips=("TripType", "size"),
        TripHours=("TripHours", "first"),
        FishableHours6=("FishableHours_6h", "first"),
        FishableHours8=("FishableHours_8h", "first"),
        FishableHours10=("FishableHours_10h", "first")
    )
)

print(summary.to_string())

print("\nSAMPLE TRIPS")

print(
    df[
        [
            "Date",
            "Boat",
            "TripType",
            "EstimatedDeparture",
            "FishingStart",
            "FishingEnd",
            "EstimatedReturn",
            "FishableHours",
            "BluefinTuna",
            "Anglers",
            "BluefinPerAngler"
        ]
    ]
    .head(20)
    .to_string(index=False)
)