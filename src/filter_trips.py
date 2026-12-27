"""Step 1. Cut the raw California trip reports down to the trips the models use.

Keeps the four San Diego landings, the four standard trip lengths, and reports
that list at least one angler. A blank fish count arrives here as zero bluefin.
"""
from pathlib import Path

import pandas as pd

INPUT_FILE = "data/raw/california_party_boat_trips_2020_2026.csv"
OUTPUT_FILE = "data/bluefin_sd_clean_standard_trips_2020_2026.csv"

LANDINGS = [
    "H&M Landing",
    "Seaforth Sportfishing",
    "Fisherman's Landing",
    "Point Loma Sportfishing",
]
TRIP_TYPES = ["1.5 Day Trip", "2 Day Trip", "2.5 Day Trip", "3 Day Trip"]


def keep_model_trips(trips):
    keep = (
        trips["Landing"].isin(LANDINGS)
        & trips["TripType"].isin(TRIP_TYPES)
        & (trips["Anglers"] > 0)
    )
    return trips[keep].reset_index(drop=True)


def main():
    trips = pd.read_csv(INPUT_FILE, low_memory=False)
    kept = keep_model_trips(trips)
    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(OUTPUT_FILE, index=False)
    print(f"Kept {len(kept):,} of {len(trips):,} trip reports")
    print("Created:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
