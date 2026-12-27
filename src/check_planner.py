"""Would the planner's method have worked in past years?

Repeats what plan_summer_2027_bluefin_windows.py does (16-neuron network, 10
training passes, typical monthly weather) for 2023-2026 and compares it with the
past average for each trip length.
"""
import pandas as pd
from sklearn.metrics import r2_score

import model_data as md

OUTPUT_FILE = "results/planner_check.csv"
PLANNER_PASSES = 10


def main():
    trips = md.load_trips()
    numbers = md.TRIP_AND_MOON + md.WEATHER
    rows, scored = [], []
    for year in md.PASSES:
        train, test = trips[trips.FishingYear < year], trips[trips.FishingYear == year]
        typical = test.copy()
        medians = train.groupby("FishingMonth")[md.WEATHER].median()
        for column in md.WEATHER:
            typical[column] = test["FishingMonth"].map(medians[column])
        scored.append(pd.DataFrame({
            "Year": str(year),
            "Week": test["Week"],
            "Actual": test[md.TARGET],
            "Planner": md.small_network(train, typical, numbers, PLANNER_PASSES),
            "Average": md.trip_length_average(train, test),
        }))
    scored.append(pd.concat(scored).assign(Year="All four years"))
    for group in scored:
        actual, planner, average = (group[c].to_numpy() for c in ("Actual", "Planner", "Average"))
        low, high = md.lead_range(actual, planner, average, group["Week"])
        rows.append({
            "TestYear": group["Year"].iloc[0],
            "Planner_R2": r2_score(actual, planner),
            "TripLengthAverage_R2": r2_score(actual, average),
            "PlannerLead": r2_score(actual, planner) - r2_score(actual, average),
            "LeadLow95": low,
            "LeadHigh95": high,
        })
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_FILE, index=False)
    print(table.to_string(index=False))
    print("\nCreated:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
