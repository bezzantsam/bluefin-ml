"""Score each model on 2023, 2024, 2025 and 2026, training only on earlier years."""
import pandas as pd
from sklearn.metrics import r2_score

import model_data as md

OUTPUT_FILE = "results/model_scores_by_year.csv"


def main():
    trips = md.load_trips()
    numbers = md.TRIP_AND_MOON + md.WEATHER
    rows = []
    for year, passes in md.PASSES.items():
        train, test = trips[trips.FishingYear < year], trips[trips.FishingYear == year]
        actual = test[md.TARGET].to_numpy()
        network = md.small_network(train, test, numbers, passes)
        line = md.linear(train, test, numbers)
        low, high = md.lead_range(actual, network, line, test.Week)
        rows.append({
            "TestYear": year,
            "TestTrips": len(test),
            "Network16_R2": r2_score(actual, network),
            "Linear_R2": r2_score(actual, line),
            "RandomForest_R2": r2_score(actual, md.forest(train, test, numbers)),
            "TripLengthAverage_R2": r2_score(actual, md.trip_length_average(train, test)),
            "NetworkLeadOverLinear": r2_score(actual, network) - r2_score(actual, line),
            "LeadLow95": low,
            "LeadHigh95": high,
        })
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_FILE, index=False)
    print(table.to_string(index=False))
    print("\nCreated:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
