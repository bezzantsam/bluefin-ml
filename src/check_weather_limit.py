"""How much of the score needs weather measured during the trip?

Each test year is scored three ways:
  measured  weather recorded by the buoys while the boat was fishing
  typical   the median weather for that month in earlier years, which is all
            anyone has when planning far ahead
  none      models trained without any weather
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score

import model_data as md

OUTPUT_FILE = "results/weather_limit_by_year.csv"
SEEDS = [42] + list(range(1, 20))


def main():
    trips = md.load_trips()
    with_weather = md.TRIP_AND_MOON + md.WEATHER
    rows = []
    for year, passes in md.PASSES.items():
        train, test = trips[trips.FishingYear < year], trips[trips.FishingYear == year]
        typical = test.copy()
        medians = train.groupby("FishingMonth")[md.WEATHER].median()
        for column in md.WEATHER:
            typical[column] = test["FishingMonth"].map(medians[column])
        for name, scored, numbers in [
            ("measured", test, with_weather),
            ("typical", typical, with_weather),
            ("none", test, md.TRIP_AND_MOON),
        ]:
            line = r2_score(test[md.TARGET], md.linear(train, scored, numbers))
            predictions = Parallel(n_jobs=4)(
                delayed(md.small_network)(train, scored, numbers, passes, s) for s in SEEDS
            )
            networks = [r2_score(test[md.TARGET], p) for p in predictions]
            rows.append({
                "TestYear": year,
                "Weather": name,
                "Linear_R2": line,
                "Network16_MeanR2": np.mean(networks),
                "Network16_MinR2": min(networks),
                "Network16_MaxR2": max(networks),
                "NetworkSeedsBeatingLinear": f"{sum(n > line for n in networks)} of {len(SEEDS)}",
            })
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_FILE, index=False)
    print(table.to_string(index=False))
    print("\nCreated:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
