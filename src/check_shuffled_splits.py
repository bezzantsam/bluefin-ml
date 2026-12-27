"""Compare shuffled 80/20 splits with splits that keep each week of trips together.

Shuffling puts trips from the same few days in both training and test, so a model
can score well by remembering how that week was fishing.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

import model_data as md

OUTPUT_FILE = "results/shuffled_split_check.csv"
SPLITS = 5


def main():
    trips = md.load_trips()
    numbers = md.TRIP_AND_MOON + md.WEATHER
    rows = []
    for name, splitter, groups in [
        ("trips shuffled", ShuffleSplit(SPLITS, test_size=0.2, random_state=7), None),
        ("whole weeks held out", GroupShuffleSplit(SPLITS, test_size=0.2, random_state=7), trips.Week),
    ]:
        scores = []
        for train_rows, test_rows in splitter.split(trips, groups=groups):
            train, test = trips.iloc[train_rows], trips.iloc[test_rows]
            scores.append([
                r2_score(test[md.TARGET], predicted)
                for predicted in (
                    md.linear(train, test, numbers),
                    md.forest(train, test, numbers),
                    md.large_network(train, test, numbers),
                )
            ])
        mean = np.mean(scores, axis=0)
        rows.append({
            "Split": name,
            "Linear_MeanR2": mean[0],
            "RandomForest_MeanR2": mean[1],
            "Network64x32_MeanR2": mean[2],
        })
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_FILE, index=False)
    print(table.to_string(index=False))
    print("\nCreated:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
