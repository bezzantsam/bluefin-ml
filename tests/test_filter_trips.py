"""Uses made-up trips, so it runs without the trip data."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from filter_trips import keep_model_trips


class FilterTrips(unittest.TestCase):
    def test_keeps_only_san_diego_standard_trips_with_anglers(self):
        trips = pd.DataFrame(
            [
                ("keep", "H&M Landing", "3 Day Trip", 20),
                ("other landing", "Elsewhere Landing", "3 Day Trip", 20),
                ("other length", "H&M Landing", "Full Day Trip", 20),
                ("no anglers", "H&M Landing", "3 Day Trip", 0),
                ("blank anglers", "H&M Landing", "3 Day Trip", None),
            ],
            columns=["Note", "Landing", "TripType", "Anglers"],
        )
        self.assertEqual(keep_model_trips(trips)["Note"].tolist(), ["keep"])


if __name__ == "__main__":
    unittest.main()
