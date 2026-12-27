"""The planner must give a trip the same FishingMonth the training data gives it:
the month of the fishing midpoint, not the month the boat gets back."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plan_summer_2027_bluefin_windows as planner


class PlannerMonth(unittest.TestCase):
    def test_three_day_trip_back_on_august_1_fished_in_july(self):
        self.assertEqual(planner.fishing_month("2027-08-01", "3 Day Trip"), 7)

    def test_three_day_trip_back_on_august_10_fished_in_august(self):
        self.assertEqual(planner.fishing_month("2027-08-10", "3 Day Trip"), 8)

    def test_every_summer_date_matches_the_training_rule(self):
        # Training rule: back at 06:00, equal travel each way, so the midpoint
        # of the fishing window is half the trip length before the return.
        for day in pd.date_range("2027-06-01", "2027-08-31"):
            for trip_type, hours in planner.TRIP_HOURS.items():
                midpoint = day + pd.Timedelta(hours=6) - pd.Timedelta(hours=hours) / 2
                with self.subTest(day=day.date(), trip_type=trip_type):
                    self.assertEqual(planner.fishing_month(day, trip_type), midpoint.month)


if __name__ == "__main__":
    unittest.main()
