# Predicting bluefin tuna catch on San Diego multi-day trips

How many bluefin will each angler catch on a 1.5 to 3 day trip out of San Diego? I trained a linear model, a random forest and small neural networks on 9,015 trips from 2020 through 2026, and tested each one on seasons it had never seen.

**Result:** the models explain about a quarter of the trip-to-trip variation in a good year. The neural network did not reliably beat simpler models. Knowing only how long the trip is gets you most of the way there.

## Scores on future years

Each model trains only on earlier years. R² is the share of trip-to-trip variation explained: 0 is no better than guessing the average, and 1 is perfect.

| Model | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|
| Neural network, 16 neurons | 0.060 | 0.267 | 0.213 | **0.269** |
| Linear regression | -0.003 | **0.283** | **0.265** | 0.257 |
| Random forest | 0.072 | 0.262 | 0.252 | 0.220 |
| Past average for each trip length | **0.121** | 0.190 | 0.237 | 0.221 |

No model wins every year. The network leads linear regression by 0.012 in 2026, but the 95% range for that lead runs from -0.04 to +0.06, so it could easily be chance.

Source: `src/compare_models_by_year.py`

## What I learned

### 1. These scores need weather nobody has in advance

The models use wind and waves measured **during** the trip. For a real forecast months ahead, the best you have is typical weather for the month. On 2026 trips:

| Weather given to the model | Linear regression | Network (mean of 20 runs) |
|---|---:|---:|
| Measured during the trip | 0.257 | 0.269 |
| Typical for the month | 0.223 | 0.195 |
| None | 0.227 | 0.207 |

Measured weather lowered the network's score in 2023, 2024 and 2025 and raised it only in 2026. I kept it partly because it helped in 2026, so 2026 is not a clean test of that choice.

Source: `src/check_weather_limit.py`

### 2. Shuffled test scores were misleading

My first tests shuffled all the trips together, and a larger network (64 and 32 neurons) scored about 0.40. But boats that return in the same week meet the same fish. Shuffling puts some of those trips in training and the rest in the test, so the model has already seen how that week went. Holding out whole weeks changes the ranking:

| Split | Linear regression | Random forest | Larger network |
|---|---:|---:|---:|
| Trips shuffled | 0.328 | 0.387 | **0.414** |
| Whole weeks held out | 0.255 | **0.260** | 0.171 |

The larger network goes from first to last. I no longer use shuffled scores to choose a model.

Source: `src/check_shuffled_splits.py`

### 3. Rough weather did not mean better fishing

I started with the idea that "snotty" weather helps the bite. Average catch was about 1.5 bluefin per angler with wind under 12 knots, 1.2 at 12 to 15 knots and 1.1 at 15 to 18 knots. The steepest, choppiest quarter of trips was also the weakest. This is a pattern in the data, not proof that wind causes slow fishing.

Source: `experiments/investigate_snotty_weather.py`

### 4. Two ideas that did not help

- **Weather from the 12 and 24 hours before fishing** did not improve predictions.
- **An El Niño index** made 2026 predictions worse, especially for the larger network.

## The 2027 trip planner

`src/plan_summer_2027_bluefin_windows.py` ranks summer 2027 dates using typical monthly weather. Run on 2023 through 2026, the same method scored 0.200, against 0.197 for the past average for each trip length. That is a tie, so I don't publish its date list or suggest booking from it.

Source: `src/check_planner.py`

## Data

| Source | Used for |
|---|---|
| [Sportfishing Report](https://www.sportfishingreport.com) dock totals | Boat, landing, trip length, anglers and fish counts |
| NOAA buoys 46047 (Tanner Bank) and 46086 (San Clemente Basin) | Wind, waves and pressure |
| [PyEphem](https://rhodesmill.org/pyephem/) | Moon phase, brightness and height |

I started from 116,994 California trip reports and kept 1.5, 2, 2.5 and 3 day trips from H&M Landing, Seaforth Sportfishing, Fisherman's Landing and Point Loma Sportfishing.

**The trip data is not in this repo.** It has the code and the score tables only.

## Run it

Written with Python 3.14. The tests run without any trip data:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests
```

To run everything else, put your trip reports in `data/raw/california_party_boat_trips_2020_2026.csv`, with the columns `Date`, `Boat`, `Landing`, `Anglers`, `TripType` and `BluefinTuna`. Then run these from the top folder, in order:

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/filter_trips.py` | Keeps the San Diego multi-day trips |
| 2 | `python src/engineer_fishing_windows.py` | Estimates when each boat was fishing |
| 3 | `python src/engineer_moon_features.py` | Adds the moon |
| 4 | `python src/pull_ndbc_bluefin_environment.py` | Downloads buoy data (slow: about 3.5 hours) |
| 5 | `python src/merge_bluefin_environment.py` | Adds wind, waves and pressure |
| 6 | `python src/compare_models_by_year.py` | Makes the main score table |

After step 5 you can run the other `src/` scripts and everything in `experiments/` in any order.

## What's here

```text
src/           data steps, model comparison, checks and the planner
experiments/   earlier experiments, plus a log of every result including failures
results/       score tables
tests/         tests for the trip filter and the planner's dates
```

## Known limits

- **Missing 2026 trips.** 129 of the 887 trips from 2026 are not scored, because both buoys had a 16-day gap in July 2026 when I downloaded the data. NOAA has since filled it, so a new download will give slightly different scores.
- **Blank fish counts.** 416 of the 2,055 zero-bluefin trips had a blank fish report. They are counted as zero, and some may be missing reports instead.
- **Estimated fishing times.** Dock totals give only a return date. I assume a 6 a.m. return and 8 hours of travel each way.

## Next

Add how well the whole fleet did in the seven days before departure, and test it on trips after 17 September 2026 that no model here has seen. That needs new trip data.
