# Learning notes

One section per phase: what was built, the real results, and questions the
teacher might ask.

---

## Phase 0: Setup (18 Nov 2026)

### What was built

- The project folders, laid out as in CLAUDE.md.
- A virtual environment (`.venv/`), so the packages for this project stay
  separate from the rest of the computer.
- `requirements.txt` with an exact version for every package, so a fresh
  install gets the same versions I used.
- `.gitignore`, so the virtual environment and cache files never go into git.
- The dataset, downloaded from the UCI repository and stored unchanged in
  `data/raw/Daily_Demand_Forecasting_Orders.csv`.
- A test (`tests/test_setup.py`) that checks the file exists and loads with
  the right shape.
- A git repository with a first commit.

### Real results

- Downloaded file: 5,138 bytes, columns separated by semicolons.
- Loaded with pandas: **60 rows, 13 columns**, as expected.
- `pytest`: **2 passed, 0 failed**.
- Versions: Python 3.13.7, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1,
  matplotlib 3.11.2, streamlit 1.67.0, joblib 1.6.0, pytest 9.2.0,
  jupyter 1.1.1.

Two things in the first rows of the file to check in Phase 1:

1. Day of the week appears as 4, 5, 6, so it is probably coded 2 to 6,
   not 1 to 5.
2. Order numbers look like `316.307` and `539.577`. The dot could be a
   decimal point or a thousands separator. pandas reads them as decimals for
   now. The sector columns (for example `65556`) have no dot at all.

### Questions the teacher might ask

**Why use a virtual environment?**
It keeps this project's packages and versions separate from other projects.
Together with the pinned `requirements.txt`, anyone can rebuild the same
setup and get the same results.

**Why is the raw data never edited?**
So there is always an original to go back to. All cleaning happens in code,
which means every change can be seen and repeated. The cleaned version goes
into `data/processed/`.

**What does your first test check, and why test something so simple?**
It checks that the data file exists and loads with 60 rows and 13 columns.
If the file were missing, damaged, or read with the wrong separator (a comma
instead of a semicolon), every later step would fail or give wrong results.
This test catches that early.

---

## Phase 1: Understand the data (18 Nov 2026)

### What was built

- `notebooks/01_explore_data.ipynb`: looks at the file format, shape, types,
  missing values, summary statistics, how the calendar columns are coded,
  whether the days are consecutive, four plots, and the leakage proof.
- Four figures in `reports/figures/`:
  - `01_total_orders_over_time.png`
  - `02_average_per_weekday.png`
  - `03_average_per_week_of_month.png`
  - `04_correlation_heatmap.png`
- A data dictionary in `README.md`: every column, what it means, and whether
  a planner knows it in advance.

### Real results

**How to read the numbers.** The dot in values like `316.307` is a
**thousands separator**, not a decimal point. All 396 numbers with a dot have
exactly 3 digits after it, and only this reading makes the sums below exact.
So the file must be read with `thousands="."`, and every value is a whole
number. The target is about **300,000 orders a day**, not about 300.

**Basic facts**

- 60 rows × 13 columns, 0 missing values, 0 duplicate rows.
- Total orders per day: average **300,873**, median 288,034,
  lowest 129,412, busiest 616,453, standard deviation 89,602.
- `day_of_week` is coded **2 = Monday … 6 = Friday** (Portuguese:
  *segunda-feira* = "second day"). `week_of_month` is 1–5.
- Rows per weekday: Mon 11, Tue 12, Wed 13, Thu 12, Fri 12.

**Calendar patterns**

| Weekday | Average orders | Std. dev. |
|---|---|---|
| Mon | 390,215 | 69,289 |
| Tue | 303,932 | 105,233 |
| Wed | 281,928 | 89,265 |
| Thu | 273,968 | 56,733 |
| Fri | 263,348 | 70,499 |

Monday is clearly the busiest day. But the spread *inside* each weekday
(57,000–105,000) is about as large as the differences between weekdays, so
calendar features alone will leave a large error.

The week of the month shows a weaker pattern (week 2 lowest at 265,764,
week 5 highest at 346,511) with very wide spreads.

**The days are not perfectly consecutive.** The rows form 3 blocks (most
likely 3 months: 19, 20 and 21 days). Inside block 2, two working days are
missing: Friday of week 3 and Monday of week 4. They may have been holidays;
the data does not say. This matters in Phase 5 for "yesterday's orders".

**The leakage proof**

| Sum | Largest difference from the total | Days that match exactly |
|---|---|---|
| `type_a + type_b + type_c` | 0 | 60 of 60 |
| `non_urgent + urgent` | 169,275 | 13 of 60 |
| `non_urgent + urgent + fiscal_sector` | 0 | 60 of 60 |

**This corrects the project plan.** The plan said `non_urgent + urgent`
equals the total. It does not: `fiscal_sector` is the missing piece. The 13
days where the plan's sum works are exactly the 13 days where
`fiscal_sector` is 0. So **six** columns cannot be features, not five:
`non_urgent`, `urgent`, `type_a`, `type_b`, `type_c`, `fiscal_sector`.

**Correlation does not reveal leakage.** `fiscal_sector` has a correlation
of only 0.21 with the total, even though it is part of it. Only checking the
sum revealed it. The strongest correlations with the total are `non_urgent`
(0.93), `type_b` (0.90), `type_c` (0.80) and `banking_2` (0.80);
`day_of_week` is −0.44 (later in the week means fewer orders).

### Questions the teacher might ask

**How did you find out that `fiscal_sector` is leaky? Its correlation is
only 0.21.**
Correlation was not the tool. I added the parts together.
`non_urgent + urgent` was off by up to 169,275 orders, and on every day the
gap was exactly the `fiscal_sector` value. With `fiscal_sector` included the
sum matches on all 60 days. A column can be a direct piece of the target and
still have a low correlation, because it is small on most days.

**How do you know the dot is a thousands separator?**
Three reasons. Every one of the 396 dotted numbers has exactly three digits
after the dot. With the thousands reading, all values become whole numbers,
which makes sense for order counts. And only this reading makes the order
columns add up exactly to the total; with the decimal reading, the
`fiscal_sector` values written without a dot are 1000 times too big.

**What do the plots tell you about predicting from the calendar only?**
Monday is clearly busier (390,215 on average vs 263,348 on Friday), so the
weekday carries real information. But the spread inside one weekday is
57,000–105,000 orders, about as big as the differences between days. So a
calendar-only model will have a large error, probably tens of thousands of
orders.

---

## Phase 2: Data preparation (29 Nov 2026)

### What was built

- `src/data.py`, the one place where data is loaded and prepared:
  - `load_raw()` reads the original CSV with `sep=";"` and `thousands="."`.
  - `clean()` renames the 13 long headers to short snake_case names, puts
    the columns in a fixed order, stops with an error if a column or a value
    is missing, and stores every value as a whole number (`int64`).
  - `get_features(df, feature_set)` returns the columns for one of three
    feature sets, and `get_target(df)` returns `total_orders`.
  - `one_hot_calendar()` turns the weekday and week-of-month codes into 0/1
    columns.
  - The column groups are written once at the top of the file
    (`CALENDAR_COLUMNS`, `SECTOR_COLUMNS`, `BREAKDOWN_COLUMNS`), so the rule
    "never use the breakdown columns" lives in a single place.
- The cleaned table: `data/processed/daily_orders_clean.csv`
  (comma-separated, short names, whole numbers). Created with
  `python -m src.data`.
- `tests/test_data.py` with 17 tests.

**The three feature sets** (uses the Phase 1 finding: six leaky columns)

| Set | Columns | After one-hot | Used for |
|---|---|---|---|
| `honest` | `week_of_month`, `day_of_week` | 8 | The main model and the app |
| `what_if` | calendar + `traffic_controller`, `banking_1`, `banking_2`, `banking_3` | 12 | Optional scenario, clearly labelled |
| `leaky` | calendar + the 6 breakdown columns + the 4 sector columns | 18 | Leakage demonstration only, never the app |

The six breakdown columns are `non_urgent`, `urgent`, `type_a`, `type_b`,
`type_c` and `fiscal_sector`.

**Why a weekday is not a quantity.** `day_of_week` is stored as 2 to 6, but
these are labels, not amounts. If the model used the number directly, it
would assume Friday (6) is "three times" Tuesday (2), and that each step
from one day to the next changes orders by the same fixed amount. A linear
model would be forced to draw one straight line through the weekdays. The
data does not look like that: Monday is far above the rest (390,215) and
Tuesday to Friday are close together (263,348–303,932). With one-hot
encoding each day gets its own 0/1 column, so the model can learn a separate
effect for each day. The same goes for week of the month.

One category of each column is dropped: Monday and week 1. They become the
*reference*. A row of all zeros means "Monday in week 1", and every
coefficient means "how many orders more or fewer than Monday" (or week 1).
If all five days were kept, the five columns would always add up to 1,
which is the same information as the intercept, and the coefficients would
not be unique (the "dummy variable trap").

The list of possible values is fixed in the code (days 2–6, weeks 1–5).
That way a single day typed into the app gives the same 8 columns as the
full data. A test checks this.

### Real results

- Cleaned data: **60 rows × 13 columns**, all 13 columns `int64`,
  **0 missing values**.
- First row check: `316.307` → 316,307 and the total `539.577` → 539,577.
- `total_orders` after cleaning: mean 300,873, median 288,034,
  min 129,412, max 616,453, std 89,602 (the same as Phase 1).
- Largest difference between `type_a + type_b + type_c` and the total: **0**.
- Largest difference between `non_urgent + urgent + fiscal_sector` and the
  total: **0**.
- `pytest`: **19 passed, 0 failed** (17 new in `test_data.py`, 2 from
  Phase 0).

What the tests check:

- the shape (60 × 13) and the exact column names after cleaning
- no missing values, and every column is a whole number
- the dot is read as a thousands separator (first row = 539,577)
- weekday codes are exactly 2–6 and weeks are within 1–5
- both breakdown sums equal the target (tolerance of 1 order)
- `honest` and `what_if` contain no breakdown column and not the target
- `leaky` contains the breakdown columns but never the target itself
- an unknown feature set name gives an error instead of a silent mistake
- one-hot gives the same columns for one day as for all 60 days
- the saved processed file is identical to the output of `clean()`

### Questions the teacher might ask

**Why did you one-hot encode the weekday instead of using the number 2–6?**
Because the number is a label, not an amount. Using it directly forces a
straight-line effect: each later day changes orders by the same step. The
data shows Monday far above the other days and Tuesday to Friday close
together. One-hot gives each day its own column and its own effect.
Monday and week 1 are the reference, so the coefficients are read as
"compared with Monday".

**How do you make sure the leaky columns never get into a model by
mistake?**
The six breakdown columns are listed once in `src/data.py`. The honest and
what-if sets are built only from the calendar and sector lists, and a test
fails if any breakdown column or the target appears in them. Every model
gets its columns from `get_features()`, never by picking columns by hand.

**Why keep cleaning in code instead of fixing the CSV in Excel?**
The raw file stays untouched, and every change (separator, thousands
separator, new names, types) is written down in `clean()` and can be run
again. A test checks that the saved processed file is exactly what
`clean()` produces, so the two can never drift apart.

---

## Phase 3: Baselines and models (29 Nov 2026)

### What was built

- `src/models.py`
  - `MeanBaseline`: always predicts the average of the training days.
  - `WeekdayMeanBaseline`: predicts the training average for that weekday
    ("Mondays averaged N orders, so predict N"). A weekday that never
    appeared in training gets the overall training mean.
  - `linear_regression()`: one-hot calendar columns (from Phase 2), then
    linear regression. Both steps are in one pipeline, so the one-hot step is
    always applied the same way, in every fold and later in the app.
  - `decision_tree(depth)` for depths 2, 3 and 4, and `random_forest()` with
    200 trees of depth at most 4. Trees use the raw codes: a tree asks yes/no
    questions like "day_of_week ≤ 2.5?", which separates Monday from the
    rest in one split.
  - Every model uses `random_state=42`.
- `src/evaluate.py`
  - `mae()`, `rmse()`, `r2()` written out in numpy, so each formula is visible.
  - `fold_scores()` runs repeated 5-fold cross-validation (5 folds ×
    10 repeats = 50 test folds of 12 days each). In every fold the model is
    fitted on the 48 training days only, so the baselines never see the test
    days. All models get exactly the same 50 splits, which makes the
    comparison fair.
  - `cross_validate()` returns the mean and standard deviation of MAE, RMSE
    and R² across the 50 folds.
  - `python -m src.evaluate` runs everything and saves the results.
- Outputs:
  - `reports/results.csv`: one row per model and feature set, with an
    `evaluation` column (Phase 5 adds time-ordered rows).
  - `reports/fold_scores.csv`: all 50 fold scores of every run (for the
    Phase 4/5 spread and box plots).
  - `reports/figures/05_mae_comparison.png`: MAE bar chart with ±1 std
    error bars and a dashed line at the weekday baseline.
- `tests/test_evaluate.py` (8 tests) and `tests/test_models.py` (8 tests).

### Real results

Repeated 5-fold CV, 5 × 10 = 50 folds. Mean ± standard deviation across folds.
For scale: the average day has 300,873 orders.

| Model | Features | MAE | RMSE | R² |
|---|---|---|---|---|
| mean baseline | none | 66,562 ± 15,045 | 87,704 ± 22,494 | −0.154 ± 0.224 |
| weekday baseline | weekday | 60,349 ± 12,908 | 81,690 ± 23,874 | −0.018 ± 0.329 |
| linear regression | honest | **60,222** ± 14,704 | 84,323 ± 25,982 | −0.085 ± 0.377 |
| decision tree (depth 2) | honest | 62,785 ± 14,744 | 87,202 ± 24,298 | −0.179 ± 0.429 |
| decision tree (depth 3) | honest | 63,825 ± 16,016 | 89,627 ± 25,476 | −0.219 ± 0.374 |
| decision tree (depth 4) | honest | 67,709 ± 16,223 | 98,037 ± 29,036 | −0.524 ± 0.744 |
| random forest | honest | 63,579 ± 15,261 | 90,862 ± 24,555 | −0.281 ± 0.470 |
| linear regression | what-if | **27,018** ± 8,126 | 37,675 ± 13,220 | 0.742 ± 0.160 |
| decision tree (depth 2) | what-if | 49,753 ± 13,242 | 63,703 ± 18,147 | 0.344 ± 0.278 |
| decision tree (depth 3) | what-if | 49,757 ± 14,050 | 63,602 ± 19,282 | 0.326 ± 0.324 |
| decision tree (depth 4) | what-if | 48,471 ± 14,462 | 61,344 ± 19,360 | 0.362 ± 0.345 |
| random forest | what-if | 38,247 ± 10,010 | 51,277 ± 14,498 | 0.582 ± 0.172 |
| linear regression | **leaky** | 0.00000017 | 0.0000002 | 1.000 |

**What the table says**

1. **No honest model really beats the weekday baseline.** The best honest
   model, linear regression, has an MAE of 60,222 against the weekday
   baseline's 60,349: a difference of **127 orders**, while the spread
   across folds is about **13,000–15,000**. That difference is noise. With
   only the calendar, "use the average for that weekday" is as good as
   anything we tried. This is a valid finding, not a failure.
2. **More complex honest models are worse.** The deeper the tree, the higher
   the error (62,785 → 63,825 → 67,709), and the random forest (63,579) is
   also worse than the baseline. With 48 training days and only two calendar
   columns, extra flexibility learns noise (overfitting).
3. **The weekday matters, but only a little.** Weekday baseline vs mean
   baseline: 60,349 vs 66,562, about 6,200 orders (9%) better.
4. **All honest R² values are below 0.** R² is computed inside each test
   fold of 12 days and compared with *that fold's own* average, which the
   model never saw. Even the weekday baseline (−0.018) does not beat that.
   Put simply, calendar features explain almost none of the day-to-day
   variation.
5. **The sector columns help a lot (what-if).** Linear regression drops from
   60,222 to **27,018** (55% lower), with R² 0.742. The random forest gets
   38,247 and the trees around 49,000. But a planner probably does not know
   these numbers in the morning, so this stays a "what-if" scenario.
6. **The leak is confirmed.** With the breakdown columns, linear regression
   misses by 0.00000017 orders on average (R² = 1.000). It is simply adding
   the parts together. A perfect score on a real-world problem is a warning
   sign, not a success.

### Questions the teacher might ask

**Your honest model does not beat the baseline. Is the project a failure?**
No. The question was "can the calendar alone predict the workload?", and the
honest answer is "not better than the weekday average". Linear regression is
127 orders better than the weekday baseline, but the folds vary by about
13,000–15,000, so the difference is noise. Without a baseline I would have
reported an MAE of 60,222 and it might have looked like a result. The
baseline shows that the model adds nothing beyond "Mondays are busy".

**Why are your R² values negative? Isn't R² between 0 and 1?**
Only on the training data. On unseen data R² compares the model with the
average of the *test* days, which the model does not know. If the model is
worse than that average, R² is below zero. Here even the weekday baseline is
−0.018, which says the calendar explains almost none of the day-to-day
variation.

**Why does the deeper decision tree get worse?**
A deeper tree makes more splits and ends up with leaves of only a few days.
It then learns the noise of those few days instead of a real pattern
(overfitting). With 48 training days per fold this happens fast: depth 2 has
an MAE of 62,785, depth 4 has 67,709 and a much bigger spread (±16,223).

---

## Phase 4: Analysis and final model (29 Nov 2026)

### What was built

- `cv_predictions()` in `src/evaluate.py`: gives every day a prediction from
  a model that never saw that day. In each of the 10 repeats each day is in
  the test part once, so it gets 10 out-of-fold predictions; we use their
  average.
- `src/analysis.py` (`python -m src.analysis`):
  - fold-by-fold (paired) comparisons between models
  - a per-day error table (`reports/day_errors.csv`) and the 10 biggest
    misses (`reports/biggest_errors.csv`)
  - four figures:
    - `06_predicted_vs_actual.png`
    - `07_error_per_weekday.png`
    - `08_decision_tree.png`
    - `09_feature_importances.png`
- `src/train.py` (`python -m src.train`): trains the final models on all 60
  days and saves them to `models/`.
  - `honest_model.joblib` + `.json`: the weekday average, the app's default
  - `what_if_model.joblib` + `.json`: linear regression with the sector
    orders, for the optional scenario
  - Each JSON file lists the features, the model type, the cross-validated
    MAE (mean and std), RMSE, R², the number of training rows, the training
    date and the reason for the choice. `load_model()` reads both back.
- `tests/test_train.py` (9 tests), plus one new test in `test_models.py`.

### Real results

**1. Does any honest model beat the weekday baseline?**

No. All models were scored on the same 50 splits, so we can compare them
fold by fold (MAE of model minus MAE of weekday baseline; negative = model
is better):

| Model (honest) | Mean difference | Std of difference | Folds where model is better |
|---|---|---|---|
| linear regression | −127 | 7,015 | 26 / 50 |
| decision tree (depth 2) | +2,436 | 8,964 | 20 / 50 |
| random forest | +3,229 | 8,557 | 18 / 50 |
| *mean baseline* | +6,212 | 8,368 | 12 / 50 |

Linear regression is 127 orders better on average, but the fold-to-fold
variation of that difference is 7,015, and it wins only 26 of 50 folds: a
coin flip. The trees and the forest are worse than the baseline. The weekday
baseline does beat the plain mean (better in 38 of 50 folds), so the weekday
is the one calendar feature that carries real information.

**2. How much do the sector columns help (what-if)?**

A lot, if the planner knew them. What-if linear regression vs honest
linear regression: **33,204 orders lower MAE**, better in **50 of 50** folds
(60,222 → 27,018, R² from −0.085 to 0.742). The random forest importances
show where this comes from: `banking_2` 0.69 and `banking_1` 0.17; the
calendar columns drop to 0.04 and 0.02. The what-if linear regression also
beats the what-if random forest by 11,229 orders (better in 44/50 folds),
so it is the what-if model.

**3. Which days have the biggest errors, and is there a pattern?**

The 10 biggest misses of the honest model (out-of-fold predictions):

| Day | Block | Week | Weekday | Actual | Predicted | Error | What-if error |
|---|---|---|---|---|---|---|---|
| 33 | 2 | 4 | Tue | 616,453 | 276,990 | +339,463 | +944 |
| 1 | 1 | 1 | Wed | 539,577 | 256,809 | +282,768 | +132,287 |
| 40 | 3 | 1 | Fri | 416,830 | 252,750 | +164,080 | +19,570 |
| 37 | 2 | 5 | Mon | 530,944 | 372,271 | +158,673 | +4,951 |
| 3 | 1 | 1 | Fri | 129,412 | 273,602 | −144,190 | −16,042 |
| 49 | 3 | 3 | Thu | 402,607 | 262,514 | +140,093 | +156,174 |
| 29 | 2 | 3 | Mon | 490,790 | 379,120 | +111,670 | +2,865 |
| 53 | 3 | 4 | Wed | 188,601 | 292,751 | −104,150 | −9,349 |
| 5 | 1 | 2 | Tue | 210,517 | 313,745 | −103,228 | +36,420 |
| 56 | 3 | 5 | Mon | 316,849 | 401,193 | −84,344 | −27,827 |

(Error = actual − predicted; positive means the day was busier than
predicted.)

Patterns:

- **The biggest misses are sudden busy days.** The four largest errors are
  all under-predictions of spike days (616k, 540k, 417k, 531k). A calendar
  model can only predict "a normal Tuesday", so it cannot see a spike
  coming. These 10 days (one sixth of the data) cause **46%** of all the
  absolute error.
- **Week 1 is the most unpredictable.** MAE by week of the month: week 1
  98,032; week 2 46,101; week 3 48,644; week 4 67,919; week 5 51,242. Both
  the busiest-but-one day (day 1, 539,577) and the quietest day (day 3,
  129,412) are in week 1, only two days apart.
- **No weekday is clearly worse.** MAE per weekday ranges from 49,634
  (Thursday) to 67,169 (Tuesday), and the average error (bias) per weekday
  is close to 0 (between −1,723 and +2,207). The model is not
  systematically wrong on any weekday; it is just noisy on all of them.
- **The months differ.** Block 2 has a bias of +29,683 (busier than the
  model expects) and blocks 1 and 3 have −17,455 and −12,115. A level that
  shifts from month to month is something a calendar model cannot know.
- **The what-if model fixes most spikes** (day 33: error +944 instead of
  +339,463) but not all: day 1 (+132,287) and day 49 (+156,174) stay large
  even with the sector orders.

Note: the MAE of the averaged out-of-fold predictions (honest 59,480,
what-if 25,587) is slightly lower than the fold average in `results.csv`
(60,349 and 27,018), because averaging 10 predictions per day smooths them
a little. The fold average is the number we report as the model's score.

**What the figures show**

- `06_predicted_vs_actual.png`: the honest predictions form a flat band
  around 250k–400k whatever the actual value was; the what-if predictions
  lie close to the diagonal.
- `08_decision_tree.png`: the first split is `day_of_week <= 2`, i.e.
  "Monday or not" (Mondays 390,215 vs other days 280,817). The second
  splits use week of the month, but Phase 3 showed these extra splits make
  the tree worse on unseen days.
- `09_feature_importances.png`: the honest forest gives `week_of_month`
  0.33 importance, even though it does not help on unseen days.
  Importance measures how much a column was used to fit the training data,
  not whether it improves predictions.

**The final model (for now): the weekday average.**

Rule: prefer the simplest model that performs about as well as the best.

- Linear regression has the lowest MAE (60,222), but only by 127 orders,
  and only 26 of 50 folds favour it.
- The weekday average is better on RMSE (81,690 vs 84,323), R² (−0.018 vs
  −0.085) and spread (±12,908 vs ±14,704).
- It is the easiest model to explain: "the average of past Mondays".
- It is a real model: linear regression with only the weekday one-hot
  columns learns exactly these five averages (a test checks this). So the
  final model can also be described as "linear regression on the weekday,
  without week of the month, because week of the month only added noise".

Trained on all 60 days, it predicts: Monday 390,215, Tuesday 303,932,
Wednesday 281,928, Thursday 273,968, Friday 263,348. Cross-validated MAE
**60,349 ± 12,908**, which is about **20% of an average day** (300,873).

What-if model: linear regression with calendar + sector orders, CV MAE
**27,018 ± 8,126**.

Phase 5 may change this choice (Ridge, lag features, time-ordered
evaluation).

### Limitations

- **Only 60 days.** Each test fold has 12 days, so every score moves by
  ±13,000–15,000 between folds. Small differences between models cannot be
  trusted.
- **One company, in Brazil.** Nothing says these patterns hold for another
  company or country, or for our own night routes.
- **About three months, no seasons or holidays.** The data covers about three
  months. It cannot show a Christmas peak or a summer dip. Two working days
  are missing in block 2 (maybe holidays), but the data does not say.
- **Weekdays only.** No weekend data, so the model cannot say anything about
  Saturday or Sunday.
- **Wide error margin.** The honest model is off by about 60,000 orders on a
  typical day of 300,000 (20%), and by 100,000–340,000 on spike days. It
  tells a planner "Mondays are busier", not "tomorrow will be a spike".
- **The what-if numbers are a scenario, not a forecast.** We do not know
  whether sector orders are known before the day starts. If they are not,
  the what-if model cannot be used for real planning.

### Questions the teacher might ask

**Why is your final model just an average? Isn't that the baseline?**
Yes, and that is the result. No model beat it: linear regression was 127
orders better on average but won only 26 of 50 folds, and the trees and the
forest were worse. I chose the simplest model that performs as well. It is
also a linear regression on the weekday one-hot columns; a test shows both
give the same predictions. Using a more complex model that is not better
would only look impressive.

**How do you know the 127-order difference is not real?**
All models were scored on the same 50 splits, so I compared them fold by
fold. The difference changes by ±7,015 from fold to fold and linear
regression wins only 26 of 50 folds, about half. A real improvement would
win almost every fold, like the what-if model does (50 of 50).

**Where does your model go wrong?**
On sudden busy days. The biggest error is day 33, a Tuesday with 616,453
orders, predicted as 276,990. The 10 worst days cause 46% of all the error.
Week 1 of the month is the hardest (MAE 98,032). The model has no
information that could warn about a spike, only the weekday.

---

## Phase 5: Going deeper (2 Dec 2026)

Answers the teacher's three questions: is the model reliable, are the
assumptions met, are there better techniques?

### What was built

- `src/deeper.py` (`python -m src.deeper`): learning curves, fold spread,
  residual checks, tree depth curve, Ridge, lag features and time-ordered
  evaluation. It adds the Phase 5 rows to `reports/results.csv` and
  `reports/fold_scores.csv`.
- `notebooks/02_going_deeper.ipynb`: runs the code and explains every result,
  with a written conclusion for each part.
- New building blocks:
  - `add_lag_features()` in `src/data.py`: `yesterday_orders` (shift by one
    row) and `last_3_days_avg`
  - new feature sets `lag` and `lag_3`
  - `SameAsTodayBaseline` ("tomorrow = today") and `ridge(alpha)` in
    `src/models.py`
  - `time_splitter()` (`TimeSeriesSplit`, 5 folds) in `src/evaluate.py`
- `reports/results.csv` now has the columns `phase`, `evaluation`
  (`k-fold` or `time-ordered`), `rows` and `folds`.
- Six figures, `10_learning_curves.png` to `15_kfold_vs_time_ordered.png`.
- `tests/test_deeper.py` (9 tests). They check that:
  - the lag on row N is the total of row N-1, never row N
  - every time-ordered split trains only on earlier rows
  - the "same as today" baseline is correct on a hand-made example

### Real results

**Part A: Is the model reliable?**

- **Learning curve (weekday average).** Validation MAE at 20 / 30 / 40 / 50
  training days: 67,835 / 62,717 / 60,947 / 60,592. Training MAE:
  50,126 / 52,660 / 53,730 / 54,002.
  - The curve has flattened: only 355 orders better from 40 to 50 days.
  - Training and validation error are close, so the model does not overfit.
  - More days of the same calendar data would not help much.
  - Honest linear regression starts worse (78,531 at 20 days) and only just
    catches up (61,175).
  - The what-if model is still improving (29,236 → 26,176), so more data
    would help it.
- **Stability.** The weekday average's MAE across the 50 folds ranges from
  **31,408 to 83,309** (middle half 51,507–67,913). One train/test split
  could have reported almost any number in that range.
- **In planner terms.** MAE 60,349 on an average day of 300,873 orders is
  **20%**.
  - The median miss is 43,215: half of the days are off by less than that.
  - 70% of days are within ±60,349 and 63% within ±20%.
  - The worst day was off by 339,463.

Conclusion A: **stable but not precise.** It is reliable for "Mondays are
busier", not for predicting a specific spike day.

**Part B: Are the assumptions met?** (linear regression, out-of-fold
residuals)

| Check | Honest | What-if | Verdict |
|---|---|---|---|
| Funnel: corr(\|residual\|, predicted) | 0.069 | 0.025 | No funnel |
| Curve in residuals vs predicted | none seen | none seen | No sign of non-linearity (weak check for honest: few distinct predictions) |
| Skewness (normal = 0) | 1.740 | 1.307 | **Not normal**: long right tail |
| Excess kurtosis (normal = 0) | 5.213 | 5.765 | **Not normal**: a few extreme misses |
| Lag-1 autocorrelation of residuals | 0.225 | −0.109 | Weak runs (honest), borderline vs the rough ±2/√60 = ±0.26 limit |

- **Normality is not met because of spike days.** So the app's error range
  uses the cross-validated MAE, not "±1.96 × std". This is also why RMSE
  (81,690) is much bigger than MAE (60,349).
- **Errors come in weak runs.** Block 2 is mostly above zero, and days 50–56
  are all below. Those are the month-level shifts found in Phase 4.
- **Why it matters.** k-fold puts days after the test day into training. If
  neighbouring days are related, the model learns the week's level from
  days a planner would not have yet, so k-fold can be too optimistic.
- **Decision tree, max_depth 1 to 6:**
  - training MAE falls (54,531 → 37,648)
  - validation MAE rises (59,133 → 72,496)
  - the gap grows from 4,602 to 34,848, which is overfitting

  The best tree is depth 1, "is it Monday?". It is 1,216 better than the
  weekday average, but the spread is ±6,200 and it wins only 28 of 50
  folds, so the difference is noise.

**Part C: Are there better techniques?** (the same 57 days for every model;
the first 3 days are dropped because they have no 3-day history)

| Model | k-fold (50 folds) | Time-ordered (5 folds) | Change |
|---|---|---|---|
| **weekday average** | 55,461 | **57,284** | +1,823 |
| same as today (new baseline) | 81,664 | 86,237 | +4,573 |
| mean baseline | 61,248 | 64,624 | +3,376 |
| linear regression (honest) | 54,009 | 60,277 | +6,268 |
| ridge α=10 (honest) | 52,340 | 64,019 | +11,679 |
| linear regression + yesterday | 52,838 | 70,840 | +18,002 |
| linear regression + yesterday + 3-day avg | 54,005 | 67,887 | +13,882 |
| random forest (honest) | 54,054 | 60,390 | +6,336 |
| linear regression (what-if) | 25,183 | 28,835 | +3,652 |

- **Ridge** (α = 0.1, 1, 10, 100):
  - k-fold: α=10 is 1,669 better than plain linear regression, but it wins
    only 27/50 folds (±7,641), which is noise.
  - Time-ordered: Ridge is worse than plain linear regression.
  - α=100 underfits (honest 58,356; what-if 44,691).
  - Shrinking can help on small data by calming coefficients that rest on
    few days, but here there was little to gain.
- **Lag features:**
  - Today's total correlates only **0.099** with yesterday's and 0.089
    with the 3-day average.
  - "Same as today" is the worst model in the project.
  - The yesterday model looks best in k-fold (52,838) but collapses
    time-ordered (70,840; worse than the weekday average in 3 of 5 folds).
- **k-fold vs time-ordered:**
  - Every model gets worse when it can only learn from the past.
  - The simplest model loses least (+1,823) and flexible or lag models lose
    most (+13,000 to +22,000), so k-fold flattered them.
  - Part of the gap is also fewer training days in the early time-ordered
    folds (the first trains on only 12 days).
  - With 5 folds, time-ordered scores are noisy. The weekday folds were
    35,359 / 77,993 / 65,420 / 54,287 / 53,360.

**Decision: keep the weekday average.**
- Under time-ordered evaluation, which is closest to real use, it is the
  best honest model (57,284).
- Under k-fold some models are about 1,500–3,100 orders better. They win
  only 31–33 of 50 folds, with a spread of about ±10,000.
- Nothing is better by more than the spread between folds.
- No retraining is needed, and the app does not need a "yesterday's orders"
  input.

### Questions the teacher might ask

**Is your model reliable?**
It is stable but not precise. It does not overfit: at 50 training days, training
error is 54,002 and validation error is 60,592, and the learning curve is flat.
So more of the same data would not help much. But one test score can vary from
31,408 to 83,309, so I always report the mean over 50 folds. The typical error is
about 60,000 orders on a 300,000-order day (20%).

**Did you check the assumptions?**
Yes, on out-of-fold residuals of the linear regression.
- No funnel and no curve.
- The errors are not normal: skewness 1.74, because of a few spike days. So my
  error range comes from the cross-validated MAE, not from a normal formula.
- Errors show weak runs (lag-1 correlation 0.225). That warned me that
  k-fold may be optimistic, so I re-tested with time-ordered splits.
- For the tree, I showed that validation error rises from depth 1 to depth 6
  while training error falls. That is overfitting.

**Did you try anything better?**
Yes, three things:
- Ridge regression did not help beyond the noise.
- Yesterday's orders carry almost no information (correlation 0.099), and
  "tomorrow = today" was the worst model of all.
- Testing every model on the future instead of shuffled folds showed that the
  models that looked slightly better in k-fold were worse in real use. The
  weekday average was the best honest model there, so I kept it.

---

## Phase 6: Streamlit app (2 Dec 2026)

### What was built

- `src/predict.py`: all the logic the app needs, without Streamlit, so it
  can be tested:
  - `load_models()` loads the two saved models (no retraining)
  - `make_input()` checks the input: week 1–5, day 2–6, sector orders
    not negative
  - `predict_orders()` returns one number, never below 0
  - `error_range()`: prediction ± cross-validated MAE, never below 0
  - `label_thresholds()` and `day_label()` give the quiet / normal / busy
    label
  - `sector_warnings()` warns when a what-if value is outside the 60 days
  - `history_table()` and `comparison_table()` feed the chart and the table
- `app/app.py`: one page.
  - Inputs: week of the month and weekday. Optionally, a what-if checkbox
    (off by default) with four sector inputs and a yellow "scenario only"
    warning.
  - Outputs:
    - the predicted total
    - the typical range
    - the quiet / normal / busy label, with its thresholds
    - a line chart of actual vs out-of-fold predicted orders for the 60 past
      days
    - the comparison table (this model vs the baselines)
    - an "About this model" section with the data source, model, leakage
      and limitations
  - Models and data are loaded once (`st.cache_resource` /
    `st.cache_data`).
- `tests/test_predict.py` (69 tests), including three Streamlit `AppTest`
  tests that run the real page.

### Real results

**Labels.** The thresholds are the lower and upper thirds of the 60
historical totals:
- quiet below **247,949**
- busy above **311,536**
- normal in between

They split the history into 20 / 20 / 20 days. A value exactly on a
boundary counts as normal.

**What the app shows (honest model, any week):**

| Day | Prediction | Typical range (± 60,349) | Label |
|---|---|---|---|
| Monday | 390,215 | 329,866 – 450,564 | busy |
| Tuesday | 303,932 | 243,582 – 364,281 | normal |
| Wednesday | 281,928 | 221,579 – 342,277 | normal |
| Thursday | 273,968 | 213,619 – 334,318 | normal |
| Friday | 263,348 | 202,998 – 323,697 | normal |

- The honest model can never say *quiet*, because even Friday's average is
  above 247,949. The app says this in "About this model".
- The week of the month does not change the forecast, and the app says
  that under the prediction.

**What-if mode** starts at the median of each sector column (traffic 44,312;
banking 1: 32,528; banking 2: 67,181; banking 3: 18,012). With those values
the forecasts are 257,195–292,319, all normal. A value outside the
historical range (for example banking 2 = 1,000,000) shows a warning
instead of crashing. Negative values cannot be entered.

**Checks:**
- `pytest`: **123 passed, 0 failed** (69 new).
- `streamlit run app/app.py`: started, and the health check returned `ok`.
- The `AppTest` tests confirm that:
  - the page loads with no exception (Monday, week 1: 390,215)
  - all five weekdays run (Monday busy, the rest normal)
  - what-if mode works, including the out-of-range warning

### Questions the teacher might ask

**Why is the prediction logic in `src/predict.py` and not in the app?**
So it can be tested without starting a web page. The tests check every
week × weekday combination (25 for each model), the label boundaries and
wrong inputs. `app.py` only builds the page. Then a few `AppTest` tests check
that the page itself runs.

**Where does the "typical range" come from?**
It is the prediction ± the cross-validated MAE (60,349 for the honest
model). I did not use a normal-distribution interval (± 1.96 × std),
because Phase 5 showed that the errors are not normal: a few spike days
make the tail long. The MAE is the real average miss on unseen days.

**Why does Tuesday to Friday always say "normal"?**
Because the model predicts the weekday average. Only Monday's average
(390,215) is above the busy threshold (311,536). No weekday average is
below the quiet threshold (247,949). This is honest: the calendar alone
cannot tell a quiet Thursday from a busy one. A planner gets "Mondays are
busy", plus a wide range that shows how uncertain the rest is.

## Phase 7: Testing and evidence (2 Dec 2026)

### What was done

- Ran the full test suite and tested the app by hand (13 cases: every
  weekday, the what-if mode, very large, zero and negative inputs).
- Wrote `docs/testing.md`: what the automated tests check and why, the
  manual cases and results, the results table, the Phase 5 findings, and
  the limitations and improvements.
- Fresh-install check on my own laptop: cloned the repo into an empty
  folder, made a new virtual environment, installed `requirements.txt`, ran
  the tests and started the app. The output is in
  `docs/fresh_install_log.txt`.

### Real results

- `pytest`: **123 passed, 0 failed** (32.4 s on the fresh install).
- App health check on the fresh install: `ok`.
- Manual tests: 13 / 13 behaved as expected, with three findings:
  - **F1:** the what-if model extrapolates. Banking 2 = 1,000,000 gives
    1,517,116 orders. The app shows a warning.
  - **F2:** the honest model never says "quiet". Even Friday's average
    (263,348) is above the quiet line (247,949).
  - **F3:** the week of the month does not change the honest forecast.

### Questions the teacher might ask

**How do you know your project works on another computer?**
I did a fresh install: a clean clone, a new virtual environment and only
`requirements.txt`. All 123 tests passed and the app started. The versions
are pinned, so the same packages get installed every time.

**What is the most important test?**
The leakage tests. One checks that the honest and what-if feature sets
never contain the breakdown columns. Another checks that the leaky model
gets almost zero error, which proves why those columns are banned. If a
leaky column slipped in, the results would look perfect but be useless.

**Did testing find any problems?**
Yes. The what-if model is a straight line, so huge inputs give huge
forecasts (1,000,000 in banking 2 gives about 1.5 million orders). I did
not hide it: the app warns when an input is outside the historical range.
A fix would be to limit the inputs to the range seen in the data.
