# Testing and evidence

Delivery Workload Planner, Phase 7 (2 Dec 2026).

This file records what was tested, how, and what happened. All numbers come
from the code in this repository. Nothing has been rounded to look better.

## 1. Summary

| Check | Result |
|---|---|
| Automated tests (`pytest`) | **123 passed, 0 failed** |
| Manual test cases on the app | **13 / 13 behaved as expected** (3 findings recorded, see 3.2) |
| Fresh install (new venv, clean clone, `pip install -r requirements.txt`) | **Passed**: 123 tests passed, app health check `ok` (2 Dec 2026) |
| App starts with `streamlit run app/app.py` | Yes, health check returned `ok` |
| Order-breakdown columns used by the app's models | **None** (checked by tests) |

## 2. Automated tests

Run with `pytest` from the project root.

| File | Tests | What it checks | Why |
|---|---|---|---|
| `test_setup.py` | 2 | The raw CSV exists and loads with 60 rows × 13 columns | Every later step depends on the file being there and read with `;` |
| `test_data.py` | 17 | After cleaning: 60 × 13, exact column names, no missing values, whole numbers. `316.307` is read as 316,307. Weekday codes 2–6. Both breakdown sums equal the target. The honest, what-if and lag sets contain no breakdown column and not the target. One-hot gives the same 8 columns for one day as for 60 days. The saved processed file equals `clean()` | Wrong reading of the thousands separator or a leaky column would silently ruin every result |
| `test_evaluate.py` | 8 | MAE, RMSE and R² on a tiny example worked out by hand. 50 folds. Identical results when run twice. All models get the same folds | The metrics are the basis of every claim; a fixed seed makes results repeatable |
| `test_models.py` | 9 | Mean and weekday baselines on hand examples, including a weekday unseen in training. The leaky linear model has MAE < 1 order and R² > 0.9999 (proves the leak). The honest model is far from perfect. Every model fits and predicts on both feature sets. The weekday average = linear regression on the weekday only | Baselines are the reference point; the leak test shows *why* those columns are banned |
| `test_train.py` | 9 | Both saved models exist, load, return one positive number, never use a leaky column. The metadata is complete. Monday > Friday | The app relies on these files and never retrains |
| `test_deeper.py` | 9 | Lag on row N = total of row N-1, never row N. The 3-day average uses only past rows. Every `TimeSeriesSplit` trains only on earlier rows. The "same as today" baseline on a hand example. Lag sets contain no leaky column | A lag shifted the wrong way, or a split that sees the future, would be hidden leakage |
| `test_predict.py` | 69 | Honest and what-if predictions for **all 25** week × weekday combinations. Invalid weeks/days and negative sector orders are rejected. Predictions are never negative. Labels at the boundaries (just below, on, just above). Thresholds split history 20 / 20 / 20. Error range never below 0. Out-of-range warning. Comparison table. **Three `AppTest` tests that run the real `app/app.py`**: it starts, all five weekdays work, what-if mode works | The prediction logic lives outside Streamlit so it can be tested; `AppTest` confirms the page itself runs |

## 3. Manual test cases (the app)

### 3.1 Cases and results

The cases were run on the real `app/app.py` with Streamlit's test runner
(`streamlit.testing.v1.AppTest`). The runner executes the page script
exactly as the browser would and reads back what is shown. The last column
is for the final check by hand in the browser before the showcase.

| # | Input | Expected | What the app showed | Pass | Checked in browser |
|---|---|---|---|---|---|
| M1 | Start page | Honest model, what-if off, chart, table, "About" section | What-if off; metric, chart, table and expander present; no error | ✅ | ☐ |
| M2 | Monday, week 1 | Busy | 390,215, range 329,866–450,564, 🔴 Busy | ✅ | ☐ |
| M3 | Tuesday, week 1 | Normal | 303,932, range 243,582–364,281, 🟡 Normal | ✅ | ☐ |
| M4 | Wednesday, week 1 | Normal | 281,928, range 221,579–342,277, 🟡 Normal | ✅ | ☐ |
| M5 | Thursday, week 1 | Normal | 273,968, range 213,619–334,318, 🟡 Normal | ✅ | ☐ |
| M6 | Friday, week 1 | Normal | 263,348, range 202,998–323,697, 🟡 Normal | ✅ | ☐ |
| M7 | Wednesday, weeks 1, 3 and 5 | Same forecast (model ignores the week; the app says so) | 281,928 in all three | ✅ | ☐ |
| M8 | What-if on, default (median) sector values, Monday | Yellow "scenario only" warning, 4 inputs, smaller range | 292,318, range 265,300–319,336 (± 27,018), 🟡 Normal; warning shown; 4 inputs with minimum 0 | ✅ | ☐ |
| M9 | What-if, banking 2 = 180,000 (inside the data, max 188,411) | Higher forecast | 440,450, 🔴 Busy; no range warning | ✅ | ☐ |
| M10 | What-if, banking 2 = 1,000,000 (5× the largest value seen) | No crash, warning | 1,517,116, 🔴 Busy, plus the warning "banking_2 = 1,000,000 is outside the historical range 16,411–188,411; the prediction is a guess." | ✅ (see finding F1) | ☐ |
| M11 | What-if, all four sector values = 0 | No crash, warnings | 105,941, 🟢 Quiet; four out-of-range warnings | ✅ | ☐ |
| M12 | What-if, banking 1 = −500 | Refused | Not accepted: the field went back to its default (32,527) and the forecast was computed without it | ✅ | ☐ |
| M13 | What-if switched off again | Back to the honest forecast | 390,215, 🔴 Busy | ✅ | ☐ |

### 3.2 Findings from manual testing

- **F1. The what-if model extrapolates without limit.** A linear model
  continues its straight line far outside the data. Banking 2 = 1,000,000
  gives 1,517,116 orders, which is more than double the busiest day ever
  seen (616,453). The app shows a warning, so this is handled. But the
  number itself means nothing, and this should be said at the showcase.
- **F2. The honest model can never say "quiet".** Quiet means below
  247,949, but even Friday's average (263,348) is above that. Only Monday
  is ever "busy". This is not a bug. It is what the data supports, and the
  "About this model" section says so.
- **F3. The week of the month does not change the honest forecast** (M7).
  This is expected: the final model uses only the weekday. The app explains
  it under the prediction.
- Minor: the what-if default inputs are whole numbers, so the medians
  32,527.5 and 18,011.5 are cut to 32,527 and 18,011. This changes the
  forecast by 1 order (292,318 instead of 292,319). No action needed.

## 4. Fresh-install check

Done on 2 December 2026 on the student's Windows laptop, in a new folder
and a new virtual environment, so nothing from the working copy was reused.
The full output is saved in `docs/fresh_install_log.txt`.

Steps:

1. `git clone` of the repository into an empty temporary folder
   (`%TEMP%\dwp_fresh`).
2. `python -m venv .venv` with Python 3.13.7.
3. `pip install -r requirements.txt` (the pinned versions).
4. `pytest`.
5. `streamlit run app/app.py` in headless mode, then a request to the app's
   health address (`/_stcore/health`), then the app was stopped.

| Step | Result |
|---|---|
| Clone | OK |
| Install from `requirements.txt` | OK, no errors (only pip's notice that a newer pip exists) |
| `pytest` | **123 passed in 32.4 s**, exit code 0 |
| App start | Health check returned **`ok`** |

PowerShell prints git's and pip's normal progress messages in red as
"NativeCommandError". These are not errors: the clone finished ("done.")
and every later step worked.

This shows that the project runs from a clean install using only the files
in the repository and `requirements.txt`.

## 5. Model results and what they mean

Full table: `reports/results.csv` (one row per model, feature set and
evaluation method).

**Phase 3: repeated 5-fold cross-validation, all 60 days** (MAE, mean ± std
over 50 folds; an average day has 300,873 orders)

| Model | Honest (calendar) | What-if (+ sector orders) |
|---|---|---|
| Mean baseline | 66,562 ± 15,045 | – |
| **Weekday baseline (final model)** | **60,349 ± 12,908** | – |
| Linear regression | 60,222 ± 14,704 | **27,018 ± 8,126** (final what-if model) |
| Decision tree depth 2 / 3 / 4 | 62,785 / 63,825 / 67,709 | 49,753 / 49,757 / 48,471 |
| Random forest | 63,579 ± 15,261 | 38,247 ± 10,010 |
| Linear regression, **leaky** columns | MAE 0.00000017, R² 1.000 (leakage demo only) | |

**Phase 5: the same 57 days, k-fold vs time-ordered** (`TimeSeriesSplit`, 5 folds)

| Model | k-fold | Time-ordered |
|---|---|---|
| **Weekday average** | 55,461 | **57,284** |
| Same as today (yesterday's total) | 81,664 | 86,237 |
| Linear regression (honest) | 54,009 | 60,277 |
| Ridge α = 10 (honest) | 52,340 | 64,019 |
| Linear regression + yesterday's orders | 52,838 | 70,840 |
| Linear regression (what-if) | 25,183 | 28,835 |

**What it means**

- No honest model beats the weekday average by more than the variation
  between folds. Linear regression is 127 orders better in Phase 3 but wins
  only 26 of 50 folds. When models are tested on future days, the weekday
  average is the best honest model.
- So the final model is the simplest one: the weekday average. It is off
  by about 60,000 orders (20%) on a typical day.
- If the sector orders were known in advance, the error would fall to about
  27,000 (better in 50 of 50 folds). Whether they are known in advance is
  unclear, so this stays a what-if scenario.
- The leaky model is perfect because it just adds up the parts of the total.
  This is why six columns are never used.

## 6. Phase 5 findings (the teacher's three questions)

- **Is the model reliable?**
  - It is stable but not precise. The learning curve is flat (validation MAE
    60,947 at 40 days, 60,592 at 50), and training and validation error are
    close, so it does not overfit.
  - One 12-day test fold can score anywhere from 31,408 to 83,309, so only
    the mean over 50 folds is reported.
  - Half of the days are off by less than 43,215; the worst by 339,463.
- **Are the assumptions met?** (linear regression residuals)
  - No funnel (correlation 0.069) and no curve.
  - **Not normal** (skewness 1.74, excess kurtosis 5.2) because of a few
    spike days. So the app's range uses the cross-validated MAE, not a
    normal formula.
  - Weak runs over time (lag-1 correlation 0.225), so k-fold may be
    optimistic. This was confirmed: every model scored worse time-ordered.
  - Decision trees overfit from depth 2 (validation MAE 59,133 at depth 1 →
    72,496 at depth 6).
- **Better techniques?**
  - **Ridge:** no gain beyond the noise.
  - **Yesterday's orders:** correlate only 0.099 with today's, and "same as
    today" is the worst model.
  - **Lag models:** look good in k-fold but collapse on future days.
  - The final model was not changed.

## 7. Known limitations and what would improve the project

**Limitations**

- Only 60 working days (about three months) from one Brazilian company.
- No seasons, holidays or weekends. Two working days are missing in
  block 2, and the data does not say why.
- A wide error margin (about ±60,000 on 300,000). Spike days cannot be
  foreseen from the calendar (worst miss: 339,463).
- The honest model only says "Mondays are busy". It cannot label a day
  "quiet".
- The what-if inputs may not be known before the day, and the linear
  what-if model extrapolates without limit (F1).

**Improvements**

1. **More days of data**, ideally one or two years. This would show
   seasons and holidays, and give stable test scores. The learning curve
   shows that more days help the what-if model. For the calendar-only model,
   more *kinds* of information would help more than more rows.
2. **Holiday and event calendar** (public holidays, month start/end,
   paydays, campaigns). Week 1 had the biggest errors (MAE 98,032), which
   suggests month-start effects.
3. **More than one company or depot**, to check whether the patterns hold
   elsewhere, for example on our own night routes.
4. **Find out when the sector orders become known.** If they arrive in the
   morning, the what-if model (error about 27,000) could become the real
   forecast.
5. **Limit the what-if inputs** to the historical range, or switch to a
   model that cannot extrapolate wildly, to fix F1.
