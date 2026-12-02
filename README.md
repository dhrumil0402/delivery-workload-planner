# Delivery Workload Planner

Predicts the total number of orders a logistics company will receive on a
given working day, so a planner can see in advance whether the day will be
quiet, normal or busy.

Final individual project for the course *AI Applications* (Xamk).
This README is filled in phase by phase; installation and results come later.

## How to run

```
python -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                           # all tests
streamlit run app/app.py         # the app (uses the saved models in models/)
```

To rebuild everything from the raw data:
`python -m src.data`, `python -m src.evaluate`, `python -m src.analysis`,
`python -m src.deeper`, `python -m src.train`.

The app predicts the total orders for a chosen weekday and week of the
month, shows a typical range (± the cross-validated MAE), a quiet / normal /
busy label (lower and upper thirds of the 60 historical days), the past 60
days as a chart, and this model next to the baselines. An optional,
clearly labelled what-if mode adds the four sector order columns.

## Data

**Daily Demand Forecasting Orders**, UCI Machine Learning Repository (id 409).
<https://archive.ics.uci.edu/dataset/409/daily+demand+forecasting+orders>

- 60 working days from a Brazilian logistics company, 13 columns, no missing values.
- The file uses `;` between columns and `.` as a **thousands separator**
  (`316.307` means 316,307). Every number with a dot has exactly three digits
  after it, and only this reading makes the order columns add up exactly to
  the total. All values are whole numbers.
- The rows are in time order and form three blocks (most likely three months).
  Two working days are missing inside the second block (Friday of week 3 and
  Monday of week 4), so the days are **not perfectly consecutive**.

### Data dictionary

| Short name | Original header | Meaning | Known when planning? |
|---|---|---|---|
| `week_of_month` | Week of the month | Week of the month, 1–5 | **Yes** (calendar) |
| `day_of_week` | Day of the week (Monday to Friday) | 2 = Mon, 3 = Tue, 4 = Wed, 5 = Thu, 6 = Fri (Brazilian convention: Sunday = 1) | **Yes** (calendar) |
| `non_urgent` | Non-urgent order | Orders that day marked non-urgent | **No**, part of the total |
| `urgent` | Urgent order | Orders that day marked urgent | **No**, part of the total |
| `type_a` | Order type A | Orders of type A | **No**, part of the total |
| `type_b` | Order type B | Orders of type B | **No**, part of the total |
| `type_c` | Order type C | Orders of type C | **No**, part of the total |
| `fiscal_sector` | Fiscal sector orders | Orders from the fiscal sector | **No**, part of the total (found in Phase 1, see below) |
| `traffic_controller` | Orders from the traffic controller sector | Orders from the traffic controller sector | Unclear, "what-if" only |
| `banking_1` | Banking orders (1) | Banking orders, group 1 | Unclear, "what-if" only |
| `banking_2` | Banking orders (2) | Banking orders, group 2 | Unclear, "what-if" only |
| `banking_3` | Banking orders (3) | Banking orders, group 3 | Unclear, "what-if" only |
| `total_orders` | Target (Total orders) | Total orders that day | **Target** (what we predict) |

### Why six columns can never be model features (data leakage)

Checked on all 60 days (`notebooks/01_explore_data.ipynb`, section 5):

| Sum | Largest difference from `total_orders` |
|---|---|
| `type_a + type_b + type_c` | **0** (exact on all 60 days) |
| `non_urgent + urgent + fiscal_sector` | **0** (exact on all 60 days) |
| `non_urgent + urgent` | 169,275 (exact only on the 13 days where `fiscal_sector` is 0) |

These columns are pieces of the total. They are only known after the day is
over, so a model that uses them just adds them up. It looks perfect but is
useless for planning. The project plan expected five such columns; the data
shows that `fiscal_sector` is a sixth.

### Cleaned data and feature sets

`python -m src.data` reads the raw file, renames the columns to the short
names above and saves `data/processed/daily_orders_clean.csv` (60 rows,
13 whole-number columns). `src/data.py` defines three feature sets:

| Set | Columns | Use |
|---|---|---|
| `honest` | `week_of_month`, `day_of_week` | Main model and the app |
| `what_if` | calendar + `traffic_controller`, `banking_1`, `banking_2`, `banking_3` | Optional scenario only |
| `leaky` | every column except the target | Leakage demonstration only |

Weekday and week of the month are one-hot encoded, because they are labels
and not quantities.

## Final model (Phase 4)

- **Default (honest):** the weekday average, trained on all 60 days.
  Cross-validated MAE 60,349 ± 12,908 orders, about 20% of an average day.
  No calendar model beat it (linear regression was 127 orders better on
  MAE but won only 26 of 50 folds).
- **What-if scenario:** linear regression with calendar + sector orders,
  MAE 27,018 ± 8,126. Only valid if the sector orders are known in advance.

`python -m src.evaluate` (model comparison), `python -m src.analysis`
(error analysis and figures), `python -m src.train` (saves the models to
`models/`).

## Going deeper (Phase 5)

`notebooks/02_going_deeper.ipynb` answers the teacher's three questions
(`python -m src.deeper` reproduces the numbers and figures):

- **Reliable?** Stable but not precise: the learning curve is flat by 40–50
  days, but one fold's MAE ranges from 31,408 to 83,309, so only the mean of
  50 folds is reported.
- **Assumptions?** No funnel or curve in the residuals; residuals are not
  normal (spike days) and show weak runs over time (lag-1 correlation 0.225).
- **Better techniques?** Ridge, lag features (yesterday's orders) and a
  "same as today" baseline were tried and evaluated with both k-fold and
  time-ordered splits (`TimeSeriesSplit`). Nothing beat the weekday average
  by more than the spread; under time-ordered evaluation it is the best
  honest model (MAE 57,284 on the same 57 days). The final model is unchanged.

## Limitations

- Only 60 working days (about three months) from one Brazilian company.
- No seasons, holidays or weekends in the data.
- Wide error margin: about ±60,000 orders on a typical day of 300,000, and
  much larger misses on sudden busy days.
- It is unclear whether the sector orders are known before the day, so the
  what-if model is a scenario, not a forecast.
