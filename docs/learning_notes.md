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
