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
