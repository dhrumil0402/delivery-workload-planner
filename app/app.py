"""Delivery Workload Planner: one-page Streamlit app.

Run from the project root:  streamlit run app/app.py
All prediction logic lives in src/predict.py; this file only builds the page.
"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit starts in app/, so add the project root to find the src package.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import predict  # noqa: E402

st.set_page_config(page_title="Delivery Workload Planner", page_icon="🚚", layout="centered")


# Load once per session, not on every click. The models are never retrained here.
@st.cache_resource
def get_models():
    return predict.load_models()


@st.cache_data
def get_history():
    return predict.historical_data(), predict.history_table(), predict.comparison_table()


models = get_models()
history, past_days, comparison = get_history()
low, high = predict.label_thresholds(history["total_orders"])

st.title("🚚 Delivery Workload Planner")
st.write("Forecast of the **total number of orders** for one working day, so you can "
         "see in advance whether the day will be quiet, normal or busy.")

# ---------- inputs ----------
col_week, col_day = st.columns(2)
week = col_week.selectbox("Week of the month", [1, 2, 3, 4, 5], index=0)
day_names = dict(predict.weekday_options())
day = col_day.selectbox("Day of the week", list(day_names), format_func=day_names.get, index=0)

what_if = st.checkbox("What-if scenario: I already know today's sector orders", value=False)
sectors = None
if what_if:
    st.warning("**Scenario only.** It is not known whether these sector numbers are available "
               "before the day starts. Use this to explore *if* you knew them, not as a forecast.")
    defaults = predict.default_sectors(history)
    labels = {"traffic_controller": "Traffic controller sector", "banking_1": "Banking orders (1)",
              "banking_2": "Banking orders (2)", "banking_3": "Banking orders (3)"}
    cols = st.columns(2)
    sectors = {}
    for i, (column, label) in enumerate(labels.items()):
        sectors[column] = cols[i % 2].number_input(
            label, min_value=0, value=int(defaults[column]), step=1000, key=column)

# ---------- prediction ----------
key = "what_if" if what_if else "honest"
model, metadata = models[key]
prediction = predict.predict_orders(model, week, day, sectors)
range_low, range_high = predict.error_range(prediction, metadata["cv_mae_mean"])
label = predict.day_label(prediction, low, high)

st.divider()
st.subheader(f"{day_names[day]}, week {week}" + ("  ·  what-if scenario" if what_if else ""))
col_pred, col_label = st.columns(2)
col_pred.metric("Predicted total orders", f"{prediction:,.0f}")
icons = {"quiet": "🟢", "normal": "🟡", "busy": "🔴"}
col_label.metric("Expected workload", f"{icons[label]} {label.capitalize()}")

st.write(f"**Typical range:** {range_low:,.0f} to {range_high:,.0f} orders "
         f"(prediction ± {metadata['cv_mae_mean']:,.0f}, the model's average miss in cross-validation).")
st.caption(f"Quiet = below {low:,.0f}, busy = above {high:,.0f} orders: the lower and upper thirds "
           "of the 60 historical days.")
if not what_if:
    st.caption("This model uses only the weekday; the week of the month did not improve "
               "the error, so it does not change the forecast.")
if what_if:
    for message in predict.sector_warnings(sectors, history):
        st.warning(message)

# ---------- history chart ----------
st.divider()
st.subheader("How did this model do on the 60 past days?")
pred_column = "what_if_pred" if what_if else "honest_pred"
chart = past_days.rename(columns={"total_orders": "Actual", pred_column: "Predicted"})
st.line_chart(chart, x="day_number", y=["Actual", "Predicted"], color=["#257de0", "#f47230"],
              x_label="Day number (60 working days in a row)", y_label="Total orders")
st.caption("Predicted values are out-of-fold: each day was predicted by a model that never saw it.")

# ---------- comparison table ----------
st.subheader("This model vs the baselines")
st.dataframe(comparison, hide_index=True,
             column_config={"Average miss (MAE)": st.column_config.NumberColumn(format="%d"),
                            "± spread across folds": st.column_config.NumberColumn(format="%d")})
st.caption("Repeated 5-fold cross-validation (5 folds × 10 repeats) on all 60 days. Lower is better.")

# ---------- about ----------
with st.expander("About this model"):
    st.markdown(f"""
**Data.** *Daily Demand Forecasting Orders*, UCI Machine Learning Repository (id 409):
60 working days from one Brazilian logistics company.

**Model.** The default forecast is the **average number of orders for that weekday** in the
training data (Monday 390,215 … Friday 263,348). It is the same as a linear regression on the
weekday. Linear regression, decision trees, a random forest, Ridge regression and
"yesterday's orders" were also tried; none beat it by more than the variation between test folds.
Cross-validated average miss: **{models['honest'][1]['cv_mae_mean']:,.0f} orders**
(about 20% of an average day of 300,873).

**What-if model.** Linear regression on the calendar plus four sector order columns
(average miss {models['what_if'][1]['cv_mae_mean']:,.0f}). Only valid if those numbers are known in advance.

**Not used.** Six columns (non-urgent, urgent, order types A/B/C, fiscal sector) add up exactly
to the total. They are only known after the day, so using them would be data leakage.

**Limitations.**
- Only 60 days (about three months), one company, no holidays, seasons or weekends.
- Wide error margin, and sudden busy days cannot be predicted from the calendar
  (the worst miss was 339,463 orders).
- With this model only Monday is labelled *busy*; Tuesday to Friday are *normal*.
  No weekday average is low enough to be labelled *quiet*.
""")
