"""Streamlit app.  Run with:  streamlit run app.py"""
import io
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import MIN_HISTORY, load_and_clean, to_matrix
from model import (evaluate, forecast_matrix, metrics, recommend_order,
                   split_date, train_model)

ROOT = Path(__file__).parent
SAMPLE = ROOT / "data" / "sample_sales.csv"
MIN_DAYS = 84        # shortest history the app accepts
TARGET_ACCURACY = 85

st.set_page_config(page_title="Inventory Demand Predictor", layout="wide")


@st.cache_resource(max_entries=3, show_spinner="Preparing data and model...")
def prepare(file_bytes, use_pretrained):
    """Clean the data, get the models and run the chronological backtest."""
    data, report = load_and_clean(io.BytesIO(file_bytes))
    test_start = split_date(data)

    # Keep only products with enough history to train and test.
    history_days = data[data["date"] < test_start].groupby(["store", "item"]).size()
    usable = history_days[history_days > MIN_HISTORY].index
    total = data.groupby(["store", "item"]).ngroups
    data = data[pd.MultiIndex.from_frame(data[["store", "item"]]).isin(usable)]
    span = (data["date"].max() - data["date"].min()).days + 1 if len(data) else 0
    if span < MIN_DAYS:
        raise ValueError(f"At least {MIN_DAYS} days of daily sales are needed.")

    eval_model = final_model = None
    note = "A new Random Forest was trained on this file."
    if use_pretrained:
        try:
            eval_model = joblib.load(ROOT / "models" / "eval_model.joblib")
            final_model = joblib.load(ROOT / "models" / "final_model.joblib")
            note = ("Using the bundled model, pre-trained on the full Kaggle data "
                    "(10 stores, 50 items).")
        except Exception as error:  # missing file or different library version
            eval_model = final_model = None
            note = f"Bundled model not loaded ({type(error).__name__}); trained on the sample instead."
    if eval_model is None:
        eval_model = train_model(data[data["date"] < test_start])
        final_model = train_model(data)

    backtests = {h: evaluate(data, test_start, h, model=eval_model)[:2] for h in (7, 14)}
    return data, report, total - len(usable), final_model, backtests, test_start, note


@st.cache_data(max_entries=6)
def forecast_all(_model, data, horizon):
    """Forecast every product at once, starting after the last date."""
    matrix, keys, dates = to_matrix(data)
    future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon)
    values = forecast_matrix(_model, matrix, keys, future[0], horizon)
    return pd.DataFrame({
        "date": list(future) * len(keys),
        "store": keys[:, 0].repeat(horizon),
        "item": keys[:, 1].repeat(horizon),
        "predicted_sales": values.ravel()})


st.title("AI-Based Inventory Demand Predictor")
st.caption("Forecasts daily product demand for small businesses and suggests how much to order.")

# ---------- Sidebar: data and settings ----------
st.sidebar.header("1. Sales data")
source = st.sidebar.radio("Data source", ["Sample data", "Upload CSV"])
if source == "Upload CSV":
    uploaded = st.sidebar.file_uploader("CSV with date, store, item, sales", type="csv")
    st.sidebar.download_button("Download example CSV", SAMPLE.read_bytes(),
                               "sample_sales.csv", "text/csv")
    if uploaded is None:
        st.info("Upload a CSV in the sidebar. Columns: date (YYYY-MM-DD), store, item, sales.")
        st.stop()
    file_bytes = uploaded.getvalue()
else:
    file_bytes = SAMPLE.read_bytes()

try:
    data, report, excluded, model, backtests, test_start, note = prepare(
        file_bytes, source == "Sample data")
except ValueError as error:
    st.error(f"Cannot use this file. {error}")
    st.stop()

st.sidebar.header("2. Forecast")
store = st.sidebar.selectbox("Store", sorted(data["store"].unique()))
item = st.sidebar.selectbox("Item", sorted(data.loc[data["store"] == store, "item"].unique()))
horizon = st.sidebar.radio("Forecast period (days)", [7, 14], horizontal=True)

st.sidebar.header("3. Inventory")
stock = st.sidebar.number_input("Current stock (units)", min_value=0, value=None, step=1,
                                key=f"stock_{store}_{item}", placeholder="Enter stock")
safety = st.sidebar.slider("Safety stock (%)", 0, 100, 20)

st.info(note)
if excluded:
    st.warning(f"{excluded} product(s) have too little history and were left out.")
if (data["date"].max() - data["date"].min()).days < 365:
    st.warning("Less than one year of data: yearly seasons cannot be learned.")

future = forecast_all(model, data, horizon)
mine = future[(future["store"] == store) & (future["item"] == item)]
history = data[(data["store"] == store) & (data["item"] == item)]
results, test_frame = backtests[horizon]
tested = test_frame[(test_frame["store"] == store) & (test_frame["item"] == item)]
score = metrics(tested["actual"].to_numpy(), tested["predicted"].to_numpy())
demand = mine["predicted_sales"].sum()

dashboard, forecast_tab, data_tab, evaluation = st.tabs(
    ["Dashboard", "Forecast & inventory", "Data", "Model evaluation"])

with dashboard:
    a, b, c, d = st.columns(4)
    a.metric("Products", data.groupby(["store", "item"]).ngroups)
    b.metric("Last data date", str(data["date"].max().date()))
    c.metric(f"Total demand, next {horizon} days",
             f"{future['predicted_sales'].sum():,.0f}")
    d.metric("Test accuracy, all products",
             f"{results['random_forest']['Accuracy (100-WAPE)']:.1f}%")
    st.subheader(f"Weekly sales history, store {store}, item {item}")
    weekly = history.set_index("date")["sales"].resample("W").agg(["sum", "count"])
    st.line_chart(weekly.loc[weekly["count"] == 7, "sum"].rename("Units per week"))
    st.subheader(f"Predicted demand by product, next {horizon} days")
    overview = future.groupby(["store", "item"], as_index=False)["predicted_sales"].sum()
    overview["predicted_sales"] = overview["predicted_sales"].round().astype(int)
    st.dataframe(overview, hide_index=True)

with forecast_tab:
    st.subheader(f"Inventory recommendation: store {store}, item {item}")
    if stock is None:
        st.info("Enter the current stock in the sidebar to get a recommendation.")
        st.metric(f"Predicted demand ({horizon} days)", f"{demand:,.0f}")
    else:
        advice = recommend_order(demand, stock, safety)
        a, b, c, d = st.columns(4)
        a.metric(f"Predicted demand ({horizon} days)", advice["demand"])
        b.metric("Safety stock", advice["safety_stock"])
        c.metric("Current stock", stock)
        d.metric("Recommended order", advice["order_quantity"])
        if advice["order_quantity"]:
            st.error(f"RESTOCK: order {advice['order_quantity']} units.")
        else:
            st.success("STOCK IS SUFFICIENT: no order needed for this period.")
        st.caption("Order = max(0, demand + safety stock - current stock). Simplified: "
                   "it ignores supplier lead time, stock already on order and costs.")
    if score["Accuracy (100-WAPE)"] < TARGET_ACCURACY:
        st.warning(f"Test accuracy for this product is {score['Accuracy (100-WAPE)']:.1f}%, "
                   f"below {TARGET_ACCURACY}%. Treat the forecast with caution.")

    st.subheader("Recent sales and forecast")
    recent = history.tail(60).set_index("date")["sales"].rename("Actual")
    predicted = mine.set_index("date")["predicted_sales"].rename("Forecast")
    st.line_chart(pd.concat([recent, predicted], axis=1))
    table = mine[["date", "predicted_sales"]].assign(
        date=mine["date"].dt.date, predicted_sales=mine["predicted_sales"].round(1))
    st.dataframe(table, hide_index=True)
    st.download_button("Download forecast CSV", table.to_csv(index=False),
                       f"forecast_store{store}_item{item}_{horizon}d.csv", "text/csv")

with data_tab:
    st.subheader("Cleaning report")
    a, b, c = st.columns(3)
    a.metric("Duplicate rows combined", report["duplicate_rows_combined"])
    b.metric("Missing values filled", report["missing_values_filled"])
    c.metric("Missing dates added", report["missing_dates_added"])
    st.caption("Gaps are filled from earlier days only. Long gaps make results less reliable.")
    st.write(f"{len(data):,} cleaned rows. First 100:")
    st.dataframe(data.head(100), hide_index=True)

with evaluation:
    st.write(f"Test period: {test_start.date()} to {data['date'].max().date()}, "
             f"forecast in {horizon}-day blocks. The model did not train on these days.")
    st.subheader(f"This product: store {store}, item {item}")
    a, b, c, d = st.columns(4)
    a.metric("MAE (units)", f"{score['MAE']:.2f}")
    b.metric("RMSE (units)", f"{score['RMSE']:.2f}")
    c.metric("WAPE", f"{score['WAPE']:.2f}%")
    d.metric("Accuracy (100 - WAPE)", f"{score['Accuracy (100-WAPE)']:.2f}%")
    st.line_chart(tested.set_index("date")[["actual", "predicted"]])
    st.subheader("All products compared with simple methods")
    names = {"random_forest": "Random Forest", "baseline_last_week": "Repeat last week",
             "baseline_4_week_average": "4-week weekday average"}
    comparison = pd.DataFrame({label: results[key] for key, label in names.items()}).T
    st.dataframe(comparison.drop(columns="Bias").round(2))
    if results["random_forest"]["WAPE"] >= results["baseline_last_week"]["WAPE"]:
        st.warning("On this data the model is not better than repeating last week.")
    st.caption("MAE: average miss in units. RMSE: like MAE, but large misses weigh more. "
               "WAPE: total miss divided by total actual sales. Lower is better.")
