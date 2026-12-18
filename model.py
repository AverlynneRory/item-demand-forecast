"""Random Forest training, recursive forecasting, evaluation and order rule."""
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from preprocessing import MIN_HISTORY, features_for_day, to_matrix, training_table

# Chosen on a validation period (July-September 2017), not on the test period.
MODEL_PARAMS = {"n_estimators": 100, "min_samples_leaf": 5, "max_samples": 0.3,
                "max_features": 0.4, "n_jobs": -1, "random_state": 42}


def train_model(data, **overrides):
    """Fit a Random Forest on all the rows in `data`."""
    matrix, keys, dates = to_matrix(data)
    x, y = training_table(matrix, keys, dates)
    model = RandomForestRegressor(**{**MODEL_PARAMS, **overrides})
    return model.fit(x, y)


def forecast_matrix(model, history, keys, start_date, horizon):
    """Predict `horizon` days one at a time, feeding predictions back in."""
    history = history.copy()
    predictions = []
    for step in range(horizon):
        date = start_date + pd.Timedelta(days=step)
        day = np.clip(model.predict(features_for_day(history, keys, date)), 0, None)
        predictions.append(day)
        history = np.column_stack([history, day])
    return np.column_stack(predictions)


def forecast(model, data, store, item, horizon=14):
    """Daily forecast for one product, starting after its last date."""
    series = data[(data["store"] == store) & (data["item"] == item)]
    if len(series) < MIN_HISTORY:
        raise ValueError(f"At least {MIN_HISTORY} days of history are needed for this product.")
    matrix, keys, dates = to_matrix(series)
    start = dates[-1] + pd.Timedelta(days=1)
    values = forecast_matrix(model, matrix, keys, start, horizon)[0]
    return pd.DataFrame({"date": pd.date_range(start, periods=horizon), "predicted_sales": values})


def metrics(actual, predicted):
    """MAE and RMSE are in units; WAPE and bias are percentages."""
    error = predicted - actual
    total = np.abs(actual).sum()
    wape = 100 * np.abs(error).sum() / total if total else float("nan")
    return {"MAE": float(np.abs(error).mean()),
            "RMSE": float(np.sqrt((error ** 2).mean())),
            "WAPE": float(wape),
            "Accuracy (100-WAPE)": float(100 - wape),
            "Bias": float(100 * error.sum() / total) if total else float("nan")}


def evaluate(data, test_start, horizon=14, model=None, **overrides):
    """Chronological test: train before `test_start`, forecast in blocks after it.

    The model is trained once. Each block uses only sales that happened before
    the block starts, exactly as the application is used.
    """
    test_start = pd.Timestamp(test_start)
    if model is None:
        model = train_model(data[data["date"] < test_start], **overrides)
    matrix, keys, dates = to_matrix(data)
    first = dates.get_loc(test_start)
    model_blocks, week_blocks, month_blocks, actual_blocks = [], [], [], []
    for origin in range(first, len(dates), horizon):
        length = min(horizon, len(dates) - origin)
        past = matrix[:, :origin]
        model_blocks.append(forecast_matrix(model, past, keys, dates[origin], length))
        # Baseline 1: repeat last week. Baseline 2: same-weekday average of 4 weeks.
        days = np.arange(length) % 7
        week_blocks.append(past[:, -7:][:, days])
        four_weeks = past[:, -28:].reshape(len(keys), 4, 7).mean(axis=1)
        month_blocks.append(four_weeks[:, days])
        actual_blocks.append(matrix[:, origin:origin + length])

    actual = np.hstack(actual_blocks)
    predicted = np.hstack(model_blocks)
    valid = ~np.isnan(actual) & ~np.isnan(predicted)

    def block_totals(blocks):
        return np.column_stack([b.sum(axis=1) for b in blocks if b.shape[1] == horizon])

    totals_actual, totals_predicted = block_totals(actual_blocks), block_totals(model_blocks)
    result = {
        "random_forest": metrics(actual[valid], predicted[valid]),
        "baseline_last_week": metrics(actual[valid], np.hstack(week_blocks)[valid]),
        "baseline_4_week_average": metrics(actual[valid], np.hstack(month_blocks)[valid]),
        "period_total": metrics(totals_actual, totals_predicted),
    }
    frame = pd.DataFrame({
        "date": np.tile(dates[first:], len(keys)),
        "store": np.repeat(keys[:, 0], actual.shape[1]),
        "item": np.repeat(keys[:, 1], actual.shape[1]),
        "actual": actual.ravel(), "predicted": predicted.ravel()})
    return result, frame, model


def recommend_order(predicted_demand, current_stock, safety_percent=20):
    """Order = max(0, demand + safety stock - current stock), in whole units."""
    if predicted_demand < 0 or current_stock < 0 or safety_percent < 0:
        raise ValueError("Demand, stock and safety percentage cannot be negative.")
    demand = math.ceil(predicted_demand)
    safety = math.ceil(round(demand * safety_percent / 100, 6))
    order = max(0, math.ceil(demand + safety - current_stock))
    status = "Restock" if order > 0 else "Stock is sufficient"
    return {"demand": demand, "safety_stock": safety, "order_quantity": order, "status": status}


def split_date(data):
    """First day of the test period: the last 20% of days, between 14 and 92."""
    days = (data["date"].max() - data["date"].min()).days + 1
    test_days = max(14, min(92, round(days * 0.2)))
    return data["date"].max() - pd.Timedelta(days=test_days - 1)
