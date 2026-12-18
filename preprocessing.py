"""Load, validate, clean and turn daily sales data into model features."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["date", "store", "item", "sales"]
LAGS = [1, 7, 14, 28]
WINDOWS = [7, 28]
MIN_HISTORY = max(LAGS + WINDOWS)  # days needed before a row has all features
FEATURE_NAMES = (
    ["store", "item", "weekday", "day", "month", "year", "day_of_year"]
    + [f"lag_{lag}" for lag in LAGS]
    + [f"mean_{window}" for window in WINDOWS]
)


def load_and_clean(source):
    """Return (clean_data, report). Raise ValueError with a readable message."""
    try:
        data = pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"The file could not be read as CSV: {error}") from error

    data.columns = [str(c).strip().lower() for c in data.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}")
    data = data[REQUIRED_COLUMNS].copy()
    if data.empty:
        raise ValueError("The file has no data rows.")

    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="coerce")
    if data["date"].isna().any():
        raise ValueError(f"{data['date'].isna().sum()} row(s) have an invalid date. Use YYYY-MM-DD.")

    for column in ["store", "item"]:
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f"Column '{column}' must contain whole-number IDs.")
        data[column] = values.astype(int)

    sales = pd.to_numeric(data["sales"], errors="coerce")
    if (sales.isna() & data["sales"].notna()).any():
        raise ValueError("Column 'sales' contains text that is not a number.")
    if (sales < 0).any() or np.isinf(sales).any():
        raise ValueError("Column 'sales' must contain finite, non-negative numbers.")
    data["sales"] = sales

    # Several rows for one product on one day are added together.
    duplicates = int(data.duplicated(["date", "store", "item"]).sum())
    data = data.groupby(["store", "item", "date"], as_index=False)["sales"].sum(min_count=1)

    report = {"duplicate_rows_combined": duplicates,
              "missing_values_filled": 0, "missing_dates_added": 0}
    end_date = data["date"].max()
    parts = []
    for (store, item), group in data.groupby(["store", "item"]):
        series = group.set_index("date")["sales"]
        if series.first_valid_index() is None:
            raise ValueError(f"Store {store}, item {item} has no sales values.")
        series = series.loc[series.first_valid_index():]
        full = series.reindex(pd.date_range(series.index[0], end_date, freq="D"))
        report["missing_dates_added"] += len(full) - len(series)
        report["missing_values_filled"] += int(full.isna().sum())
        # Fill using PAST values only: same weekday last week, then previous day.
        values = full.to_numpy(dtype=float, copy=True)
        for i in np.flatnonzero(np.isnan(values)):
            previous_week = values[i - 7] if i >= 7 else np.nan
            values[i] = previous_week if not np.isnan(previous_week) else values[i - 1]
        parts.append(pd.DataFrame(
            {"date": full.index, "store": store, "item": item, "sales": values}))
    return pd.concat(parts, ignore_index=True), report


def to_matrix(data):
    """Reshape to a (series x days) array; NaN marks days before a product existed."""
    table = data.pivot(index=["store", "item"], columns="date", values="sales")
    keys = np.array(table.index.tolist())
    return table.to_numpy(dtype=float), keys, pd.DatetimeIndex(table.columns)


def features_for_day(history, keys, date):
    """Features for one target date. `history` holds ONLY the days before it."""
    n = len(keys)
    calendar = [date.dayofweek, date.day, date.month, date.year, date.dayofyear]
    columns = [keys[:, 0], keys[:, 1]] + [np.full(n, value) for value in calendar]
    columns += [history[:, -lag] for lag in LAGS]
    columns += [history[:, -window:].mean(axis=1) for window in WINDOWS]
    return np.column_stack(columns).astype(np.float32)


def training_table(matrix, keys, dates):
    """Features and targets for every day that has enough earlier history."""
    features, targets = [], []
    for t in range(MIN_HISTORY, matrix.shape[1]):
        x = features_for_day(matrix[:, :t], keys, dates[t])
        y = matrix[:, t]
        valid = ~np.isnan(x).any(axis=1) & ~np.isnan(y)
        features.append(x[valid])
        targets.append(y[valid])
    if not features or sum(len(t) for t in targets) == 0:
        raise ValueError(f"Not enough history: more than {MIN_HISTORY} days are required.")
    return np.vstack(features), np.concatenate(targets)
