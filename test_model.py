"""Basic checks.  Usage: python test_model.py"""
import io

import numpy as np

from preprocessing import load_and_clean
from model import evaluate, forecast, recommend_order, train_model

data, _ = load_and_clean("data/sample_sales.csv")

# 1. No leakage: changing sales AFTER a block must not change that block's forecast.
small = dict(n_estimators=10)
model = train_model(data[data["date"] < "2017-10-01"], **small)
_, before, _ = evaluate(data, "2017-10-01", 14, model=model)
changed = data.copy()
changed.loc[changed["date"] >= "2017-10-15", "sales"] += 1000
_, after, _ = evaluate(changed, "2017-10-01", 14, model=model)
first_block = before["date"] < "2017-10-15"
assert np.allclose(before.loc[first_block, "predicted"], after.loc[first_block, "predicted"])

# 2. Forecast length and values.
for horizon in [7, 14]:
    result = forecast(model, data, 1, 1, horizon)
    assert len(result) == horizon and (result["predicted_sales"] >= 0).all()

# 3. Order rule.
assert recommend_order(140, 100, 20)["order_quantity"] == 68
assert recommend_order(140, 500, 20)["order_quantity"] == 0

# 4. Bad files give readable errors; gaps are filled.
for text in ["a,b\n1,2", "date,store,item,sales\nxx,1,1,2", "date,store,item,sales\n2020-01-01,1,1,-4"]:
    try:
        load_and_clean(io.StringIO(text))
        raise AssertionError("expected an error")
    except ValueError as error:
        print("Rejected:", error)
gaps, report = load_and_clean(io.StringIO(
    "date,store,item,sales\n2020-01-01,1,1,5\n2020-01-02,1,1,\n2020-01-04,1,1,7"))
assert gaps["sales"].tolist() == [5, 5, 5, 7] and report["missing_dates_added"] == 1
print("All checks passed.")
