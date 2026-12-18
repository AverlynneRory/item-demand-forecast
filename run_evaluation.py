"""Train and evaluate the model.  Usage: python run_evaluation.py data/sample_sales.csv"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from preprocessing import FEATURE_NAMES, load_and_clean
from model import evaluate

TEST_START = "2017-10-01"

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample_sales.csv")
name = path.stem
data, report = load_and_clean(path)
print("Cleaning report:", report)
Path("results").mkdir(exist_ok=True)
Path("assets/project_images").mkdir(parents=True, exist_ok=True)

output = {"rows": len(data), "series": int(data.groupby(["store", "item"]).ngroups),
          "test_period": [TEST_START, str(data["date"].max().date())]}
for horizon in [7, 14]:
    result, frame, model = evaluate(data, TEST_START, horizon)
    output[f"{horizon}_day"] = result
    print(f"\n{horizon}-day forecasts")
    print(pd.DataFrame(result).T.round(2).to_string())
    if horizon == 14:
        one = frame[(frame["store"] == frame["store"].iloc[0])
                    & (frame["item"] == frame["item"].iloc[0])]
        plt.figure(figsize=(11, 4))
        plt.plot(one["date"], one["actual"], label="Actual")
        plt.plot(one["date"], one["predicted"], label="Predicted")
        plt.title(f"Actual vs predicted sales, store {one['store'].iloc[0]}, "
                  f"item {one['item'].iloc[0]} (14-day blocks)")
        plt.ylabel("Units per day")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"assets/project_images/actual_vs_predicted_{name}.png", dpi=150)
        plt.close()
        importance = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
        output["feature_importance"] = importance.sort_values(ascending=False).round(4).to_dict()

with open(f"results/metrics_{name}.json", "w") as file:
    json.dump(output, file, indent=2)
print("\nTop features:", list(output["feature_importance"].items())[:6])
