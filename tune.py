"""Compare a few settings on a VALIDATION period. The test period is never used."""
import sys
from preprocessing import load_and_clean
from model import evaluate

data, _ = load_and_clean(sys.argv[1])
data = data[data["date"] < "2017-10-01"]  # hide the test period completely
for params in [{"min_samples_leaf": 5, "max_features": 0.7},
               {"min_samples_leaf": 20, "max_features": 0.7},
               {"min_samples_leaf": 5, "max_features": 0.4}]:
    result, _, _ = evaluate(data, "2017-07-01", 14, n_estimators=30, **params)
    print(params, {k: round(v, 3) for k, v in result["random_forest"].items()}, flush=True)
