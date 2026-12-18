"""Train the two bundled models from the full Kaggle file.

Usage: python train_pretrained.py path/to/train.csv
eval_model  : trained before the test period, used to measure accuracy.
final_model : trained on all data, used to forecast the future.
"""
import sys

import joblib

from preprocessing import load_and_clean
from model import split_date, train_model

PRETRAINED_PARAMS = {"n_estimators": 40, "min_samples_leaf": 50}  # keeps files small

data, _ = load_and_clean(sys.argv[1])
test_start = split_date(data)
eval_model = train_model(data[data["date"] < test_start], **PRETRAINED_PARAMS)
final_model = train_model(data, **PRETRAINED_PARAMS)
for name, model in [("eval_model", eval_model), ("final_model", final_model)]:
    joblib.dump(model, f"models/{name}.joblib", compress=3)
print("Saved models. Test period starts", test_start.date())
