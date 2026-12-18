# Inventory Demand Predictor

## Start the app (Python 3.12 or newer)
    pip install -r requirements.txt
    streamlit run app.py
The browser opens at http://localhost:8501. "Sample data" uses the bundled model.
"Upload CSV" trains a new model: columns date (YYYY-MM-DD), store, item, sales;
one row per product per day; at least 84 days (a year or more is better).

## Model scripts
    python test_model.py                              # basic checks
    python run_evaluation.py data/sample_sales.csv    # small sample
    python run_evaluation.py path/to/train.csv        # full Kaggle data
    python tune.py path/to/train.csv                  # settings comparison (validation only)

## Files
- app.py: Streamlit interface
- train_pretrained.py: rebuilds models/ from train.csv
- models/: bundled models (40 trees, min 50 samples per leaf); load only files you trust
- preprocessing.py: loading, validation, cleaning, features
- model.py: Random Forest, forecasting, evaluation, order rule
- results/: measured metrics (metrics_train = full data)

## Data
Kaggle Store Item Demand Forecasting Challenge, train.csv (date, store, item, sales).
The copy used for these results came from a public GitHub mirror
(github.com/aslihankalyonkat/Demand_Forecasting), SHA-256
038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed.
data/sample_sales.csv is store 1, items 1-5, taken from that file.

## Method
- Test period: 2017-10-01 to 2017-12-31. Training: everything earlier.
- One model, trained once; forecasts in 7 or 14 day blocks using only past sales.
- Settings were compared on July-September 2017, never on the test period.
- Accuracy is defined here as 100% - WAPE (daily, per product).

## Accuracy of the app's bundled model (100 - WAPE, Oct-Dec 2017)
- All 500 products: 88.19% (7 days), 87.78% (14 days)
- Five sample products: 85.14% (7 days), 84.75% (14 days)
The files in results/ describe the larger Phase 2 model, not the bundled one.
"# item-demand-forecast" 
"# item-demand-forecast" 
