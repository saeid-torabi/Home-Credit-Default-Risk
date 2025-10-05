# Home Credit Default Risk — ML Pipeline (Finance-Focused)

## Overview
This project is a complete end-to-end machine learning pipeline built for the **Kaggle Home Credit Default Risk** dataset.  
It focuses on **practical ML feature engineering, efficient aggregation, and hyperparameter tuning** — all structured in modular Python files.

The project is designed as a learning exercise to explore **machine learning applications in finance**.

---

## Project Structure
aggregate.py      → Aggregation logic for all raw datasets
features.py       → Feature engineering & ratio creation
preprocess.py     → Cleaning, merging, and preprocessing functions
models.py         → Model training and Optuna hyperparameter tuning
pipeline.py       → Main pipeline orchestrating all steps
utils.py          → Utility and helper functions

---

## Pipeline Steps

1. **Load and Merge Datasets**
    - Read all 7 CSVs (application, bureau, credit card, previous, etc.)
    - Aggregate each dataset by `SK_ID_CURR` (and `SK_ID_BUREAU` and `SK_ID_PREV`) using custom aggregation functions.
    - save aggeraged dataset as a csv file so later if it exists and USE_CACHED flag is on, aggeragtion won't take place each time running the code.

2. **Feature Engineering**
    - Create domain-based ratios (e.g. credit/income, annuity/income).
    - Add flags for missing employment or anomalies.
    - Generate **KNN neighbor-based features** on `EXT_SOURCE_*` and `app_credit_to_annuity`. (not applied yet)

3. **Preprocessing**
   - Convert categorical variables to `category` dtype (necessary for LightGBM).
   - Handle missing values and drop uninformative columns.

4. **Model Training**
    - Train **LightGBM** model with early stopping and regularization.
    - **Optuna optimization** for:
        - `learning_rate`, `num_leaves`, `max_depth`, `lambda_l1`, `lambda_l2`, etc.
    - Best parameters saved to JSON and reloaded automatically in next runs.

5. **Evaluation**
    - AUC metric on validation.
    - SHAP importance plots to interpret features.

---

## 🧠 Key Techniques

- **Feature Aggregation** (by ID hierarchy)
- **Ratio & Interaction Features**
- **KNN Target Encoding** (`neighbors_target_mean_k`)
- **Regularization-Aware Optuna Tuning**
- **Automated Feature Importance (SHAP)**
- **Reproducible random state for stable AUC**

---

## ⚙️ How to Run

```bash
python pipeline.py

Flags in pipeline.py:
LOAD_AGG = False  # If True, skips aggregation and loads saved CSV
RUN_OPTUNA = False  # If True, runs Optuna search; else uses saved params

Output:
    • aggregated.csv — merged dataset after aggregation
    • best_params.json — Optuna-selected parameters
```

🏆 Results Summary
Version                     AUC         Notes
Baseline                    ~ 0.64      Original dataset only
Simple LGBM                 ~ 0.76
After aggregation & FE        0.787     Ratios added
After Optuna tuning           0.790+    Tuned LightGBM
With KNN features           not yet     High SHAP, mixed AUC impact


💡 Next Steps
    • Add stacking with CatBoost / XGBoost.
	• Implement time-aware cross-validation.
	• Extend KNN neighbor features to portfolio-level predictions.

🧑‍💻 Author
Saeid — Finance & Machine Learning Researcher

Dataset source:
https://www.kaggle.com/competitions/home-credit-default-risk/overview