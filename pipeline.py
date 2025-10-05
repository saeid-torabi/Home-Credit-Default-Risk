import sys, os
sys.path.append(os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import shap
import matplotlib.pyplot as plt

from preprocess import replace_inf_with_nan, zero_impute_by_prefix, add_missing_flags, impute_numeric_and_categorical, drop_useless_features
from features import added_ratios
from aggregate import aggregate_bureau, aggregate_installments, aggregate_cc, aggregate_pos
from models import train_lgbm, run_optuna
from utils import drop_duplicate_columns, set_categorical_dtypes, knn_target_mean_features



def run_pipeline():
    
    USE_CACHED = True   # if True, try loading cached aggregated data
    SAVE_AGG   = True   # if True, save aggregated dataset after running once
    cache_file = "csv/application_aggregated.csv"
    
    if USE_CACHED and os.path.exists(cache_file):
        print("=== Load cached aggregated dataset ===")
        app = pd.read_csv(cache_file)
    else:
        print("=== Run full aggregation ===")
        # --- Load raw data ---
        app = pd.read_csv("csv/application_train.csv")
        bureau = pd.read_csv("csv/bureau.csv")
        bb = pd.read_csv("csv/bureau_balance.csv")
        prev = pd.read_csv("csv/previous_application.csv")
        pos = pd.read_csv("csv/POS_CASH_balance.csv")
        ins = pd.read_csv("csv/installments_payments.csv")
        cc = pd.read_csv("csv/credit_card_balance.csv")
        # --- Aggregate ---
        bureau_agg = aggregate_bureau(bureau, bb)
        prev_agg = aggregate_installments(ins, prev)
        cc_agg  = aggregate_cc(cc)
        pos_agg = aggregate_pos(pos)
        # --- Merging ---
        app = app.merge(bureau_agg, on="SK_ID_CURR", how="left")
        app = app.merge(prev_agg, on="SK_ID_CURR", how="left")
        app = app.merge(cc_agg,  on="SK_ID_CURR", how="left")
        app = app.merge(pos_agg, on="SK_ID_CURR", how="left")
         # --- Save ---
        if SAVE_AGG:
            app.to_csv(cache_file, index=False)
            print(f"=== Saved aggregated dataset to {cache_file} ===")


    print("=== Feature Engineering ===")
    app = added_ratios(app)


    print("=== Preprocess ===")
    # app = replace_inf_with_nan(app)
    app = zero_impute_by_prefix(app, ["bureau_", "prev_"])
    app = add_missing_flags(app, ["AMT_INCOME_TOTAL", "AMT_ANNUITY", "AMT_GOODS_PRICE"])
    app = impute_numeric_and_categorical(app)
    # app = drop_duplicate_columns(app)
    app = set_categorical_dtypes(app, ["OCCUPATION_TYPE"])
    # app = drop_useless_features(app)

    # change object to category
    for col in app.select_dtypes(include="object").columns:
        app[col] = app[col].astype("category")

    print("=== Split & Train ===")
    y = app["TARGET"]
    X = app.drop(columns=["TARGET", "SK_ID_CURR"])
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"=== Shape of train set:{X_train.shape} ===")

    # # === KNN === #
    # k_list = [50]
    # tr_knn_feats, va_knn_feats = knn_target_mean_features(
    #     X_train, y_train, X_valid, k_list,
    #     feature_cols=["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "app_credit_to_annuity"])
    # # Attach to matrices
    # X_train = X_train.copy()
    # X_valid = X_valid.copy()
    # for feat in tr_knn_feats:
    #     X_train[feat] = tr_knn_feats[feat]
    #     X_valid[feat] = va_knn_feats[feat]
    # # === KNN === #

        
    # Runs Optuna once, reuses later
    best_params = run_optuna(X, y, n_trials=50)

    # Train final model with best params
    print("=== Training LightGBM ===")
    model, auc = train_lgbm(X_train, y_train, X_valid, y_valid, best_params)
    print(f"✅ Validation AUC: {auc:.5f}")
    
    # Feature importances
    # fi = pd.DataFrame({"feature": model.feature_name_, "importance": model.feature_importances_})
    # fi = fi.sort_values("importance", ascending=False)
    # print(fi.tail(20))


    # --- SHAP values ---
    print("=== SHAP Analysis ===")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_valid)

    # Bar plot (feature ranking)
    shap.summary_plot(shap_values, X_valid, plot_type="bar", max_display=20)

    # Summary plot (impact scatter)
    # shap.summary_plot(shap_values, X_valid, max_display=20)

    # Optionally save plots
    # plt.savefig("shap_summary.png", bbox_inches="tight")

    return model


if __name__ == "__main__":
    run_pipeline()