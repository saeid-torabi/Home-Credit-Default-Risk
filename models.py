import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import optuna
import json
import os

def train_lgbm(X_train, y_train, X_valid, y_valid, params=None):
    default_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 10000,
        "learning_rate": 0.05,
        "random_state": 42,
    }
    if params is not None:
        default_params.update(params)

    model = lgb.LGBMClassifier(**default_params, verbosity=-1)
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=30), lgb.log_evaluation(0)], 
    )
    auc = roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])
    return model, auc


def objective(trial, X, y):
    # Split train/validation inside objective
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    
    param = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "random_state": 42,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
        "num_leaves": trial.suggest_int("num_leaves", 31, 256),
        "max_depth": trial.suggest_int("max_depth", 4, 15),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "subsample": trial.suggest_float("subsample", 0.6, 0.85),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),   # L1
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0), # L2
    }

    model = lgb.LGBMClassifier(**param, n_estimators=1000)

    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=50)]
    )

    preds = model.predict_proba(X_valid)[:, 1]
    auc = roc_auc_score(y_valid, preds)
    return auc

# =========================
# Optuna
# =========================
def run_optuna(X, y, n_trials=50, param_file="best_params.json"):
    # If params already exist, just load them
    if os.path.exists(param_file):
        with open(param_file, "r") as f:
            best_params = json.load(f)
        print("=== Loaded saved parameters from", param_file,"===")
        return best_params

    # Otherwise run Optuna
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: objective(trial, X, y), n_trials=n_trials)

    print("Best trial:", study.best_trial.params)
    print(f"Best AUC: {study.best_value:.5f}")

    # Save best params
    with open(param_file, "w") as f:
        json.dump(study.best_trial.params, f)

    return study.best_trial.params