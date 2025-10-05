import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


def drop_duplicate_columns(df):
    return df.loc[:, ~df.columns.duplicated()]

def set_categorical_dtypes(df, cat_cols):
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


# KNN

def knn_target_mean_features(X_train, y_train, X_valid, k_list, feature_cols):
    """
    Compute neighbors_target_mean features for multiple k values.

    Args:
        X_train (pd.DataFrame): training features
        y_train (pd.Series): training target
        X_valid (pd.DataFrame): validation features
        k_list (list): list of k values [50, 100, 200]
        feature_cols (list): features used for neighbor search

    Returns:
        dict of train features, dict of valid features
    """
    train_features = {}
    valid_features = {}

    X_train_knn = X_train[feature_cols].fillna(0)
    X_valid_knn = X_valid[feature_cols].fillna(0)

    nbrs = NearestNeighbors(n_jobs=-1)  # speedup
    nbrs.fit(X_train_knn)

    for k in k_list:
        # Find k nearest neighbors
        distances, indices = nbrs.kneighbors(X_train_knn, n_neighbors=k)
        tr_knn = np.array([y_train.iloc[idx].mean() for idx in indices])
        train_features[f"neighbors_target_mean_{k}"] = tr_knn

        distances, indices = nbrs.kneighbors(X_valid_knn, n_neighbors=k)
        va_knn = np.array([y_train.iloc[idx].mean() for idx in indices])
        valid_features[f"neighbors_target_mean_{k}"] = va_knn

    return train_features, valid_features