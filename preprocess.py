import numpy as np
import pandas as pd

def replace_inf_with_nan(df):
    return df.replace([np.inf, -np.inf], np.nan)

def zero_impute_by_prefix(df, prefixes):
    for prefix in prefixes:
        cols = [c for c in df.columns if c.startswith(prefix)]
        df[cols] = df[cols].fillna(0)
    return df

def add_missing_flags(df, important_cols):
    for col in important_cols:
        if col in df.columns and f"{col}_missing_flag" not in df.columns:
            df[f"{col}_missing_flag"] = df[col].isnull().astype(int)
    return df

def impute_numeric_and_categorical(df):
    # numeric
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # categorical
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna("missing")

    return df

def drop_useless_features(df: pd.DataFrame) -> pd.DataFrame:
    
    drop_cols = [
            "ELEVATORS_MEDI",
            "FLOORSMIN_MEDI",
            "FLAG_DOCUMENT_15",
            "FLAG_CONT_MOBILE",
            "FLAG_DOCUMENT_9",
            "REG_REGION_NOT_LIVE_REGION",
            "AMT_ANNUITY_missing_flag",
            "AMT_INCOME_TOTAL_missing_flag",
            "FLAG_MOBIL",
            "FLAG_DOCUMENT_4",
            "emp_anomaly_flag",
            "FLAG_DOCUMENT_20",
            "FLAG_DOCUMENT_5",
            "FLAG_DOCUMENT_7",
            "FLAG_DOCUMENT_8",
            "FLAG_DOCUMENT_16",
            "FLAG_DOCUMENT_10",
            "FLAG_DOCUMENT_14",
            "FLAG_DOCUMENT_17",
            "FLAG_DOCUMENT_19",
            "FLAG_DOCUMENT_12",
            "FLAG_DOCUMENT_11",
            "AMT_GOODS_PRICE_missing_flag"
            "REGION_RATING_CLIENT",
            "EMERGENCYSTATE_MODE",
            "FLAG_EMP_PHONE",
            "FLOORSMAX_MODE",
            "bureau_STATUS_4_sum",
            "REG_REGION_NOT_WORK_REGION",
            "AMT_REQ_CREDIT_BUREAU_DAY",
            "FONDKAPREMONT_MODE",
            "LIVE_CITY_NOT_WORK_CITY",
            "NAME_TYPE_SUITE",
            "ENTRANCES_MEDI",
            "YEARS_BUILD_MEDI",
            "bureau_STATUS_3_sum",
            "REG_REGION_NOT_WORK_CITY",
            "FLAG_DOCUMENT_6",
            "FLAG_DOCUMENT_21",
            "NONLIVINGAPARTMENTS_MEDI",
            "FLAG_EMAIL",
            "AMT_REQ_CREDIT_BUREAU_HOUR",
            "FLAG_DOCUMENT_2"
            "LIVINGAPARTMENTS_MEDI",
            "child_ratio",
            "REG_CITY_NOT_WORK_CITY",
            "FLAG_DOCUMENT_13",
            "NONLIVINGAREA_MEDI",
            "REGION_RATING_CLIENT",
            "ELEVATORS_MODE",
            "FLAG_PHONE",
            "AMT_REQ_CREDIT_BUREAU_MON",
            "FLAG_DOCUMENT_18",
            "HOUSETYPE_MODE",
            "FLOORSMIN_AVG",
            "CC_SK_DPD_DEF_MAX",
            "FLOORSMAX_MEDI",
            "bureau_STATUS_4_sum",   # already seen before but still low
            "FLOORSMIN_MODE",
            "bureau_STATUS_3_sum",   # same here
            "LIVE_REGION_NOT_WORK_REGION",
            "AMT_GOODS_PRICE_missing_flag"
        ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    print(f"=== Dropped {len(drop_cols)} known low-importance columns ===")
    
    return df