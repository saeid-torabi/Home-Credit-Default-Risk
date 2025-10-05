import pandas as pd
import numpy as np

# ---------- small helpers ----------

def _has(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns

def _ratio(df: pd.DataFrame, num: str, den: str, out_name: str):
    """Create num/den safely if both exist."""
    if _has(df, num) and _has(df, den):
        df[out_name] = df[num] / df[den].replace({0: np.nan})
    return df

def _diff(df: pd.DataFrame, a: str, b: str, out_name: str):
    if _has(df, a) and _has(df, b):
        df[out_name] = df[a] - df[b]
    return df


# ---------- ratios and differences ----------

def added_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 365243 in DAYS_EMPLOYED means 'not employed'
    if _has(df, "DAYS_EMPLOYED"):
        df["emp_anomaly_flag"] = (df["DAYS_EMPLOYED"] == 365243).astype("int8")
        df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan

    _ratio(df, "AMT_CREDIT", "AMT_ANNUITY", "app_credit_to_annuity")
    _ratio(df, "CNT_CHILDREN", "CNT_FAM_MEMBERS", "child_ratio")
    _ratio(df, "AMT_CREDIT", "CNT_CHILDREN", "credit_per_child")
    _ratio(df, "AMT_CREDIT", "AMT_INCOME_TOTAL","app_credit_to_income")
    _ratio(df, "AMT_ANNUITY", "AMT_INCOME_TOTAL","app_annuity_to_income")
    _diff(df, "AMT_CREDIT",  "AMT_GOODS_PRICE", "app_credit_minus_goods") 
    _ratio(df, "bureau_AMT_CREDIT_SUM_OVERDUE_SUM", "bureau_AMT_CREDIT_SUM_SUM", "bureau_overdue_to_total_credit")
    _ratio(df, "DAYS_REGISTRATION", "DAYS_BIRTH", "reg_to_age_ratio") # stability of residence
    _ratio(df, "EXT_SOURCE_1", "DAYS_BIRTH", "ext1_to_age")

    # after running SHAP









    

    # _ratio(df, "EXT_SOURCE_1", "DAYS_EMPLOYED", "ext1_to_employment")
    # _ratio(df, "EXT_SOURCE_2", "DAYS_EMPLOYED", "ext2_to_employment")
    # _ratio(df, "EXT_SOURCE_3", "DAYS_EMPLOYED", "ext3_to_employment")
    # _ratio(df, "EXT_SOURCE_1", "AMT_INCOME_TOTAL", "ext1_to_income")
    # _ratio(df, "EXT_SOURCE_2", "AMT_INCOME_TOTAL", "ext2_to_income")
    # _ratio(df, "EXT_SOURCE_3", "AMT_INCOME_TOTAL", "ext3_to_income")
    # _ratio(df, "EXT_SOURCE_1", "AMT_CREDIT", "ext1_to_credit")
    # _ratio(df, "EXT_SOURCE_2", "AMT_CREDIT", "ext2_to_credit")
    # _ratio(df, "EXT_SOURCE_3", "AMT_CREDIT", "ext3_to_credit")
    # _ratio(df, "EXT_SOURCE_1", "AMT_ANNUITY", "ext1_to_annuity")
    # _ratio(df, "EXT_SOURCE_2", "AMT_ANNUITY", "ext2_to_annuity")
    # _ratio(df, "EXT_SOURCE_3", "AMT_ANNUITY", "ext3_to_annuity")
    # _ratio(df, "EXT_SOURCE_1", "AMT_GOODS_PRICE", "ext1_to_goods")
    # _ratio(df, "EXT_SOURCE_2", "AMT_GOODS_PRICE", "ext2_to_goods")
    # _ratio(df, "EXT_SOURCE_3", "AMT_GOODS_PRICE", "ext3_to_goods")
    
    # df["ext_mean"] = df[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].mean(axis=1)
    # df["ext_minmax"] = df[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].max(axis=1) - df[["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]].min(axis=1)

    # Clean non-finite
    # df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df













# useless ratios
    # _diff(df, "AMT_INCOME_TOTAL", "AMT_CREDIT", "income_minus_credit")
    # _diff(df, "AMT_INCOME_TOTAL", "AMT_ANNUITY", "income_minus_annuity")
    # _diff(df, "AMT_GOODS_PRICE", "AMT_ANNUITY", "goods_minus_annuity")
    # _ratio(df, "bureau_total_debt", "AMT_INCOME_TOTAL", "bureau_debt_to_income")
    # _ratio(df, "AMT_INCOME_TOTAL", "CNT_CHILDREN", "income_per_child")
    # _ratio(df, "cc_total_payment", "AMT_CREDIT", "cc_payment_to_credit")
    # _ratio(df, "pos_instalments_overdue", "CNT_FAM_MEMBERS", "pos_overdue_per_family")
    # _ratio(df, "bureau_AMT_CREDIT_SUM_DEBT_SUM", "bureau_AMT_CREDIT_SUM_SUM", "bureau_debt_ratio")
    # _ratio(df, "bureau_AMT_CREDIT_SUM_OVERDUE_SUM", "bureau_AMT_CREDIT_SUM_SUM", "bureau_overdue_ratio")
    
    # df["credit_income_product"] = df["AMT_CREDIT"] * df["AMT_INCOME_TOTAL"]
    # df["income_sq"]  = df["AMT_INCOME_TOTAL"] ** 2
    # df["credit_sq"]  = df["AMT_CREDIT"] ** 2
    # df["annuity_sq"] = df["AMT_ANNUITY"] ** 2

        # _ratio(df, "DAYS_ID_PUBLISH", "DAYS_EMPLOYED", "id_to_employ_ratio") # ID renewal vs. job time
    # _ratio(df, "AMT_ANNUITY", "CNT_CHILDREN", "annuity_per_child")
    # _ratio(df, "AMT_GOODS_PRICE", "CNT_CHILDREN", "goods_per_child")
    # _ratio(df, "AMT_GOODS_PRICE", "AMT_INCOME_TOTAL","app_goods_to_income") # not tested yet
    # _ratio(df, "AMT_GOODS_PRICE", "AMT_ANNUITY", "goods_to_income")
    # _ratio(df, "AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS", "app_income_per_person")
    # _ratio(df, "AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS", "income_per_family_member")
    # _ratio(df, "AMT_CREDIT", "CNT_FAM_MEMBERS", "credit_per_family_member")
    # _ratio(df, "AMT_ANNUITY", "CNT_FAM_MEMBERS", "annuity_per_family_member")
    # _ratio(df, "AMT_GOODS_PRICE", "CNT_FAM_MEMBERS", "goods_per_family_member")
    # _ratio(df, "DAYS_EMPLOYED", "DAYS_BIRTH", "EMPLOY_TO_AGE_RATIO")
    # _ratio(df, "prev_AMT_APPLICATION_MEAN", "prev_AMT_CREDIT_MEAN", "prev_app_to_credit_ratio")
    # _ratio(df, "ins_DAYS_DELAY_MEAN", "ins_AMT_INSTALMENT_SUM", "ins_delay_per_amount")
    # _ratio(df, "cc_AMT_PAYMENT_TOTAL", "cc_AMT_DRAWINGS_CURRENT_SUM", "cc_repayment_ratio")
    # _ratio(df, "pos_CNT_INSTALMENT_FUTURE_SUM", "pos_CNT_INSTALMENT_SUM", "pos_future_ratio")
    # _ratio(df, "cc_AMT_BALANCE_MEAN", "AMT_INCOME_TOTAL", "cc_balance_to_income")
    # _ratio(df, "pos_CNT_INSTALMENT_MEAN", "AMT_ANNUITY", "pos_instalments_to_annuity")
    # _ratio(df, "bureau_AMT_CREDIT_SUM_DEBT_MEAN", "bureau_AMT_CREDIT_SUM_MEAN", "bureau_debt_to_credit")
    # _ratio(df, "bureau_AMT_CREDIT_SUM_OVERDUE_MEAN", "bureau_AMT_CREDIT_SUM_MEAN", "bureau_overdue_to_credit")
    # _ratio(df, "bureau_AMT_CREDIT_SUM_DEBT_MEAN", "bureau_AMT_CREDIT_SUM_OVERDUE_MEAN", "bureau_debt_to_overdue")
    # _ratio(df, "cc_AMT_DRAWINGS_CURRENT_SUM", "cc_AMT_CREDIT_LIMIT_ACTUAL_MEAN", "cc_drawings_to_limit")
    # _ratio(df, "cc_AMT_BALANCE_MEAN", "cc_AMT_CREDIT_LIMIT_ACTUAL_MEAN", "cc_balance_to_limit")
    # _ratio(df, "prev_AMT_PAYMENT_MEAN", "prev_AMT_APPLICATION_MEAN", "prev_payment_to_application") #not present 
    # _ratio(df, "prev_PAYMENT_DIFF_MEAN", "prev_AMT_APPLICATION_MEAN", "prev_diff_to_application") #not present
    # _ratio(df, "prev_PAYMENT_RATIO_MEAN", "prev_AMT_APPLICATION_MEAN", "prev_payment_ratio_scaled") #not present
    # _ratio(df, "pos_UNPAID_INS_PROP_RATIO_MEAN", "pos_CNT_INSTALMENT_MEAN", "pos_unpaid_to_instalments")
    # _ratio(df, "pos_SK_DPD_MEAN", "pos_CNT_INSTALMENT_MEAN", "pos_dpd_to_instalments")
    # _ratio(df, "bureau_AMT_CREDIT_SUM_DEBT_MEAN", "cc_AMT_BALANCE_MEAN", "bureau_debt_to_cc_balance")
    # _ratio(df, "prev_AMT_PAYMENT_MEAN", "cc_AMT_PAYMENT_TOTAL_SUM", "prev_to_cc_payment") #not present 
    # _ratio(df, "pos_CNT_INSTALMENT_MEAN", "cc_AMT_DRAWINGS_CURRENT_SUM", "pos_instalments_to_cc_drawings")
    # _ratio(df, "ins_DAYS_DELAY_STD", "ins_DAYS_DELAY_MEAN", "delay_volatility") # not present
    # _ratio(df, "cc_AMT_BALANCE_STD", "cc_AMT_BALANCE_MEAN", "cc_balance_volatility") # not present
    # _ratio(df, "prev_AMT_CREDIT_MEAN", "AMT_CREDIT", "historical_credit_to_current")
    # _ratio(df, "bureau_AMT_CREDIT_SUM_SUM", "AMT_CREDIT", "bureau_credit_to_current")
    
    # df["has_overdue"] = (df["bureau_AMT_CREDIT_SUM_OVERDUE_SUM"] > 0).astype(int)
    # df["has_credit_card"] = (df["cc_AMT_CREDIT_LIMIT_ACTUAL_MEAN"] > 0).astype(int)
    # df["has_pos_arrears"] = (df["pos_SK_DPD_MEAN"] > 0).astype(int)
    # df["flag_annuity_over_income"] = (df["AMT_ANNUITY"] > df["AMT_INCOME_TOTAL"]).astype(int)
    # df["flag_credit_over_goods"]   = (df["AMT_CREDIT"] > df["AMT_GOODS_PRICE"]).astype(int)
    # df["flag_many_children"]       = (df["CNT_CHILDREN"] > 2).astype(int)
    # df["flag_single_parent"]       = ((df["CNT_CHILDREN"] > 0) & (df["NAME_FAMILY_STATUS"] == "Single")).astype(int)
    # _ratio(df, "bureau_AMT_CREDIT_SUM_DEBT_SUM", "AMT_INCOME_TOTAL", "bureau_debt_to_income")
    # _ratio(df, "cc_AMT_PAYMENT_TOTAL", "AMT_CREDIT", "cc_payment_to_credit")
    # _ratio(df, "pos_CNT_INSTALMENT_FUTURE_SUM", "CNT_FAM_MEMBERS", "pos_future_instalments_per_person")

    # if _has(df, "AMT_GOODS_PRICE") and _has(df, "AMT_CREDIT"):    # “Downpayment” share (how much of goods price not covered by credit)
    #     df["app_downpayment_ratio"] = (df["AMT_GOODS_PRICE"] - df["AMT_CREDIT"]) / df["AMT_GOODS_PRICE"].replace({0: np.nan})
