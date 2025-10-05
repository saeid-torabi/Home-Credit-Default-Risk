import numpy as np
import pandas as pd

# ========== Bureau Enriched (Bureau+BureauBalance) at SK_ID_CURR level ==========
def aggregate_bureau(bureau, bureau_balance):
    bb_agg = bureau_balance.groupby("SK_ID_BUREAU").agg(
        MONTHS_BALANCE_MIN=("MONTHS_BALANCE", "min"),
        MONTHS_BALANCE_MAX=("MONTHS_BALANCE", "max"),
        MONTHS_BALANCE_SIZE=("MONTHS_BALANCE", "size"),
        STATUS_NUNIQUE=("STATUS", "nunique"),
        STATUS_C=("STATUS", lambda x: (x == "C").sum()),  # Closed
        STATUS_0=("STATUS", lambda x: (x == "0").sum()),  # Paid
        STATUS_1=("STATUS", lambda x: (x == "1").sum()),  # DPD 1-30
        STATUS_2=("STATUS", lambda x: (x == "2").sum()),  # DPD 31-60
        STATUS_3=("STATUS", lambda x: (x == "3").sum()),  # DPD 61-90
        STATUS_4=("STATUS", lambda x: (x == "4").sum()),  # DPD 91–120
        STATUS_5=("STATUS", lambda x: (x == "5").sum()),  # DPD >120  
        STATUS_X=("STATUS", lambda x: (x == "X").sum())   # No DPD info
    ).reset_index()

    bureau = bureau.merge(bb_agg, on="SK_ID_BUREAU", how="left")

    num_agg = bureau.groupby("SK_ID_CURR").agg(
        CREDIT_ACTIVE_NUNIQUE=("CREDIT_ACTIVE", "nunique"),
        CREDIT_TYPE_NUNIQUE=("CREDIT_TYPE", "nunique"),
        AMT_CREDIT_SUM_MEAN=("AMT_CREDIT_SUM", "mean"),
        AMT_CREDIT_SUM_SUM=("AMT_CREDIT_SUM", "sum"),
        AMT_CREDIT_SUM_MAX=("AMT_CREDIT_SUM", "max"),
        AMT_CREDIT_SUM_DEBT_MEAN=("AMT_CREDIT_SUM_DEBT", "mean"),
        AMT_CREDIT_SUM_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
        AMT_CREDIT_SUM_OVERDUE_MEAN=("AMT_CREDIT_SUM_OVERDUE", "mean"),
        AMT_CREDIT_SUM_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        # AMT_CREDIT_SUM_OVERDUE_MIN=("AMT_CREDIT_SUM_OVERDUE", "min"), # mostly 0 and therefore have low signal
        AMT_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
        MONTHS_BALANCE_MIN_MIN=("MONTHS_BALANCE_MIN", "min"),
        MONTHS_BALANCE_MIN_MAX=("MONTHS_BALANCE_MIN", "max"),
        MONTHS_BALANCE_SIZE_SUM=("MONTHS_BALANCE_SIZE", "sum"),
        MONTHS_BALANCE_SIZE_MAX=("MONTHS_BALANCE_SIZE", "max"),
        STATUS_0_SUM=("STATUS_0", "sum"),
        STATUS_1_SUM=("STATUS_1", "sum"),
        STATUS_2_SUM=("STATUS_2", "sum"),
        STATUS_3_SUM=("STATUS_3", "sum"),
        STATUS_4_SUM=("STATUS_4", "sum"),
        # STATUS_C_SUM=("STATUS_C", "sum"), # correlates strongly with number of credits
        STATUS_X_SUM=("STATUS_X", "sum"),
        STATUS_NUNIQUE_MEAN=("STATUS_NUNIQUE", "mean"),
    )

    return num_agg.add_prefix("bureau_").reset_index()


# ========== [Ins to Prev]to SK_ID_CURR level ==========

def aggregate_installments(ins, prev):
    ins["PAYMENT_DIFF"] = ins["AMT_PAYMENT"] - ins["AMT_INSTALMENT"]
    ins["PAYMENT_RATIO"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"].replace(0, np.nan)
    ins["DAYS_DELAY"] = ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]

    prev_agg = ins.groupby("SK_ID_PREV").agg(
        AMT_INSTALMENT_SUM=("AMT_INSTALMENT", "sum"),
        AMT_INSTALMENT_MEAN=("AMT_INSTALMENT", "mean"),
        AMT_PAYMENT_SUM=("AMT_PAYMENT", "sum"),
        AMT_PAYMENT_MEAN=("AMT_PAYMENT", "mean"),
        PAYMENT_DIFF_MEAN=("PAYMENT_DIFF", "mean"),
        PAYMENT_RATIO_MEAN=("PAYMENT_RATIO", "mean"),
        PAYMENT_RATIO_MAX=("PAYMENT_RATIO", "max"),
        PAYMENT_RATIO_MIN=("PAYMENT_RATIO", "min"),
        DAYS_DELAY_MEAN=("DAYS_DELAY", "mean"),
        DAYS_DELAY_MAX=("DAYS_DELAY", "max"),
        DAYS_DELAY_MIN=("DAYS_DELAY", "min"),
    ).reset_index()
    prev = prev.merge(prev_agg, on="SK_ID_PREV", how="left")

    # Helpful ratio
    prev["CREDIT_TO_APPLICATION_RATIO"] = (
        prev["AMT_CREDIT"] / prev["AMT_APPLICATION"].replace(0, np.nan)
    )
    num_agg = prev.groupby("SK_ID_CURR").agg(
        AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        AMT_APPLICATION_MAX=("AMT_APPLICATION", "max"),
        AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        AMT_CREDIT_MAX=("AMT_CREDIT", "max"),
        CREDIT_TO_APPLICATION_RATIO_MEAN=("CREDIT_TO_APPLICATION_RATIO", "mean"),
        DAYS_DECISION_MEAN=("DAYS_DECISION", "mean"),
        DAYS_DECISION_MIN=("DAYS_DECISION", "min"),
        DAYS_DECISION_MAX=("DAYS_DECISION", "max"),
        ins_AMT_INSTALMENT_SUM_MEAN=("AMT_INSTALMENT_SUM", "sum"),
        ins_AMT_PAYMENT_SUM_TOTAL=("AMT_PAYMENT_SUM", "sum"),
        ins_AMT_PAYMENT_SUM_MEAN=("AMT_PAYMENT_SUM", "mean"),
        ins_DAYS_DELAY_MEAN_AVERAGE=("DAYS_DELAY_MEAN", "mean"),
        ins_DAYS_DELAY_MAX_MEAN=("DAYS_DELAY_MAX", "mean"),
        ins_DAYS_DELAY_MIN_MEAN=("DAYS_DELAY_MIN", "mean"),
    ).reset_index()

    # Categorical aggregations (contract status frequency)
    cat_agg = pd.get_dummies(prev[["SK_ID_CURR", "NAME_CONTRACT_STATUS"]], dummy_na=False)
    cat_agg = cat_agg.groupby("SK_ID_CURR").sum().reset_index()

    # Merge numeric + categorical features
    out = num_agg.merge(cat_agg, on="SK_ID_CURR", how="left")

    out = out.add_prefix("prev_")
    out.rename(columns={"prev_SK_ID_CURR": "SK_ID_CURR"}, inplace=True)
    return out


# ========== Credit Card to SK_ID_CURR level ==========
def aggregate_cc(cc):   
    # Helpful ratios
    cc["UTILIZATION_RATIO"] = (
        cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan))
    cc["REPAYMENT_RATIO"] = (
        cc["AMT_PAYMENT_TOTAL_CURRENT"] / cc["AMT_DRAWINGS_CURRENT"].replace(0, np.nan))

    num_agg = cc.groupby("SK_ID_CURR").agg(
        AMT_BALANCE_MEAN=("AMT_BALANCE", "mean"),
        AMT_BALANCE_MAX=("AMT_BALANCE", "max"),
        AMT_TOTAL_RECEIVABLE_MEAN=("AMT_TOTAL_RECEIVABLE", "mean"),
        AMT_CREDIT_LIMIT_ACTUAL_MEAN=("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
        AMT_CREDIT_LIMIT_ACTUAL_MAX=("AMT_CREDIT_LIMIT_ACTUAL", "max"),
        AMT_DRAWINGS_CURRENT_SUM=("AMT_DRAWINGS_CURRENT", "sum"),
        AMT_PAYMENT_TOTAL_SUM=("AMT_PAYMENT_TOTAL_CURRENT", "sum"),
        CNT_DRAWINGS_POS_SUM=("CNT_DRAWINGS_POS_CURRENT", "sum"),
        CNT_DRAWINGS_ATM_SUM=("CNT_DRAWINGS_ATM_CURRENT", "sum"),
        SK_DPD_MAX=("SK_DPD", "max"),
        SK_DPD_MEAN=("SK_DPD", "mean"),
        SK_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
        SK_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
        UTILIZATION_RATIO_MEAN=("UTILIZATION_RATIO", "mean"),
        UTILIZATION_RATIO_MAX=("UTILIZATION_RATIO", "max"),
        REPAYMENT_RATIO_MEAN=("REPAYMENT_RATIO", "mean"),
        REPAYMENT_RATIO_MIN=("REPAYMENT_RATIO", "min"),
    )
    return num_agg.add_prefix("cc_").reset_index()


# ========== POS_CASH_balance to SK_ID_CURR ==========
def aggregate_pos(pos):
    # Helpful ratios
    pos["UNPAID_INS_PROP_RATIO"] = (
        pos["CNT_INSTALMENT_FUTURE"] / pos["CNT_INSTALMENT"].replace(0, np.nan))

    num_agg = pos.groupby("SK_ID_CURR").agg(
        MONTHS_BALANCE_MIN=("MONTHS_BALANCE", "min"),
        MONTHS_BALANCE_MAX=("MONTHS_BALANCE", "max"),
        MONTHS_BALANCE_SIZE=("MONTHS_BALANCE", "size"),
        CNT_INSTALMENT_SUM=("CNT_INSTALMENT", "sum"),
        CNT_INSTALMENT_MEAN=("CNT_INSTALMENT", "mean"),
        CNT_INSTALMENT_FUTURE_SUM=("CNT_INSTALMENT_FUTURE", "sum"),
        CNT_INSTALMENT_FUTURE_MEAN=("CNT_INSTALMENT_FUTURE", "mean"),
        SK_DPD_MAX=("SK_DPD", "max"),   # max days past due
        SK_DPD_MEAN=("SK_DPD", "mean"),
        SK_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
        SK_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
        UNPAID_INS_PROP_RATIO_MEAN=("UNPAID_INS_PROP_RATIO", "mean"),
        UNPAID_INS_PROP_RATIO_MAX=("UNPAID_INS_PROP_RATIO", "max")
    )
    return num_agg.add_prefix("pos_").reset_index()
