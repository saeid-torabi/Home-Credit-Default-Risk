# Home Credit Default Risk

This repository contains my **personal project** exploring financial and credit risk modeling.  
It is based on the [Kaggle Home Credit Default Risk Competition](https://www.kaggle.com/c/home-credit-default-risk).  
The objective is to predict the probability that a client will default on a loan, using data from loan applications, previous credits, bureau records, and installment histories.  

---

## 📌 Project Motivation
This is a personal learning project where I aim to:
- Get acquainted with **financial risk modeling** and **credit scoring techniques**.
- Practice **data cleaning, feature engineering, and imputation strategies**.
- Experiment with **machine learning models** such as LightGBM and Logistic Regression.
- Gain hands-on experience with **large, real-world datasets**.

---

## 📂 Dataset
The dataset is provided by Home Credit through Kaggle and includes:
- `application_{train|test}.csv`: Main loan application records.
- `bureau.csv` and `bureau_balance.csv`: Credit bureau history of clients.
- `previous_application.csv`: Previous loan applications.
- `POS_CASH_balance.csv`, `installments_payments.csv`, `credit_card_balance.csv`: Repayment and credit card history.
- `sample_submission.csv`: Template for Kaggle submissions.

*(Data is not included in this repository; it can be downloaded directly from Kaggle.)*

---

## 🔧 Preprocessing
Key steps in data preparation:
- Handling missing values with domain-driven imputation rules.
- Adding **missing-value indicator flags** where relevant.
- Aggregating auxiliary datasets (`bureau`, `previous_application`, etc.) at the client level.
- Feature engineering ratios and statistical aggregations.
- Ensuring consistent merging across all datasets using `SK_ID_CURR`.

---

## 🤖 Models
The following models are implemented:
- **LightGBM Classifier** (primary model with early stopping and AUC evaluation).
- **Logistic Regression** (baseline comparison).
- (Planned) Additional models for benchmarking.

---

## 📊 Results
- Baseline Logistic Regression provides a quick benchmark.
- LightGBM yields strong performance on AUC (results may vary depending on preprocessing choices).  
*(Exact results and leaderboard submissions are work-in-progress.)*

---

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Home-Credit-Default-Risk.git
   cd Home-Credit-Default-Risk

2.	Install dependencies:
    pip install -r requirements.txt

3.	Place Kaggle dataset CSV files in the csv/ folder.

4.	Open and run the Jupyter notebook:
    jupyter notebook home_credit_default_risk.ipynb


📖 Acknowledgments
	• Kaggle Home Credit Default Risk Competition
	• Home Credit for providing a rich dataset to explore real-world credit risk.

⸻

⚠️ Disclaimer

This project is for personal learning purposes only and should not be used for production or financial decision-making.