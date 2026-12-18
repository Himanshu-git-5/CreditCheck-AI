# 💳 CreditCheck AI — Loan Approval Predictor

A machine learning web app that predicts whether a loan application is likely to be approved, built with scikit-learn and Streamlit.

**🔗 Live demo:** [https://creditcheck-ai-apppytfdb7epvozscdxxnvu.streamlit.app/](https://creditcheck-ai-apppytfdb7epvozscdxxnvu.streamlit.app/)

## Overview

Using a dataset of 1,000 loan applications (20 columns, ~5% missing values), I cleaned the data, explored which factors drive approval, engineered features that capture lender rules, and trained and compared classification models. The best models are served through an interactive Streamlit app.

## Key findings from EDA

- **Credit score** is the strongest single predictor of approval (correlation 0.45).
- Approval follows **hard cutoffs** rather than smooth trends:
  - No applicant with a credit score below ~650 was approved
  - No applicant with a debt-to-income ratio above ~0.43 was approved
  - Only 3% were approved when the loan was more than 4.5× the applicant's income

## Approach

1. **Data cleaning:** mean imputation for numeric columns and most-frequent imputation for categorical columns
2. **Encoding:** label encoding for ordinal-like columns and one-hot encoding for nominal columns
3. **Feature engineering:** 7 new features, including loan-to-income ratios, a credit × free-income score, and binary eligibility flags based on the cutoffs above
4. **Modeling:** Logistic Regression, Gaussian Naive Bayes and KNN, with standard scaling and an 80/20 train-test split

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 88.5% | 82.8% | 78.7% | 80.7% |
| Naive Bayes (baseline) | 87.0% | 80.7% | 75.4% | 78.0% |
| KNN (baseline) | 75.0% | 62.2% | 45.9% | 52.8% |
| **Logistic Regression + engineered features** | **93.0%** | 82.2% | **98.4%** | **89.6%** |
| **Naive Bayes + engineered features** | **93.0%** | 82.2% | **98.4%** | **89.6%** |

Feature engineering raised recall from 78.7% to 98.4% and F1 from 80.7% to 89.6%.

## App features

- Choose between Logistic Regression and Naive Bayes, and compare their metrics
- Enter one applicant's details to get a prediction, an approval probability and eligibility checks
- Upload a CSV to score many applicants at once and download the results

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain the models, run `creditcheck_ai.ipynb` top to bottom. The last cell saves `creditcheck_models.pkl`.

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit

## Project structure

```
├── app.py                    # Streamlit app
├── creditcheck_ai.ipynb      # EDA, feature engineering, model training
├── creditcheck_models.pkl    # Saved models, scaler and encoders
├── loan_approval_data.csv    # Dataset
├── requirements.txt
└── README.md
```

> Educational project on a synthetic dataset. Not for real lending decisions.
#
