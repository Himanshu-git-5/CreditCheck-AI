"""
CreditCheck AI - Streamlit app
Uses the models saved from the notebook (creditcheck_models.pkl).
Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CreditCheck AI", page_icon="💳", layout="wide")


@st.cache_resource
def load_artifacts():
    return joblib.load("creditcheck_models.pkl")


art = load_artifacts()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Repeats the notebook's steps: label encoding -> one-hot -> feature engineering -> scaling."""
    df = df.copy()

    # Label encoding (same alphabetical mapping as LabelEncoder)
    for col, mapping in art["label_maps"].items():
        df[col] = df[col].map(mapping)

    # One-hot encoding with the fitted encoder
    cols = art["ohe_cols"]
    encoded = pd.DataFrame(art["ohe"].transform(df[cols]),
                           columns=art["ohe"].get_feature_names_out(cols), index=df.index)
    df = pd.concat([df.drop(columns=cols), encoded], axis=1)

    # Feature engineering
    df["Loan_to_AppIncome"] = df["Loan_Amount"] / df["Applicant_Income"]
    df["Loan_to_Income"] = df["Loan_Amount"] / (df["Applicant_Income"] + df["Coapplicant_Income"])
    df["CS_x_DTI"] = df["Credit_Score"] * (1 - df["DTI_Ratio"])
    df["Good_Credit"] = (df["Credit_Score"] >= 650).astype(int)
    df["Low_DTI"] = (df["DTI_Ratio"] <= 0.40).astype(int)
    df["Affordable_Loan"] = (df["Loan_to_AppIncome"] <= 4.5).astype(int)
    df["Passes_All"] = df["Good_Credit"] * df["Low_DTI"] * df["Affordable_Loan"]

    # Same column order as training, then scale
    df = df.reindex(columns=art["feature_columns"], fill_value=0)
    return art["scaler"].transform(df)


# ---------------- Sidebar: model choice ----------------
with st.sidebar:
    st.header("⚙️ Model")
    model_name = st.radio("Choose a model", list(art["models"].keys()))
    model = art["models"][model_name]

    st.subheader("Test-set performance")
    m = art["metrics"][model_name]
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['Accuracy']:.1%}")
    c2.metric("Precision", f"{m['Precision']:.1%}")
    c1.metric("Recall", f"{m['Recall']:.1%}")
    c2.metric("F1", f"{m['F1']:.1%}")

    with st.expander("Compare both models"):
        st.dataframe(pd.DataFrame(art["metrics"]).T.style.format("{:.1%}"))

    st.divider()
    st.info("Educational demo trained on a 1,000-row synthetic dataset. "
            "Not for real lending decisions.")

# ---------------- Header ----------------
st.title("💳 CreditCheck AI")
st.caption(f"Loan approval prediction · using **{model_name}**")

tab_single, tab_batch = st.tabs(["Single applicant", "Batch (CSV upload)"])

# ---------------- Single prediction ----------------
with tab_single:
    with st.form("applicant"):
        st.subheader("Applicant details")
        a, b, c = st.columns(3)

        with a:
            st.markdown("**Personal**")
            age = st.number_input("Age", 18, 75, 35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital = st.selectbox("Marital status", ["Married", "Single"])
            dependents = st.selectbox("Dependents", [0, 1, 2, 3])
            education = st.selectbox("Education level", ["Graduate", "Not Graduate"])
            area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])

        with b:
            st.markdown("**Employment & finances**")
            employment = st.selectbox("Employment status",
                                      ["Salaried", "Self-employed", "Contract", "Unemployed"])
            employer = st.selectbox("Employer category",
                                    ["Private", "Government", "MNC", "Business", "Unemployed"])
            app_income = st.number_input("Applicant income", 1, 100_000, 10_000, step=500)
            co_income = st.number_input("Co-applicant income", 0, 100_000, 5_000, step=500)
            savings = st.number_input("Savings", 0, 500_000, 10_000, step=500)
            existing = st.selectbox("Existing loans", [0, 1, 2, 3, 4])

        with c:
            st.markdown("**Credit & loan**")
            credit = st.slider("Credit score", 300, 900, 680)
            dti = st.slider("Debt-to-income ratio", 0.0, 1.0, 0.30, 0.01)
            loan_amt = st.number_input("Loan amount", 1_000, 500_000, 20_000, step=1_000)
            loan_term = st.selectbox("Loan term (months)", [12, 24, 36, 48, 60, 72, 84], index=4)
            purpose = st.selectbox("Loan purpose", ["Personal", "Car", "Business", "Home", "Education"])
            collateral = st.number_input("Collateral value", 0, 1_000_000, 25_000, step=1_000)

        submitted = st.form_submit_button("Check eligibility", type="primary",
                                          use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "Applicant_Income": app_income, "Coapplicant_Income": co_income,
            "Employment_Status": employment, "Age": age, "Marital_Status": marital,
            "Dependents": dependents, "Credit_Score": credit, "Existing_Loans": existing,
            "DTI_Ratio": dti, "Savings": savings, "Collateral_Value": collateral,
            "Loan_Amount": loan_amt, "Loan_Term": loan_term, "Loan_Purpose": purpose,
            "Property_Area": area, "Education_Level": education, "Gender": gender,
            "Employer_Category": employer,
        }])

        X = preprocess(row)
        prob = model.predict_proba(X)[0, 1]
        approved = model.predict(X)[0] == 1

        st.divider()
        left, right = st.columns([1, 2])
        with left:
            if approved:
                st.success("### ✅ Likely APPROVED")
            else:
                st.error("### ❌ Likely REJECTED")
            st.metric("Approval probability", f"{prob:.1%}")
            st.progress(float(prob))

            # What the other model says
            other = [n for n in art["models"] if n != model_name][0]
            other_prob = art["models"][other].predict_proba(X)[0, 1]
            st.caption(f"{other} would give {other_prob:.1%}")

        with right:
            st.markdown("**Eligibility checks** (rules found in EDA)")
            ratio = loan_amt / app_income
            checks = [
                ("Credit score ≥ 650", credit >= 650, f"{credit}"),
                ("DTI ratio ≤ 0.40", dti <= 0.40, f"{dti:.2f}"),
                ("Loan ≤ 4.5× applicant income", ratio <= 4.5, f"{ratio:.2f}×"),
            ]
            for label, ok, val in checks:
                st.write(f"{'✅' if ok else '⚠️'} {label} — your value: **{val}**")

# ---------------- Batch prediction ----------------
with tab_batch:
    st.subheader("Score many applicants at once")
    st.write("Upload a CSV with the same columns as `loan_approval_data.csv` "
             "(`Applicant_ID` and `Loan_Approved` are optional). Rows must have no missing values.")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        df = pd.read_csv(file)
        inputs = df.drop(columns=["Applicant_ID", "Loan_Approved"], errors="ignore")
        try:
            probs = model.predict_proba(preprocess(inputs))[:, 1]
        except Exception as e:
            st.error(f"Couldn't score this file: {e}")
        else:
            out = df.copy()
            out["Approval_Probability"] = probs.round(3)
            out["Prediction"] = ["Yes" if p >= 0.5 else "No" for p in probs]
            k1, k2 = st.columns(2)
            k1.metric("Applicants", len(out))
            k2.metric("Predicted approvals", f"{(out['Prediction'] == 'Yes').mean():.1%}")
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False),
                               "predictions.csv", "text/csv")
