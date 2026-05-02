import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import shap
import matplotlib.pyplot as plt

# ── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Fraud Detector",
    page_icon="🏥",
    layout="wide"
)

# ── Load Model Artifacts ───────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

@st.cache_resource
def load_artifacts():
    with open(os.path.join(MODEL_DIR, 'fraud_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'feature_names.pkl'), 'rb') as f:
        feature_names = pickle.load(f)
    return model, scaler, feature_names

model, scaler, feature_names = load_artifacts()

# ── Helper: Build feature vector ───────────────────────────
def build_features(num_claims, avg_claim_amount, num_patients,
                   num_procedures, num_diagnoses, inpatient_claims,
                   outpatient_claims, unique_diagnosis_codes,
                   avg_patient_age, chronic_condition_ratio):
    claims_per_patient   = num_claims / (num_patients + 1)
    amount_per_claim     = avg_claim_amount / (num_claims + 1)
    procedures_per_claim = num_procedures / (num_claims + 1)
    inpatient_ratio      = inpatient_claims / (num_claims + 1)
    diagnosis_diversity  = unique_diagnosis_codes / (num_diagnoses + 1)

    return pd.DataFrame([{
        'num_claims': num_claims,
        'avg_claim_amount': avg_claim_amount,
        'num_patients': num_patients,
        'num_procedures': num_procedures,
        'num_diagnoses': num_diagnoses,
        'inpatient_claims': inpatient_claims,
        'outpatient_claims': outpatient_claims,
        'unique_diagnosis_codes': unique_diagnosis_codes,
        'avg_patient_age': avg_patient_age,
        'chronic_condition_ratio': chronic_condition_ratio,
        'claims_per_patient': claims_per_patient,
        'amount_per_claim': amount_per_claim,
        'procedures_per_claim': procedures_per_claim,
        'inpatient_ratio': inpatient_ratio,
        'diagnosis_diversity': diagnosis_diversity,
    }])

# ── UI ─────────────────────────────────────────────────────
st.title("🏥 Healthcare Claims Fraud Detector")
st.markdown("**AI-powered fraud detection for healthcare providers — Built with XGBoost + SHAP**")
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Provider Information")
    num_claims         = st.slider("Number of Claims", 1, 2000, 50)
    avg_claim_amount   = st.slider("Average Claim Amount ($)", 100, 10000, 500)
    num_patients       = st.slider("Number of Patients", 1, 500, 40)
    num_procedures     = st.slider("Number of Procedures", 1, 200, 10)
    num_diagnoses      = st.slider("Number of Diagnoses", 1, 50, 8)

with col2:
    st.subheader("🏨 Claims Breakdown")
    inpatient_claims        = st.slider("Inpatient Claims", 0, 500, 10)
    outpatient_claims       = st.slider("Outpatient Claims", 0, 1500, 40)
    unique_diagnosis_codes  = st.slider("Unique Diagnosis Codes", 1, 50, 6)
    avg_patient_age         = st.slider("Average Patient Age", 18, 100, 65)
    chronic_condition_ratio = st.slider("Chronic Condition Ratio", 0.0, 1.0, 0.3)

st.markdown("---")

if st.button("🔍 Analyze Provider", use_container_width=True):
    # Build + scale features
    input_df = build_features(
        num_claims, avg_claim_amount, num_patients,
        num_procedures, num_diagnoses, inpatient_claims,
        outpatient_claims, unique_diagnosis_codes,
        avg_patient_age, chronic_condition_ratio
    )
    input_scaled = scaler.transform(input_df)

    # Predict
    pred  = model.predict(input_scaled)[0]
    prob  = model.predict_proba(input_scaled)[0][1]

    # ── Result ─────────────────────────────────────────────
    st.markdown("## 🧾 Detection Result")
    res_col1, res_col2, res_col3 = st.columns(3)

    with res_col1:
        if pred == 1:
            st.error("🚨 FRAUD DETECTED")
        else:
            st.success("✅ LEGITIMATE PROVIDER")

    with res_col2:
        st.metric("Fraud Probability", f"{prob*100:.1f}%")

    with res_col3:
        risk = "🔴 High" if prob > 0.7 else "🟡 Medium" if prob > 0.4 else "🟢 Low"
        st.metric("Risk Level", risk)

    # ── SHAP Explanation ───────────────────────────────────
    st.markdown("### 🔬 Why did the model decide this?")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_scaled)

    fig, ax = plt.subplots(figsize=(10, 4))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_df.values[0],
            feature_names=feature_names
        ),
        show=False
    )
    plt.tight_layout()
    st.pyplot(fig)

    # ── Business Summary ───────────────────────────────────
    st.markdown("### 💼 Business Impact")
    b1, b2, b3 = st.columns(3)
    b1.metric("Estimated Claim Value", f"${avg_claim_amount * num_claims:,.0f}")
    b2.metric("Amount at Risk", f"${avg_claim_amount * num_claims:,.0f}" if pred == 1 else "$0")
    b3.metric("Recommended Action", "🚨 Investigate" if pred == 1 else "✅ Approve")

# ── Sidebar: Model Performance ─────────────────────────────
with st.sidebar:
    st.header("📊 Model Performance")
    st.metric("ROC-AUC Score", "0.9636")
    st.metric("Fraud Cases Caught", "178 / 200")
    st.metric("False Alarms", "4")
    st.metric("Estimated $ Saved", "$712,000")
    st.markdown("---")
    st.markdown("**Model:** XGBoost")
    st.markdown("**Explainability:** SHAP")
    st.markdown("**Imbalance Handling:** SMOTE")
    st.markdown("**Built by:** Bhanu teja Challa")