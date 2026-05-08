# 🏥 Healthcare Claims Fraud Detection

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)](https://frauddetectionbyteja.streamlit.app/)

An end-to-end Machine Learning system to detect fraudulent healthcare providers using XGBoost and SHAP explainability — deployed as an interactive web app.

---

## 🚀 Live Demo
👉 **[https://frauddetectionbyteja.streamlit.app/](https://frauddetectionbyteja.streamlit.app/)**

> Open the app · adjust the sliders · hit Analyze Provider · see instant fraud prediction with SHAP explanation.

---

Healthcare fraud costs the industry **billions annually**. This system helps insurers and healthcare platforms like Onsurity automatically flag suspicious providers before claims are processed.

---

## 📊 Results

| Metric | Score |
|--------|-------|
| ROC-AUC | **0.9636** |
| Fraud Cases Caught | **178 / 200 (89%)** |
| False Alarms | **4** |
| Estimated Money Saved | **$712,000** |

---

## 🏗️ Project Architecture
healthcare-fraud-detection/
├── data/
│   ├── generate_data.py        # Synthetic data generation
│   └── fraud_data.csv          # Generated dataset (10,000 providers)
├── notebooks/
│   ├── eda.py                  # Exploratory Data Analysis
│   ├── evaluation.py           # Model evaluation + business impact
│   └── *.png                   # Generated plots
├── src/
│   └── train.py                # Preprocessing + model training
├── models/
│   ├── fraud_model.pkl         # Trained XGBoost model
│   └── scaler.pkl              # Feature scaler
├── app.py                      # Streamlit web app
└── requirements.txt

---

## 🔬 Technical Approach

### Data & Features
- Synthetic dataset of **10,000 healthcare providers**
- **15 features** including engineered ratios:
  - `claims_per_patient` — unusually high = red flag
  - `amount_per_claim` — inflated amounts = fraud signal
  - `inpatient_ratio` — abnormal inpatient vs outpatient ratio

### ML Pipeline
- **SMOTE** — handles class imbalance (10% fraud rate)
- **XGBoost** — gradient boosted trees, industry standard for tabular fraud detection
- **SHAP** — explains every prediction (critical for healthcare compliance)

### Why XGBoost?
- Handles non-linear relationships in claims data
- Robust to outliers (fraudsters intentionally create outliers)
- Fast inference — suitable for real-time claim screening

---

## 🚀 Run Locally

```bash
# Clone the repo
git clone https://github.com/yourusername/healthcare-fraud-detection.git
cd healthcare-fraud-detection

# Install dependencies
pip install -r requirements.txt

# Generate dataset
python data/generate_data.py

# Train model
python src/train.py

# Launch app
streamlit run app.py
```

---

## 💡 Key Learnings
- Fraud detection is fundamentally an **imbalanced classification problem**
- **Recall matters more than accuracy** — missing fraud is more costly than false alarms
- **Explainability (SHAP) is non-negotiable** in healthcare ML — black box models aren't trusted
- Business framing ($ saved) communicates model value better than accuracy metrics alone

---

## 🛠️ Tech Stack
`Python` `XGBoost` `SHAP` `Scikit-learn` `SMOTE` `Streamlit` `Pandas` `NumPy`
