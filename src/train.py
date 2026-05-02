import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'fraud_data.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 1. Load Data ───────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")

# ── 2. Drop non-feature columns ────────────────────────────
df = df.drop(columns=['provider_id'])

# ── 3. Feature Engineering ─────────────────────────────────
print("\nEngineering features...")
df['claims_per_patient']    = df['num_claims'] / (df['num_patients'] + 1)
df['amount_per_claim']      = df['avg_claim_amount'] / (df['num_claims'] + 1)
df['procedures_per_claim']  = df['num_procedures'] / (df['num_claims'] + 1)
df['inpatient_ratio']       = df['inpatient_claims'] / (df['num_claims'] + 1)
df['diagnosis_diversity']   = df['unique_diagnosis_codes'] / (df['num_diagnoses'] + 1)

print(f"Total features: {df.shape[1] - 1}")

# ── 4. Split features and target ───────────────────────────
X = df.drop(columns=['fraud'])
y = df['fraud']

# ── 5. Train/Test Split ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ── 6. Handle Class Imbalance with SMOTE ──────────────────
print("\nApplying SMOTE to handle class imbalance...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"After SMOTE — Fraud: {y_train_res.sum()} | Legit: {(y_train_res==0).sum()}")

# ── 7. Scale Features ──────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled  = scaler.transform(X_test)

# ── Save scaler + feature names ───────────────────────────
with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

with open(os.path.join(MODEL_DIR, 'feature_names.pkl'), 'wb') as f:
    pickle.dump(list(X.columns), f)

print("\nPreprocessing complete! ✅")
print("Feature names saved.")
print("Scaler saved.")

# ── 8. Train XGBoost Model ─────────────────────────────────
print("\nTraining XGBoost model...")
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=1,
    use_label_encoder=False,
    eval_metric='auc',
    random_state=42
)

model.fit(
    X_train_scaled, y_train_res,
    eval_set=[(X_test_scaled, y_test)],
    verbose=50
)

# ── 9. Evaluate Model ──────────────────────────────────────
print("\n── Model Evaluation ──────────────────────────────")
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))

roc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC Score: {roc:.4f}")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# ── 10. SHAP Explainability ────────────────────────────────
print("\nGenerating SHAP explainability plots...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

# Summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_test_scaled,
    feature_names=list(X.columns),
    show=False
)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'notebooks', 'shap_summary.png'), dpi=150, bbox_inches='tight')
print("SHAP summary plot saved!")

# Bar plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_test_scaled,
    feature_names=list(X.columns),
    plot_type='bar',
    show=False
)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'notebooks', 'shap_bar.png'), dpi=150, bbox_inches='tight')
print("SHAP bar plot saved!")

# ── 11. Save Model ─────────────────────────────────────────
with open(os.path.join(MODEL_DIR, 'fraud_model.pkl'), 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved! ✅")
print(f"ROC-AUC: {roc:.4f}")
print("\nTraining complete! 🎉")