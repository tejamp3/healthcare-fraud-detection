import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# ── Paths ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# ── Load model + scaler ────────────────────────────────────
with open(os.path.join(MODEL_DIR, 'fraud_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

with open(os.path.join(MODEL_DIR, 'feature_names.pkl'), 'rb') as f:
    feature_names = pickle.load(f)

# ── Reload test data ───────────────────────────────────────
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'fraud_data.csv'))
df = df.drop(columns=['provider_id'])

df['claims_per_patient']   = df['num_claims'] / (df['num_patients'] + 1)
df['amount_per_claim']     = df['avg_claim_amount'] / (df['num_claims'] + 1)
df['procedures_per_claim'] = df['num_procedures'] / (df['num_claims'] + 1)
df['inpatient_ratio']      = df['inpatient_claims'] / (df['num_claims'] + 1)
df['diagnosis_diversity']  = df['unique_diagnosis_codes'] / (df['num_diagnoses'] + 1)

X = df.drop(columns=['fraud'])
y = df['fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_test_scaled = scaler.transform(X_test)
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# ── 1. Confusion Matrix Plot ───────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Legit', 'Fraud'],
            yticklabels=['Legit', 'Fraud'])
plt.title('Confusion Matrix', fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'notebooks', 'confusion_matrix.png'), dpi=150)
print("Confusion matrix saved!")

# ── 2. ROC Curve ───────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='crimson', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — Fraud Detection Model', fontweight='bold')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'notebooks', 'roc_curve.png'), dpi=150)
print("ROC curve saved!")

# ── 3. Business Impact Summary ─────────────────────────────
tn, fp, fn, tp = cm.ravel()
avg_fraud_amount = 4000  # assumed avg fraud claim in USD

caught_fraud      = tp
missed_fraud      = fn
false_alarms      = fp
money_saved       = caught_fraud * avg_fraud_amount
money_lost        = missed_fraud * avg_fraud_amount

print("\n" + "="*50)
print("       BUSINESS IMPACT SUMMARY")
print("="*50)
print(f"  Total Test Cases        : {len(y_test)}")
print(f"  Fraud Cases Caught      : {caught_fraud} ✅")
print(f"  Fraud Cases Missed      : {missed_fraud} ❌")
print(f"  False Alarms            : {false_alarms} ⚠️")
print(f"  Estimated Money Saved   : ${money_saved:,}")
print(f"  Estimated Money at Risk : ${money_lost:,}")
print("="*50)