import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'fraud_data.csv'))

# ── 1. Basic Info ──────────────────────────────────────────
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nFraud Distribution:")
print(df['fraud'].value_counts())
print(f"\nFraud Rate: {df['fraud'].mean()*100:.2f}%")

# ── 2. Statistical Summary ─────────────────────────────────
print("\nStatistical Summary:")
print(df.describe())

# ── 3. Fraud vs Non-Fraud comparison ──────────────────────
print("\nAverage values by Fraud label:")
print(df.groupby('fraud').mean(numeric_only=True).T)

# ── 4. Visualizations ─────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Healthcare Fraud Detection - EDA', fontsize=16, fontweight='bold')

features = ['num_claims', 'avg_claim_amount', 'num_patients',
            'num_procedures', 'chronic_condition_ratio', 'avg_patient_age']

for ax, feature in zip(axes.flatten(), features):
    df[df['fraud'] == 0][feature].hist(ax=ax, alpha=0.6, label='Legit', bins=40, color='steelblue')
    df[df['fraud'] == 1][feature].hist(ax=ax, alpha=0.6, label='Fraud', bins=40, color='crimson')
    ax.set_title(feature)
    ax.legend()

plt.tight_layout()
plt.savefig('notebooks/eda_distributions.png', dpi=150)
plt.show()
print("\nEDA plot saved to notebooks/eda_distributions.png")

# ── 5. Correlation Heatmap ─────────────────────────────────
plt.figure(figsize=(10, 8))
corr = df.drop('provider_id', axis=1).corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('notebooks/eda_correlation.png', dpi=150)
plt.show()
print("Correlation heatmap saved to notebooks/eda_correlation.png")