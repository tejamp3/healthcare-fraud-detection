import pandas as pd
import numpy as np

np.random.seed(42)
n = 10000

df = pd.DataFrame({
    'provider_id': [f'PRV{i:05d}' for i in range(n)],
    'num_claims': np.random.randint(1, 500, n).astype(float),
    'avg_claim_amount': np.random.exponential(500, n),
    'num_patients': np.random.randint(1, 200, n).astype(float),
    'num_procedures': np.random.randint(1, 50, n).astype(float),
    'num_diagnoses': np.random.randint(1, 20, n).astype(float),
    'inpatient_claims': np.random.randint(0, 100, n).astype(float),
    'outpatient_claims': np.random.randint(0, 400, n).astype(float),
    'unique_diagnosis_codes': np.random.randint(1, 15, n).astype(float),
    'avg_patient_age': np.random.normal(65, 15, n).clip(18, 100),
    'chronic_condition_ratio': np.random.uniform(0, 1, n),
    'fraud': 0
})

# Inject fraud patterns (~10% fraud)
fraud_idx = np.random.choice(n, size=int(n * 0.10), replace=False)
df.loc[fraud_idx, 'num_claims'] *= np.random.uniform(2, 5, len(fraud_idx))
df.loc[fraud_idx, 'avg_claim_amount'] *= np.random.uniform(3, 8, len(fraud_idx))
df.loc[fraud_idx, 'num_procedures'] *= np.random.uniform(2, 4, len(fraud_idx))
df.loc[fraud_idx, 'fraud'] = 1

df.to_csv('fraud_data.csv', index=False)
print(f"Dataset created: {len(df)} rows, {int(df['fraud'].sum())} fraud cases")