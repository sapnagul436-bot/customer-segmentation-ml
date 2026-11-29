from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent

features = [
    "Fresh", "Milk", "Grocery", "Frozen",
    "Detergents_Paper", "Delicassen"
]

df = pd.read_csv(
    ROOT / "data/raw/extracted/Wholesale customers data.csv"
)

X = df[features]

if X.isna().any().any() or (X < 0).any().any():
    raise ValueError("Missing or negative spending values found.")

X_log = np.log1p(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_log)

processed = pd.DataFrame(
    X_scaled, columns=features
)

processed.to_csv(
    ROOT / "data/processed/scaled_customers_k2.csv",
    index=False
)

joblib.dump(
    scaler,
    ROOT / "models/customer_scaler_k2.joblib"
)

print("Processed shape:", processed.shape)
print("Log-transformed and scaled data saved.")