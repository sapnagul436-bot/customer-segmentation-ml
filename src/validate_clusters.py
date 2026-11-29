from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "processed" / "customer_segments.csv"
)

features = [
    "Fresh", "Milk", "Grocery", "Frozen",
    "Detergents_Paper", "Delicassen"
]

X = df[features]

# Reduce the influence of extreme spending values
X_log = np.log1p(X)

# Standardize transformed features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_log)

for k in [2, 3]:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    print(f"\nK = {k}")
    print(
        "Silhouette:",
        round(silhouette_score(X_scaled, labels), 4)
    )
    print(
        "Davies-Bouldin:",
        round(davies_bouldin_score(X_scaled, labels), 4)
    )

    print("Customers per cluster:")
    print(pd.Series(labels).value_counts().sort_index())