from pathlib import Path
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

ROOT = Path(__file__).resolve().parent.parent

X = pd.read_csv(
    ROOT / "data/processed/scaled_customers_k2.csv"
)

df = pd.read_csv(
    ROOT / "data/raw/extracted/Wholesale customers data.csv"
)

if len(X) != len(df):
    raise ValueError("Processed and original row counts differ.")

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X)
labels = df["Cluster"]

joblib.dump(
    kmeans,
    ROOT / "models/customer_kmeans_model_k2.joblib"
)

df.to_csv(
    ROOT / "data/processed/customer_segments_k2.csv",
    index=False
)

print("FINAL MODEL: LOG-TRANSFORMED K-MEANS")
print("Clusters:", 2)
print("Silhouette:", round(silhouette_score(X, labels), 4))
print("Davies-Bouldin:", round(davies_bouldin_score(X, labels), 4))
print("Calinski-Harabasz:",
      round(calinski_harabasz_score(X, labels), 2))

print("\nCUSTOMERS PER CLUSTER")
print(labels.value_counts().sort_index())

print("\nK=2 MODEL SAVED SUCCESSFULLY")