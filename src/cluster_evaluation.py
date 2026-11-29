
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path

Path("outputs/figures").mkdir(parents=True, exist_ok=True)

# Load scaled data
X = pd.read_csv("data/processed/scaled_customers.csv")

inertia_values = []
silhouette_values = []
cluster_range = range(2, 11)

for k in cluster_range:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)

    inertia_values.append(model.inertia_)
    silhouette_values.append(silhouette_score(X, labels))

    print(
        f"K={k} | Inertia={model.inertia_:.2f} "
        f"| Silhouette Score={silhouette_values[-1]:.4f}"
    )

# Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(list(cluster_range), inertia_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(list(cluster_range))
plt.tight_layout()
plt.savefig("outputs/figures/elbow_method.png", dpi=300)
plt.close()

# Silhouette Score
plt.figure(figsize=(8, 5))
plt.plot(list(cluster_range), silhouette_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score for Different K Values")
plt.xticks(list(cluster_range))
plt.tight_layout()
plt.savefig("outputs/figures/silhouette_scores.png", dpi=300)
plt.close()

print("\nCluster evaluation completed.")
print("Both evaluation charts saved in outputs/figures/")
