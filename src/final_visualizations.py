
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "customer_segments_k2.csv"
OUTPUT_DIR = ROOT / "outputs" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Spending features
FEATURES = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen"
]

# Load final clustered dataset
df = pd.read_csv(DATA_PATH)

if "Cluster" not in df.columns:
    raise ValueError("Cluster column is missing from the dataset.")

if not all(feature in df.columns for feature in FEATURES):
    raise ValueError("One or more spending columns are missing.")

# Calculate cluster statistics
cluster_counts = df["Cluster"].value_counts().sort_index()
cluster_means = df.groupby("Cluster")[FEATURES].mean()

# Professional plot settings
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120


# 1. Cluster Distribution
plt.figure()

plt.pie(
    cluster_counts,
    labels=[f"Cluster {cluster}" for cluster in cluster_counts.index],
    autopct="%1.1f%%",
    startangle=90,
    explode=[0.03] * len(cluster_counts),
    wedgeprops={"edgecolor": "white"}
)

plt.title("Customer Distribution by Cluster", fontsize=15, weight="bold")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cluster_distribution_k2.png",
    bbox_inches="tight"
)
plt.close()


# 2. Average Spending by Cluster
plt.figure(figsize=(12, 6))

cluster_means.T.plot(
    kind="bar",
    ax=plt.gca(),
    width=0.8
)

plt.yscale("log")
plt.title("Average Customer Spending by Cluster", fontsize=15, weight="bold")
plt.xlabel("Spending Category")
plt.ylabel("Average Annual Spending (log scale)")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Customer Cluster")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "average_spending_k2.png",
    bbox_inches="tight"
)
plt.close()


# 3. Customer Spending Profile Heatmap
plt.figure(figsize=(11, 5))

log_profiles = np.log1p(cluster_means)

sns.heatmap(
    log_profiles,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={"label": "Log-transformed average spending"}
)

plt.title("Customer Spending Profiles by Cluster", fontsize=15, weight="bold")
plt.xlabel("Spending Category")
plt.ylabel("Customer Cluster")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "spending_profile_heatmap_k2.png",
    bbox_inches="tight"
)
plt.close()

print("All final visualizations generated successfully.")

print("\nSaved figures:")
for file in sorted(OUTPUT_DIR.glob("*_k2.png")):
    print(file.name)
