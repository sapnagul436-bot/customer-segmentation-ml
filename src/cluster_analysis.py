from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

features = [
    "Fresh", "Milk", "Grocery", "Frozen",
    "Detergents_Paper", "Delicassen"
]

df = pd.read_csv(
    ROOT / "data/processed/customer_segments_k2.csv"
)

counts = df["Cluster"].value_counts().sort_index()

distribution = pd.DataFrame({
    "Customers": counts,
    "Percentage": (counts / len(df) * 100).round(2)
})

profiles = df.groupby("Cluster")[features].mean().round(2)

print("\nFINAL K=2 CLUSTER DISTRIBUTION")
print(distribution)

print("\nAVERAGE SPENDING PER CLUSTER")
print(profiles)

output = ROOT / "outputs/metrics"
output.mkdir(parents=True, exist_ok=True)

distribution.to_csv(output / "cluster_distribution_k2.csv")
profiles.to_csv(output / "cluster_spending_profiles_k2.csv")

print("\nFinal K=2 cluster analysis saved successfully.")