
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Create output directory
Path("outputs/figures").mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv("data/raw/extracted/Wholesale customers data.csv")

features = [
    "Fresh", "Milk", "Grocery",
    "Frozen", "Detergents_Paper", "Delicassen"
]

# 1. Spending distribution
df[features].hist(figsize=(12, 8), bins=25)
plt.suptitle("Customer Spending Distributions")
plt.tight_layout()
plt.savefig("outputs/figures/spending_distributions.png", dpi=300)
plt.close()

# 2. Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Spending Categories")
plt.tight_layout()
plt.savefig("outputs/figures/correlation_heatmap.png", dpi=300)
plt.close()

# 3. Spending boxplots
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[features])
plt.title("Customer Spending: Outlier Analysis")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("outputs/figures/spending_boxplots.png", dpi=300)
plt.close()

# 4. Average spending by channel
channel_spending = df.groupby("Channel")[features].mean()
channel_spending.plot(kind="bar", figsize=(12, 7))
plt.title("Average Spending by Customer Channel")
plt.ylabel("Average Spending")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/channel_spending.png", dpi=300)
plt.close()

print("EDA completed successfully.")
print("\nAverage spending by channel:")
print(channel_spending.round(2))
print("\nSaved 4 visualization files in outputs/figures/")
