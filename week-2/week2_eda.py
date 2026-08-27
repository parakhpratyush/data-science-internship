import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Create output folder
output_dir = Path("data")
output_dir.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("data/iris_cleaned.csv")

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nSummary statistics:")
print(df.describe())

print("\nSpecies counts:")
print(df["species"].value_counts())

print("\nCorrelation matrix:")
print(df.select_dtypes(include="number").corr())

# 1. Species distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="species")
plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(output_dir / "species_distribution.png")
plt.show()

# 2. Feature distributions
df.select_dtypes(include="number").hist(
    figsize=(10, 8),
    bins=15
)
plt.suptitle("Distribution of Numerical Features")
plt.tight_layout()
plt.savefig(output_dir / "feature_distributions.png")
plt.show()

# 3. Scatter plot
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="petal_length",
    y="petal_width",
    hue="species"
)
plt.title("Petal Length vs Petal Width")
plt.tight_layout()
plt.savefig(output_dir / "petal_scatter.png")
plt.show()

# 4. Box plots
plt.figure(figsize=(10, 6))
sns.boxplot(
    data=df.select_dtypes(include="number")
)
plt.title("Distribution and Outliers of Numerical Features")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(output_dir / "feature_boxplots.png")
plt.show()

# 5. Correlation heatmap
plt.figure(figsize=(8, 6))
correlation = df.select_dtypes(include="number").corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(output_dir / "correlation_heatmap.png")
plt.show()

print("\nEDA completed successfully.")
print("Charts saved in the data folder.")