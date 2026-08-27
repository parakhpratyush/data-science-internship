import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from pathlib import Path

# Create output folder
output_dir = Path("data")
output_dir.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv("data/iris_cleaned.csv")

# Select numerical features
features = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

X = df[features]

# K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X)

# Evaluate clustering
silhouette = silhouette_score(X, df["cluster"])

print("Dataset shape:", df.shape)
print("\nCluster counts:")
print(df["cluster"].value_counts().sort_index())

print("\nSilhouette Score:", round(silhouette, 4))

print("\nCluster centers:")
print(kmeans.cluster_centers_)

# Reduce dimensions to 2D for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

df["PC1"] = X_pca[:, 0]
df["PC2"] = X_pca[:, 1]

# Plot clusters
plt.figure(figsize=(8, 6))

for cluster in sorted(df["cluster"].unique()):
    subset = df[df["cluster"] == cluster]
    plt.scatter(
        subset["PC1"],
        subset["PC2"],
        label=f"Cluster {cluster}"
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering of Iris Dataset")
plt.legend()
plt.tight_layout()

plt.savefig(output_dir / "kmeans_clusters.png")
plt.show()

# Save clustered dataset
df.to_csv(output_dir / "iris_clustered.csv", index=False)

print("\nClustering completed successfully.")
print("Files saved in the data folder.")