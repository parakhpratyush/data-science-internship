import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

# 1. Acquire the public UCI Iris dataset
iris = fetch_ucirepo(id=53)

X = iris.data.features
y = iris.data.targets

df = pd.concat([X, y], axis=1)

# Clean column names
df.columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species"
]

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# 2. Basic data exploration
print("\nDataset information:")
print(df.info())

print("\nSummary statistics:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# 3. Handle missing values
# The UCI dataset has no missing values.
# This check is included as part of the preprocessing pipeline.
numeric_columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

for column in numeric_columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].median())

# 4. Remove duplicate records
df = df.drop_duplicates()

# 5. Detect outliers using the IQR method
outlier_counts = {}

for column in numeric_columns:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = df[
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    ]

    outlier_counts[column] = len(outliers)

print("\nOutlier counts:")
print(outlier_counts)

# 6. Standardize numerical features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df[numeric_columns] = scaler.fit_transform(
    df[numeric_columns]
)

# 7. Save cleaned dataset
df.to_csv("data/iris_cleaned.csv", index=False)

print("\nCleaned dataset saved to data/iris_cleaned.csv")

# 8. Create a simple visualization
plt.figure(figsize=(8, 5))

for species in df["species"].unique():
    subset = df[df["species"] == species]
    plt.scatter(
        subset["petal_length"],
        subset["petal_width"],
        label=species
    )

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Iris Dataset After Preprocessing")
plt.legend()
plt.tight_layout()

plt.savefig("data/iris_preprocessed_plot.png")
plt.show()

print("\nPreprocessing completed successfully.")