
import numpy as np
import pandas as pd

from src.dataset import load_dataset

X_train, y_train = load_dataset("data/training_kmeans.csv")
X_test, y_test = load_dataset("data/test_kmeans.csv")

# Flatten model input back to 324 features.
X_train = X_train.reshape(len(X_train), -1)
X_test = X_test.reshape(len(X_test), -1)

features = [189, 190, 191, 192, 194, 280, 283, 284, 285, 289]

rows = []

for idx in features:
    for cls in [0, 1]:
        train_values = X_train[y_train == cls, idx]
        test_values = X_test[y_test == cls, idx]

        rows.append({
            "feature": idx,
            "class": cls,
            "train_mean": train_values.mean(),
            "test_mean": test_values.mean(),
            "train_std": train_values.std(),
            "test_std": test_values.std(),
            "mean_difference": abs(
                train_values.mean() - test_values.mean()
            )
        })

df = pd.DataFrame(rows)

print("\nCLASS-WISE FEATURE DISTRIBUTION")
print(df.to_string(index=False))

df.to_csv("results/classwise_feature_analysis.csv", index=False)

print("\nSaved: results/classwise_feature_analysis.csv")
