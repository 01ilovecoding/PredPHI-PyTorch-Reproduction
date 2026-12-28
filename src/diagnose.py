
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

TRAIN_PATH = "data/training_kmeans.csv"
TEST_PATH = "data/test_kmeans.csv"


def load_data(path):
    data = pd.read_csv(
        path,
        sep=r"\s+",
        header=None
    ).to_numpy(dtype=np.float64)

    return data[:, :-1], data[:, -1].astype(int)


def main():

    X_train, y_train = load_data(TRAIN_PATH)
    X_test, y_test = load_data(TEST_PATH)

    print("\n========== 1. BASIC DATASET INFO ==========")

    print("Training:", X_train.shape)
    print("Testing :", X_test.shape)

    print("\nTraining labels:", np.unique(y_train, return_counts=True))
    print("Testing labels :", np.unique(y_test, return_counts=True))

    print("\n========== 2. FEATURE RANGE ==========")

    print(
        "Training range:",
        X_train.min(),
        "to",
        X_train.max()
    )

    print(
        "Testing range:",
        X_test.min(),
        "to",
        X_test.max()
    )

    outside = (
        (X_test < X_train.min(axis=0)) |
        (X_test > X_train.max(axis=0))
    )

    print(
        "\nNumber of features whose test range extends",
        "beyond the training range:",
        outside.any(axis=0).sum(),
        "/ 324"
    )

    print(
        "Total test values outside corresponding",
        "training feature ranges:",
        outside.sum()
    )

    print("\n========== 3. FEATURE DISTRIBUTION ==========")

    train_mean = X_train.mean(axis=0)
    test_mean = X_test.mean(axis=0)

    train_std = X_train.std(axis=0)
    test_std = X_test.std(axis=0)

    mean_difference = np.abs(train_mean - test_mean)

    distribution = pd.DataFrame({
        "feature": np.arange(324),
        "train_mean": train_mean,
        "test_mean": test_mean,
        "absolute_mean_difference": mean_difference,
        "train_std": train_std,
        "test_std": test_std
    })

    distribution = distribution.sort_values(
        "absolute_mean_difference",
        ascending=False
    )

    print("\nTop 15 features with largest mean differences:")
    print(distribution.head(15).to_string(index=False))

    distribution.to_csv(
        "results/feature_distribution.csv",
        index=False
    )

    print("\n========== 4. K-FOLD LABEL DISTRIBUTION ==========")

    kfold = KFold(n_splits=10, shuffle=False)

    for fold, (train_idx, val_idx) in enumerate(
        kfold.split(X_train),
        start=1
    ):

        fold_train = y_train[train_idx]
        fold_test = y_train[val_idx]

        print(
            f"Fold {fold}: "
            f"Train positives={fold_train.sum()}, "
            f"Train negatives={(fold_train == 0).sum()}, "
            f"Validation positives={fold_test.sum()}, "
            f"Validation negatives={(fold_test == 0).sum()}"
        )

    print("\n========== 5. TEST PREDICTION THRESHOLDS ==========")

    predictions = pd.read_csv(
        "results/test_predictions.csv"
    )

    y_true = predictions["true_label"].to_numpy()
    probabilities = predictions["probability"].to_numpy()

    for threshold in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:

        y_pred = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        print(
            f"Threshold={threshold:.2f} | "
            f"Accuracy={accuracy_score(y_true, y_pred):.4f} | "
            f"Sensitivity={recall_score(y_true, y_pred, zero_division=0):.4f} | "
            f"Specificity={tn / (tn + fp):.4f} | "
            f"F1={f1_score(y_true, y_pred, zero_division=0):.4f} | "
            f"MCC={matthews_corrcoef(y_true, y_pred):.4f}"
        )

    print("\nTest ROC-AUC:", roc_auc_score(y_true, probabilities))

    print("\nDiagnosis completed!")
    print("Feature analysis saved in results/feature_distribution.csv")


if __name__ == "__main__":
    main()
