
import os
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
    classification_report
)

from src.model import PredPHI
from src.dataset import PredPHIDataset


TEST_PATH = "data/test_kmeans.csv"
MODEL_PATH = "checkpoints/predphi_final.pth"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

os.makedirs("results", exist_ok=True)


def main():

    print("Device:", DEVICE)

    # Load unseen test data
    test_dataset = PredPHIDataset(TEST_PATH)

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    # Load trained model
    model = PredPHI().to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    all_labels = []
    all_probabilities = []

    # Generate predictions
    with torch.no_grad():

        for features, labels in test_loader:

            features = features.to(DEVICE)

            logits = model(features)

            probabilities = torch.softmax(
                logits, dim=1
            )[:, 1]

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(labels.numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probabilities)

    y_pred = (y_prob >= 0.5).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Metrics
    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Recall / Sensitivity": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "Specificity": tn / (tn + fp),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

    print("\n========== TEST RESULTS ==========")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f} ({value * 100:.2f}%)")

    print("\n========== CONFUSION MATRIX ==========")
    print(f"TN: {tn}, FP: {fp}")
    print(f"FN: {fn}, TP: {tp}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["No Interaction", "Interaction"],
            zero_division=0
        )
    )

    # Save metrics
    pd.DataFrame(
        [results]
    ).to_csv(
        "results/test_metrics.csv",
        index=False
    )

    # Save predictions for graphs and analysis
    pd.DataFrame({
        "true_label": y_true,
        "predicted_label": y_pred,
        "probability": y_prob
    }).to_csv(
        "results/test_predictions.csv",
        index=False
    )

    print("\nResults saved in results/ folder!")


if __name__ == "__main__":
    main()
