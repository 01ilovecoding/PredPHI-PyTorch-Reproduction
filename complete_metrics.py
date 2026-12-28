
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    classification_report
)

# Load existing Model 2 predictions
df = pd.read_csv("results/test_predictions.csv")

y_true = df["true_label"].to_numpy()
y_prob = df["probability"].to_numpy()

# Convert probabilities into binary predictions
y_pred = (y_prob >= 0.5).astype(int)

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

# Calculate metrics
results = {
    "Accuracy": accuracy_score(y_true, y_pred),
    "Precision": precision_score(
        y_true, y_pred, zero_division=0
    ),
    "Sensitivity": recall_score(
        y_true, y_pred, zero_division=0
    ),
    "Specificity": tn / (tn + fp),
    "F1 Score": f1_score(
        y_true, y_pred, zero_division=0
    ),
    "MCC": matthews_corrcoef(y_true, y_pred),
    "ROC-AUC": roc_auc_score(y_true, y_prob),
    "AUPR (Average Precision)": average_precision_score(
        y_true, y_prob
    ),
    "Balanced Accuracy": balanced_accuracy_score(
        y_true, y_pred
    ),
    "Macro F1": f1_score(
        y_true, y_pred, average="macro"
    ),
    "Weighted F1": f1_score(
        y_true, y_pred, average="weighted"
    )
}

print("\n========== COMPLETE MODEL 2 RESULTS ==========")

for metric, value in results.items():
    print(f"{metric:28s}: {value:.4f} ({value*100:.2f}%)")

print("\n========== CONFUSION MATRIX ==========")
print(f"TN: {tn} | FP: {fp}")
print(f"FN: {fn} | TP: {tp}")

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_true,
    y_pred,
    target_names=["No Interaction", "Interaction"],
    zero_division=0
))

# Save complete results
pd.DataFrame([results]).to_csv(
    "results/complete_test_metrics.csv",
    index=False
)

print("\nSaved: results/complete_test_metrics.csv")
