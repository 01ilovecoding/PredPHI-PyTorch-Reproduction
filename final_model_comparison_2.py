
import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PredPHI: Complete Model Comparison
# Original Paper vs Previous Model 2 vs Retrained Model
# Independent Test Set: 1216 samples
# ============================================================

os.makedirs("results", exist_ok=True)

# Original PredPHI published results
authors = {
    "Accuracy": 0.69,
    "Precision": 0.71,
    "Sensitivity": 0.56,
    "Specificity": 0.83,
    "F1-score": 0.64,
    "MCC": 0.40,
    "ROC-AUC": 0.81,
    "AUPR": 0.78,
}

# Previous PyTorch Model 2
model_2 = {
    "Accuracy": 0.6653,
    "Precision": 0.7922,
    "Sensitivity": 0.4628,
    "Specificity": 0.8746,
    "F1-score": 0.5843,
    "MCC": 0.3692,
    "ROC-AUC": 0.8237,
    "AUPR": 0.7684,
}

# Latest Retrained PyTorch Model
retrained = {
    "Accuracy": 0.7229,
    "Precision": 0.7415,
    "Sensitivity": 0.5906,
    "Specificity": 0.8595,
    "F1-score": 0.6842,
    "MCC": 0.4663,
    "ROC-AUC": 0.8029,
}

# ============================================================
# Figure 1: Complete Model Comparison
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Sensitivity",
    "Specificity",
    "F1-score",
    "MCC",
    "ROC-AUC",
]

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(15, 7.5))

models = [
    ("Original PredPHI (Authors)", authors),
    ("PyTorch Reproduction (Model 2)", model_2),
    ("PyTorch Reproduction (Retrained)", retrained),
]

for i, (label, values) in enumerate(models):
    scores = [values[m] for m in metrics]

    bars = ax.bar(
        x + (i - 1) * width,
        scores,
        width,
        label=label,
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=8,
    )

ax.set_title(
    "PredPHI: Published Results vs PyTorch Reproductions",
    fontsize=16,
    fontweight="bold",
    pad=18,
)

ax.set_ylabel("Metric Score", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=10)
ax.set_ylim(0, 1.12)

ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=9)

fig.text(
    0.5,
    0.015,
    "Published values are rounded. Both PyTorch models were evaluated "
    "on the 1216-sample independent test set. Latest AUPR unavailable.",
    ha="center",
    fontsize=9,
)

plt.tight_layout(rect=[0, 0.05, 1, 1])

plt.savefig(
    "results/predphi_complete_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    "results/predphi_complete_comparison.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close()


# ============================================================
# Figure 2: Additional Metrics - Retrained Model
# ============================================================

TN, FP, FN, TP = 514, 84, 253, 365

total = TN + FP + FN + TP

sensitivity = TP / (TP + FN)
specificity = TN / (TN + FP)

balanced_accuracy = (sensitivity + specificity) / 2

f1_positive = 2 * TP / (2 * TP + FP + FN)
f1_negative = 2 * TN / (2 * TN + FP + FN)

macro_f1 = (f1_positive + f1_negative) / 2

weighted_f1 = (
    f1_negative * (TN + FP)
    + f1_positive * (TP + FN)
) / total

additional = {
    "Balanced Accuracy": balanced_accuracy,
    "Macro F1": macro_f1,
    "Weighted F1": weighted_f1,
}

fig, ax = plt.subplots(figsize=(9, 5.5))

names = list(additional.keys())
values = list(additional.values())

bars = ax.barh(names, values)

ax.set_title(
    "Additional Evaluation Metrics - Retrained Model",
    fontsize=14,
    fontweight="bold",
)

ax.set_xlabel("Score")
ax.set_xlim(0, 1.05)
ax.invert_yaxis()

ax.grid(axis="x", alpha=0.25)
ax.set_axisbelow(True)

ax.bar_label(bars, fmt="%.4f", padding=4)

plt.tight_layout()

plt.savefig(
    "results/predphi_additional_metrics.png",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    "results/predphi_additional_metrics.pdf",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close()


# ============================================================
# Figure 3: Confusion Matrix - Retrained Model
# ============================================================

confusion = np.array([
    [TN, FP],
    [FN, TP],
])

fig, ax = plt.subplots(figsize=(6.5, 5.5))

image = ax.imshow(confusion, interpolation="nearest")

fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

ax.set(
    xticks=np.arange(2),
    yticks=np.arange(2),
    xticklabels=["No Interaction", "Interaction"],
    yticklabels=["No Interaction", "Interaction"],
    xlabel="Predicted Label",
    ylabel="True Label",
    title="Confusion Matrix - Retrained Model",
)

threshold = confusion.max() / 2

for row in range(2):
    for col in range(2):
        ax.text(
            col,
            row,
            str(confusion[row, col]),
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=(
                "white"
                if confusion[row, col] > threshold
                else "black"
            ),
        )

plt.tight_layout()

plt.savefig(
    "results/predphi_retrained_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    "results/predphi_retrained_confusion_matrix.pdf",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close()


# ============================================================
# Console Summary
# ============================================================

print("\n========== RETRAINED MODEL RESULTS ==========")

for metric, value in retrained.items():
    print(f"{metric:15s}: {value:.4f} ({value * 100:.2f}%)")

print("\n========== ADDITIONAL METRICS ==========")

for metric, value in additional.items():
    print(f"{metric:20s}: {value:.4f}")

print("\n========== CONFUSION MATRIX ==========")

print(f"TN: {TN}")
print(f"FP: {FP}")
print(f"FN: {FN}")
print(f"TP: {TP}")

print(f"\nTotal Samples: {total}")

print("\nAll comparison figures saved successfully!")
