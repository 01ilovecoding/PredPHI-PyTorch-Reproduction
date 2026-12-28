
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Published PredPHI results (Authors)
# Values rounded as reported/read from paper
# ==========================================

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

# ==========================================
# Our corrected PyTorch reproduction - Model 2
# Independent test set: 1216 samples
# ==========================================

ours = {
    "Accuracy": 0.6653,
    "Precision": 0.7922,
    "Sensitivity": 0.4628,
    "Specificity": 0.8746,
    "F1-score": 0.5843,
    "MCC": 0.3692,
    "ROC-AUC": 0.8237,
    "AUPR": 0.7684,
}

# ==========================================
# Figure 1: Direct comparison
# ==========================================

metrics = list(authors.keys())

author_values = [authors[m] for m in metrics]
our_values = [ours[m] for m in metrics]

x = np.arange(len(metrics))
width = 0.36

fig, ax = plt.subplots(figsize=(14, 7))

bars1 = ax.bar(
    x - width / 2,
    author_values,
    width,
    label="Original PredPHI (Authors)"
)

bars2 = ax.bar(
    x + width / 2,
    our_values,
    width,
    label="Our PyTorch Reproduction (Model 2)"
)

ax.set_title(
    "PredPHI: Original Paper vs PyTorch Reproduction",
    fontsize=16,
    fontweight="bold",
    pad=18
)

ax.set_ylabel("Metric Score", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=10)
ax.set_ylim(0, 1.08)

ax.grid(axis="y", alpha=0.25)
ax.legend(loc="upper right", fontsize=10)

ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)

fig.text(
    0.5, 0.015,
    "Authors: published rounded results from Figures 3–5. "
    "Our results: corrected PyTorch Model 2 on independent test data.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.05, 1, 1])

plt.savefig(
    "results/predphi_complete_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    "results/predphi_complete_comparison.pdf",
    bbox_inches="tight"
)

plt.show()

# ==========================================
# Figure 2: Additional metrics of our model
# ==========================================

extra = {
    "Balanced Accuracy": 0.6687,
    "Macro F1": 0.6521,
    "Weighted F1": 0.6510,
}

fig, ax = plt.subplots(figsize=(9, 5))

names = list(extra.keys())
values = list(extra.values())

bars = ax.barh(names, values)

ax.set_title(
    "Additional Evaluation Metrics - Our PyTorch Model 2",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Score")
ax.set_xlim(0, 1.05)
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.25)

ax.bar_label(bars, fmt="%.4f", padding=4)

plt.tight_layout()

plt.savefig(
    "results/predphi_additional_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    "results/predphi_additional_metrics.pdf",
    bbox_inches="tight"
)

plt.show()

print("Both comparison figures saved successfully!")
