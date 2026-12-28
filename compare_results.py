import matplotlib.pyplot as plt
import numpy as np

# Published PredPHI results (approximately, rounded)
authors = {
    "Accuracy": 0.69,
    "ROC-AUC": 0.81,
    "Sensitivity": 0.56,
    "Specificity": 0.83,
}

# Our corrected Model 2: independent test set
ours = {
    "Accuracy": 0.6653,
    "ROC-AUC": 0.8237,
    "Sensitivity": 0.4628,
    "Specificity": 0.8746,
}

metrics = list(authors.keys())
author_values = [authors[m] for m in metrics]
our_values = [ours[m] for m in metrics]

x = np.arange(len(metrics))
width = 0.34

fig, ax = plt.subplots(figsize=(10, 6))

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
    label="Our PredPHI (Model 2)"
)

ax.set_ylabel("Score")
ax.set_title("PredPHI: Published Results vs PyTorch Reproduction")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", alpha=0.25)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

plt.tight_layout()
plt.savefig("predphi_comparison.png", dpi=300)
plt.show()
