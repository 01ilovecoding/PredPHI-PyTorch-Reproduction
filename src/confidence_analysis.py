
import pandas as pd
import numpy as np

df = pd.read_csv("results/test_predictions.csv")

# False negatives: actual positive, predicted negative
fn = df[
    (df["true_label"] == 1) &
    (df["predicted_label"] == 0)
]

# True positives
tp = df[
    (df["true_label"] == 1) &
    (df["predicted_label"] == 1)
]

print("FALSE NEGATIVE CONFIDENCE ANALYSIS")
print("Total false negatives:", len(fn))

print("\nProbability statistics:")
print(fn["probability"].describe())

print("\nFalse negatives by probability range:")

bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
labels = ["0-.1", ".1-.2", ".2-.3", ".3-.4", ".4-.5"]

fn["range"] = pd.cut(
    fn["probability"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(fn["range"].value_counts().sort_index())

print("\nTrue positive probability mean:",
      tp["probability"].mean())

print("False negative probability mean:",
      fn["probability"].mean())

fn.to_csv("results/false_negative_samples.csv", index=False)

print("\nSaved: results/false_negative_samples.csv")
