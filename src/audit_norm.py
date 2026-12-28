import pandas as pd
import numpy as np

tr = pd.read_csv("data/training_kmeans.csv", header=None, sep=r"\s+")
te = pd.read_csv("data/test_kmeans.csv", header=None, sep=r"\s+")

mn = pd.read_csv("data/min_num.csv", header=None).values.ravel()
mx = pd.read_csv("data/max_num.csv", header=None).values.ravel()

Xtr = tr.iloc[:, :324].to_numpy(dtype=float)
Xte = te.iloc[:, :324].to_numpy(dtype=float)

print("Training shape:", tr.shape)
print("Test shape:", te.shape)
print("Min/max lengths:", len(mn), len(mx))

print("Train columns with min=0:",
      np.sum(np.isclose(Xtr.min(axis=0), 0)), "/324")

print("Train columns with max=1:",
      np.sum(np.isclose(Xtr.max(axis=0), 1)), "/324")

if len(mn) == 324 and len(mx) == 324:
    raw_tr = Xtr * (mx - mn) + mn
    print("Inverse-normalized train col0 range:",
          raw_tr[:, 0].min(), raw_tr[:, 0].max())

print("Train global range:", Xtr.min(), Xtr.max())
print("Test global range:", Xte.min(), Xte.max())

outside = (Xte < Xtr.min(axis=0)) | (Xte > Xtr.max(axis=0))
print("Test values outside train feature ranges:", outside.sum())

