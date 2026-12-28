# src/provenance_check.py
# Run from PredPHI-master/ :   python src/provenance_check.py
#
# Group order inside each entity (162 = 6 groups x 27) is taken from the ORIGINAL
# 1-obtainfeatures.py (np.savetxt of [mean, max, min, std, var, median], flattened row-major).
# Inside a group: k=0..4 CHONS, k=5 molecular weight, k=6..26 AAC ('ACDEFGHIKLMNPQRSTVWY*').
# Column layout: [phage 0:162 | host 162:324 | label 324]
import numpy as np, pandas as pd
from sklearn.model_selection import KFold

def load(p):
    return pd.read_csv(p, sep=r"[\s,]+", header=None, engine="python").values.astype(float)

tr, te = load("data/training_kmeans.csv"), load("data/test_kmeans.csv")
mn, mx = load("data/min_num.csv").ravel(), load("data/max_num.csv").ravel()
Xtr, ytr, Xte, yte = tr[:, :324], tr[:, 324], te[:, :324], te[:, 324]
assert len(mn) == len(mx) == 324

MEAN, MAX, MIN, STD, VAR, MED = range(6)
rng = mx - mn
RNG = rng.reshape(2, 6, 27)
NZ = RNG > 0                                  # non-constant features
V = lambda X: X.reshape(-1, 2, 6, 27)         # (row, entity, group, feature)
inv = lambda X: V(X * rng + mn)               # invert min-max with SUPPLIED params
Rtr, Rte, Ntr, Nte = inv(Xtr), inv(Xte), V(Xtr), V(Xte)
LO = -mn / np.where(rng > 0, rng, 1)          # lowest x allowed if raw >= 0
LO = LO.reshape(2, 6, 27)
np.set_printoptions(precision=4, suppress=True, linewidth=150)

print("=" * 70, "\nSECTION A: normalization provenance (raw-space identities)\n", "=" * 70)

cz = [26, 53, 80, 107, 134, 161, 188, 215, 223, 242, 269, 296, 323]
print("A1 constant-zero cols: test min/max =", Xte[:, cz].min(), Xte[:, cz].max(),
      "(original script writes exactly 0 there)")

def std_var(A):   # population std/var in original code -> raw std^2 == raw var exactly
    m = NZ[:, STD, :] & NZ[:, VAR, :]
    return np.isclose(A[:, :, STD, :] ** 2, A[:, :, VAR, :], rtol=1e-2, atol=1e-9)[:, m].mean()
print("A2 frac(std^2 == var):  train RAW %.4f | test RAW %.4f | train NORM(control) %.4f | test NORM(control) %.4f"
      % (std_var(Rtr), std_var(Rte), std_var(Ntr), std_var(Nte)))

def order(A, lo, hi):
    m = NZ[:, lo, :] & NZ[:, hi, :]
    tol = 1e-5 * np.maximum(RNG[:, lo, :], RNG[:, hi, :])
    return (A[:, :, lo, :] <= A[:, :, hi, :] + tol)[:, m].mean()
print("A3 ordering (RAW) train | test")
for nm, lo, hi in [("min<=mean", MIN, MEAN), ("mean<=max", MEAN, MAX),
                   ("min<=median", MIN, MED), ("median<=max", MED, MAX)]:
    print("   %-12s %.4f | %.4f" % (nm, order(Rtr, lo, hi), order(Rte, lo, hi)))

def viol(N):      # raw must be >= 0 for EVERY feature (counts, MW, fractions, stats of them)
    v = (N < LO - 1e-6) & NZ
    return v.sum(axis=(0, 3)) / (len(N) * NZ.sum(-1))
print("A4 frac of values giving NEGATIVE raw (impossible). rows=entity(phage,host) cols=group(mean,max,min,std,var,med)")
print(" train:\n", viol(Ntr), "\n test:\n", viol(Nte))

print("A5 AAC-mean sum per entity in RAW (expected <= 1, ~1): min / mean / max")
for nm, R in [("train", Rtr), ("test", Rte)]:
    s = R[:, :, MEAN, 6:27].sum(-1)
    print("  ", nm, "phage", np.round([s[:, 0].min(), s[:, 0].mean(), s[:, 0].max()], 4),
          "host", np.round([s[:, 1].min(), s[:, 1].mean(), s[:, 1].max()], 4))

lo, hi = Xtr.min(0), Xtr.max(0)
oor = ((Xte < lo - 1e-9) | (Xte > hi + 1e-9)).reshape(-1, 2, 6, 27)
print("A6 test values outside train range: %.4f overall" % oor.mean())
print("   by entity x group:\n", oor.mean(axis=(0, 3)))
print("   by type CHONS / MW / AAC:", oor[..., 0:5].mean(), oor[..., 5].mean(), oor[..., 6:27].mean())

print("\n" + "=" * 70, "\nSECTION B: entity structure / leakage (no test labels used)\n", "=" * 70)
keys = lambda X: np.array([hash(r.tobytes()) for r in np.round(X, 6)])
Ptr, Htr, Pair_tr = keys(Xtr[:, :162]), keys(Xtr[:, 162:]), keys(Xtr)
Pte, Hte, Pair_te = keys(Xte[:, :162]), keys(Xte[:, 162:]), keys(Xte)

print("B1 rows / unique phage / unique host / unique pairs")
print("   train:", len(Xtr), len(set(Ptr)), len(set(Htr)), len(set(Pair_tr)))
print("   test :", len(Xte), len(set(Pte)), len(set(Hte)), len(set(Pair_te)))
d = pd.DataFrame({"p": Pair_tr, "y": ytr})
print("   train duplicate pair-rows:", int(len(d) - d.p.nunique()),
      "| same features but conflicting labels:", int((d.groupby("p").y.nunique() > 1).sum()))

print("B2 test rows whose half/pair ALSO appears in train: phage %.3f | host %.3f | pair %.3f"
      % (np.isin(Pte, Ptr).mean(), np.isin(Hte, Htr).mean(), np.isin(Pair_te, Pair_tr).mean()))

print("B3 ORIGINAL 10-fold (KFold, no shuffle): frac of held-out rows whose half is seen in the other 9 folds")
rows = []
for a, b in KFold(10).split(Xtr):
    rows.append([np.isin(Ptr[b], Ptr[a]).mean(), np.isin(Htr[b], Htr[a]).mean(), np.isin(Pair_tr[b], Pair_tr[a]).mean()])
rows = np.array(rows)
print("   per fold [phage, host, pair]:\n", rows, "\n   mean:", rows.mean(0))

def loo_major(k, y):   # predict a row's label from the OTHER rows sharing that entity (no model, no test data)
    d = pd.DataFrame({"k": k, "y": y}); g = d.groupby("k")["y"]
    n, s = g.transform("size"), g.transform("sum")
    cov = n > 1
    rate = ((s - d["y"]) / (n - 1))[cov]
    tie = rate == 0.5
    acc = ((rate > 0.5).astype(float) == d["y"][cov])[~tie].mean()
    return cov.mean(), acc

def purity(k, y):
    g = pd.DataFrame({"k": k, "y": y}).groupby("k")["y"].agg(["size", "mean"])
    g = g[g["size"] >= 2]
    return len(g), ((g["mean"] == 0) | (g["mean"] == 1)).mean()

print("B4 entity-only shortcut inside TRAIN (leave-one-out majority label of the same entity)")
for nm, k in [("phage-only", Ptr), ("host-only", Htr)]:
    c, a = loo_major(k, ytr); n, pu = purity(k, ytr)
    print("   %-10s covers %.3f of rows | LOO-majority accuracy %.4f | entities with >=2 rows: %d, single-class fraction %.3f"
          % (nm, c, a, n, pu))
print("   (class balance in train: positive fraction %.4f)" % ytr.mean())