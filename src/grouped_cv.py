# src/grouped_cv.py
# Run from PredPHI-master/ :
#   python -m src.grouped_cv --distance-only   # seconds, NO training: host-distance diagnostic only
#   python -m src.grouped_cv                   # host-grouped 10-fold CV (training code = src/train.py, untouched)
#
# ONLY ONE VARIABLE CHANGES vs. your earlier CV: KFold(no shuffle)  ->  GroupKFold(groups = host).
# Model, optimizer, LR-decay, early stopping (val = train subset), batch size, epochs: all reused
# by importing train_one_model / calculate_metrics from src/train.py.
# Test set is NOT used for training or tuning. Old results/checkpoints are not overwritten.
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupKFold
from sklearn.metrics import pairwise_distances

from src.dataset import PredPHIDataset
from src.train import TRAIN_PATH, BATCH_SIZE, train_one_model, calculate_metrics

TEST_PATH = "data/test_kmeans.csv"
SEED = 1


def read_raw(path):
    return pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=np.float64)


def half_ids(X):
    rows = np.array(
        [r.tobytes() for r in np.round(X, 6)],
        dtype=object
    )
    return pd.factorize(rows, sort=True)[0]


def make_splits(groups, y):
    splits = list(GroupKFold(n_splits=10).split(np.zeros(len(y)), y, groups))
    for tr, va in splits:   # hard guarantee: no host appears on both sides of a fold
        assert not set(groups[tr]) & set(groups[va])
    return splits


# ---------- model-free diagnostic: how far are held-out hosts from training hosts? ----------
def cnn_host_features(X):
    """The 156 host features the CNN actually sees (CHONS + AAC; molecular weight excluded)."""
    host = X[:, 162:324].reshape(-1, 6, 27)
    return np.concatenate([host[:, :, :5].reshape(-1, 30), host[:, :, 6:27].reshape(-1, 126)], axis=1)


def nn_dist(A, B, same=False):
    D = pairwise_distances(A, B)
    if same:
        np.fill_diagonal(D, np.inf)
    return D.min(axis=1)


def distance_check(Xtr, Xte, hid_tr, hid_te, splits):
    first = np.unique(hid_tr, return_index=True)[1]
    F = cnn_host_features(Xtr[first])
    pos = {g: i for i, g in enumerate(hid_tr[first])}
    first_te = np.unique(hid_te, return_index=True)[1]
    Fte = cnn_host_features(Xte[first_te])

    d_test = nn_dist(Fte, F)                       # unseen TEST hosts -> nearest train host
    d_loo = nn_dist(F, F, same=True)               # each train host -> nearest OTHER train host
    d_cv = []                                      # grouped-CV held-out hosts -> nearest host in training folds
    for tr, va in splits:
        gt = [pos[g] for g in np.unique(hid_tr[tr])]
        gv = [pos[g] for g in np.unique(hid_tr[va])]
        d_cv.extend(nn_dist(F[gv], F[gt]))
    d_cv = np.array(d_cv)

    print("\n=== Host nearest-neighbour distance (Euclidean, 156 CNN host features, normalized space) ===")
    print("%-44s %4s %7s %7s %7s %7s %7s" % ("", "n", "p10", "p25", "median", "p75", "p90"))
    for name, d in [("grouped-CV held-out host -> train-fold hosts", d_cv),
                    ("train host -> nearest other train host", d_loo),
                    ("TEST host -> nearest train host", d_test)]:
        q = np.percentile(d, [10, 25, 50, 75, 90])
        print("%-44s %4d %7.3f %7.3f %7.3f %7.3f %7.3f" % ((name, len(d)) + tuple(q)))
    print("fraction of TEST hosts farther than the grouped-CV 90th percentile: %.3f" %
          (d_test > np.percentile(d_cv, 90)).mean())
    print("(distance in feature space is a proxy for similarity, not proof of biological relatedness)")


# ---------------------------------------- main ----------------------------------------
def main(distance_only=False):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    Xtr_raw, Xte_raw = read_raw(TRAIN_PATH), read_raw(TEST_PATH)
    y = Xtr_raw[:, 324].astype(int)
    hosts = half_ids(cnn_host_features(Xtr_raw[:, :324]))
    host_te = half_ids(cnn_host_features(Xte_raw[:, :324]))
    # hosts = half_ids(Xtr_raw[:, 162:324])
    phages = half_ids(Xtr_raw[:, :162])
    # host_te = half_ids(Xte_raw[:, 162:324])
    splits = make_splits(hosts, y)

    print("train rows %d | unique hosts %d | folds %d" % (len(y), len(np.unique(hosts)), len(splits)))
    for i, (tr, va) in enumerate(splits, 1):
        print("fold %2d | val rows %4d | val hosts %3d | val positive frac %.3f | val phages also in train folds %.3f"
              % (i, len(va), len(np.unique(hosts[va])), y[va].mean(), np.isin(phages[va], phages[tr]).mean()))

    distance_check(Xtr_raw[:, :324], Xte_raw[:, :324], hosts, host_te, splits)
    if distance_only:
        return

    dataset = PredPHIDataset(TRAIN_PATH)
    assert len(dataset) == len(y)
    rows, preds = [], []
    for i, (tr, va) in enumerate(splits, 1):
        print("\n========== GROUPED FOLD %d/10 ==========" % i)
        train_subset, val_subset = Subset(dataset, tr), Subset(dataset, va)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        validation_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)  # as original
        heldout_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        model, _ = train_one_model(train_loader, validation_loader, "GroupedFold %d" % i)

        model.eval()
        device = next(model.parameters()).device
        t, p = [], []
        with torch.no_grad():
            for feats, labels in heldout_loader:
                p.extend(torch.softmax(model(feats.to(device)), dim=1)[:, 1].cpu().numpy())
                t.extend(labels.numpy())
        t, p = np.array(t), np.array(p)
        m = calculate_metrics(t, p)
        rows.append(m)
        preds.append(pd.DataFrame({"fold": i, "true_label": t, "probability": p}))
        print("held-out metrics:", {k: round(float(v), 4) for k, v in m.items()})

    df = pd.DataFrame(rows)
    df.to_csv("results/grouped_cv_fold_results.csv", index=False)
    pd.DataFrame({"mean": df.mean(), "std": df.std()}).to_csv("results/grouped_cv_mean_std.csv")
    allp = pd.concat(preds)
    allp.to_csv("results/grouped_cv_predictions.csv", index=False)

    print("\n========== HOST-GROUPED CV: mean +- std over 10 folds ==========")
    for k in ["accuracy", "sensitivity", "specificity", "precision", "f1", "mcc", "auc"]:
        print("%-12s %.4f +- %.4f" % (k, df[k].mean(), df[k].std()))
    pooled = calculate_metrics(allp.true_label.to_numpy(), allp.probability.to_numpy())
    print("pooled over all held-out rows: accuracy %.4f | auc %.4f" % (pooled["accuracy"], pooled["auc"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance-only", action="store_true")
    main(ap.parse_args().distance_only)