
import os
import copy
import csv
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score
)

from src.model import PredPHI
from src.dataset import PredPHIDataset


# -----------------------------
# Configuration
# -----------------------------

TRAIN_PATH = "data/training_kmeans.csv"

BATCH_SIZE = 32
INITIAL_LR = 1e-4
EPOCHS = 300
PATIENCE = 20

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)


# -----------------------------
# Evaluation metrics
# -----------------------------

def calculate_metrics(y_true, probabilities):

    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    sensitivity = recall_score(
        y_true, predictions, zero_division=0
    )

    specificity = tn / (tn + fp) if (tn + fp) else 0

    precision = precision_score(
        y_true, predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, predictions,
        zero_division=0
    )

    mcc = matthews_corrcoef(y_true, predictions)

    accuracy = accuracy_score(y_true, predictions)

    auc = roc_auc_score(y_true, probabilities)

    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "mcc": mcc,
        "accuracy": accuracy,
        "auc": auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


# -----------------------------
# Training one model
# -----------------------------

def train_one_model(train_loader, validation_loader, fold_name):

    model = PredPHI().to(DEVICE)

    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=INITIAL_LR,
        betas=(0.9, 0.999),
        eps=1e-7
    )

    # Legacy Keras Adam inverse-time decay:
    # lr = initial_lr / (1 + decay * optimizer_step)
    decay = INITIAL_LR / EPOCHS

    best_loss = float("inf")
    patience_counter = 0

    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": []
    }

    optimizer_step = 0

    for epoch in range(EPOCHS):

        # ---------------------
        # Training
        # ---------------------

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(features)

            loss = criterion(outputs, labels)

            loss.backward()

            # Set learning rate for this optimizer update
            current_lr = INITIAL_LR / (
                1 + decay * optimizer_step
            )

            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.step()
            optimizer_step += 1

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        # ---------------------
        # Validation
        # ---------------------

        # Original Keras code uses training data as validation data.
        model.eval()

        val_loss_total = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for features, labels in validation_loader:

                features = features.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(features)

                loss = criterion(outputs, labels)

                val_loss_total += loss.item() * labels.size(0)

                predictions = outputs.argmax(dim=1)

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss = val_loss_total / val_total
        val_accuracy = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(val_accuracy)

        print(
            f"{fold_name} | "
            f"Epoch {epoch + 1:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        # ---------------------
        # Early stopping
        # ---------------------

        if val_loss < best_loss:

            best_loss = val_loss
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch + 1}"
            )

            break

    return model, history


# -----------------------------
# Main
# -----------------------------

def main():

    print("Device:", DEVICE)

    dataset = PredPHIDataset(TRAIN_PATH)

    print("Total samples:", len(dataset))

    kfold = KFold(
        n_splits=10,
        shuffle=False
    )

    fold_results = []
    all_true = []
    all_probabilities = []

    # -------------------------
    # 10-fold cross-validation
    # -------------------------

    print("\nStarting 10-fold cross-validation...\n")

    for fold, (train_idx, test_idx) in enumerate(
        kfold.split(np.arange(len(dataset))),
        start=1
    ):

        print(f"\n========== FOLD {fold}/10 ==========")

        train_subset = Subset(dataset, train_idx)

        test_subset = Subset(dataset, test_idx)

        train_loader = DataLoader(
            train_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        # Original code uses training samples as validation.
        validation_loader = DataLoader(
            train_subset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        test_loader = DataLoader(
            test_subset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        model, history = train_one_model(
            train_loader,
            validation_loader,
            f"Fold {fold}"
        )

        # ---------------------
        # Evaluate held-out fold
        # ---------------------

        model.eval()

        fold_true = []
        fold_probabilities = []

        with torch.no_grad():

            for features, labels in test_loader:

                features = features.to(DEVICE)

                logits = model(features)

                probabilities = torch.softmax(
                    logits, dim=1
                )[:, 1]

                fold_probabilities.extend(
                    probabilities.cpu().numpy()
                )

                fold_true.extend(labels.numpy())

        fold_true = np.array(fold_true)
        fold_probabilities = np.array(fold_probabilities)

        metrics = calculate_metrics(
            fold_true,
            fold_probabilities
        )

        fold_results.append(metrics)

        all_true.extend(fold_true)
        all_probabilities.extend(fold_probabilities)

        print("\nFold metrics:")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

    # -------------------------
    # Save CV results
    # -------------------------

    results_df = pd.DataFrame(fold_results)

    results_df.to_csv(
        "results/cv_fold_results.csv",
        index=False
    )

    mean_results = results_df.mean()

    mean_results.to_csv(
        "results/cv_mean_results.csv",
        header=["mean_value"]
    )

    pd.DataFrame({
        "true_label": all_true,
        "predicted_probability": all_probabilities
    }).to_csv(
        "results/cv_predictions.csv",
        index=False
    )

    print("\n========== CV MEAN RESULTS ==========")

    print(mean_results)

    # -------------------------
    # Train final model
    # -------------------------

    print("\nTraining final model on complete dataset...")

    final_train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    final_validation_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    final_model, final_history = train_one_model(
        final_train_loader,
        final_validation_loader,
        "Final Model"
    )

    torch.save(
        final_model.state_dict(),
        "checkpoints/predphi_final.pth"
    )

    pd.DataFrame(final_history).to_csv(
        "results/final_training_history.csv",
        index=False
    )

    print("\nFinal model saved!")
    print("Location: checkpoints/predphi_final.pth")

    print("\nTraining pipeline completed!")


if __name__ == "__main__":
    main()
