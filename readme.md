# PredPHI — PyTorch Reproduction

A PyTorch-based reproduction and evaluation of the PredPHI deep learning model for predicting bacteriophage–bacterial host interactions.

## About the Project

This project aims to reproduce the original PredPHI model using PyTorch and evaluate its performance against the results reported in the original research paper.

The work includes:
- Reimplementation of the original CNN architecture.
- Reconstruction of the original feature preprocessing pipeline.
- Training and cross-validation.
- Independent test-set evaluation.
- Comparison with the published PredPHI results.
- Additional dataset and prediction analysis.

**This repository is a research reproduction, not an officially released implementation by the original authors.**

## Original Research

This project is based on the original PredPHI research paper.

The original authors proposed a CNN-based approach for predicting phage–host interactions using biological sequence-derived features.

Please refer to the original publication for the proposed methodology and scientific background.

## Model Architecture

The reproduced architecture consists of:

1. Conv2D — 32 filters, 3 × 3 kernel
2. ReLU activation
3. Batch Normalization
4. Max Pooling — 3 × 3
5. Dropout — 0.5
6. Flatten
7. Dense — 1024 neurons
8. ReLU activation
9. Batch Normalization
10. Dropout — 0.5
11. Dense — 2 output logits

The model accepts an input tensor of shape `(N, 2, 6, 26)`.

## Repository Structure

```text
PredPHI-PyTorch-Reproduction/
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── ...
│
├── results/
│   ├── complete_test_metrics.csv
│   ├── test_predictions.csv
│   └── comparison figures
│
├── experiments/
│   └── Additional evaluation and diagnostic scripts
│
├── data/
│   └── Dataset documentation
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduction Results

Our corrected PyTorch implementation (Model 2) was evaluated on the independent test dataset containing 1,216 samples.

| Metric | Original PredPHI | Our PyTorch Model 2 |
|---|---:|---:|
| Accuracy | 69.00% | 66.53% |
| Precision | 71.00% | 79.22% |
| Sensitivity | 56.00% | 46.28% |
| Specificity | 83.00% | 87.46% |
| F1-score | 64.00% | 58.43% |
| MCC | 0.40 | 0.3692 |
| ROC-AUC | 0.81 | 0.8237 |
| AUPR | 0.78 | 0.7684 |

*Original paper values are rounded published values. Our results are from the independent test evaluation. AUPR calculation conventions may differ.*

## Experiments and Analysis

Additional investigations include:

- Feature preprocessing and normalization audits.
- Dataset provenance checks.
- Class-wise performance analysis.
- Prediction confidence analysis.
- Error analysis.
- Host-grouped cross-validation.
- Model comparison and visualization.

These experiments are maintained separately from the core reproduction pipeline.

## Running the Project

Create and activate a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python -m src.train
```

Evaluate the saved model:

```bash
python -m src.evaluate
```

Run host-grouped cross-validation:

```bash
python -m src.grouped_cv
```

## Research Scope and Future Work

The current work focuses on faithful reproduction and evaluation of the original PredPHI architecture.

Potential future directions include:
- Improving positive interaction detection.
- Investigating generalization to unseen bacterial hosts.
- Exploring alternative feature representations.
- Evaluating improved deep learning