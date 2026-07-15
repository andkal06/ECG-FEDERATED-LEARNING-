# ECG Federated Learning

`ECG_FEDERATED_LEARNING.ipynb` implements ECG arrhythmia beat classification using Federated Learning (FedAvg), compares it against a centralized baseline, and applies SHAP for model explainability. The federated aggregation is implemented from scratch in plain PyTorch/NumPy (no `flwr` dependency).

## Overview

The notebook simulates a federated learning setup for classifying heartbeats from the MIT-BIH Arrhythmia Database:

1. Downloads a subset of MIT-BIH records via `wfdb`.
2. Extracts fixed-length beat windows centered on each annotated R-peak.
3. Trains a centralized baseline model on the full training set.
4. Splits the training data across simulated clients and trains a global model using the FedAvg algorithm over multiple communication rounds.
5. Compares federated vs. centralized performance.
6. Uses SHAP (KernelExplainer) to analyze which parts of the ECG waveform drive each class prediction.

## Dataset

- **Source:** MIT-BIH Arrhythmia Database (PhysioNet), downloaded automatically with `wfdb.dl_database`.
- **Records used:** `100`, `101`, `102`, `103` (configurable).
- **Beat extraction:** for each annotated beat, a window of 100 samples before and 100 samples after the R-peak is extracted (200 samples total).
- **Preprocessing:**
  - Classes with fewer than `MIN_CLASS_COUNT` (default 10) samples are filtered out.
  - Each beat is normalized individually (per-beat mean/std normalization).
  - Labels are encoded with `LabelEncoder`.
  - Data is split into train/test sets with stratified sampling (80/20 by default).

## Model

A simple fully connected neural network (`ECGModel`) implemented in PyTorch:

- Input: 200-sample beat window
- `Linear(200 → 64) → ReLU → Linear(64 → 32) → ReLU → Linear(32 → num_classes)`
- Loss: Cross-Entropy
- Optimizer: Adam

## Federated Learning Setup

- **Algorithm:** FedAvg (weighted average of client model parameters, weighted by local dataset size)
- **Simulated clients:** 3 (training data is split across them)
- **Communication rounds:** 15 (configurable)
- **Local epochs per round:** 3 (configurable)
- **Learning rate:** 1e-3
- **Batch size:** 64

Each round: the global model parameters are distributed to all clients, each client trains locally for a fixed number of epochs, and the resulting weights are aggregated back into a new global model, which is then evaluated on the held-out test set.

## Explainability (SHAP)

After training, the notebook uses `shap.KernelExplainer` on the centralized baseline model to estimate feature importance across the 200 timesteps of each beat, relative to the R-peak position. It produces:

- Per-class SHAP summary plots
- Per-class mean absolute SHAP value bar charts
- An overall mean absolute SHAP value chart across all classes

## Requirements

The first cell of the notebook installs the required packages:

```
numpy==1.26.4
wfdb==4.1.2
shap
matplotlib
scikit-learn
pandas==2.2.2
torch
```

This notebook is designed to run in a Google Colab-style environment (it references restarting the runtime after installing dependencies), but it can also run in any standard Jupyter environment with internet access to download the PhysioNet records.

## How to Run

1. Open `ECG_FEDERATED_LEARNING.ipynb` in Jupyter or Google Colab.
2. Run all cells in order (Run All). If NumPy is upgraded past 1.26.4 during install, restart the runtime and re-run.
3. The notebook will:
   - Download the MIT-BIH records into `data/mitdb/`
   - Save all outputs (plots, metrics, reports) into a `results/` folder

## Outputs

All results are written to the `results/` directory, including:

- `train_class_distribution.png`, `test_class_distribution.png` — class distribution plots
- `client_label_distribution.png` — label distribution across simulated clients
- `baseline_metrics.json` — centralized baseline training/validation loss, accuracy, and classification report
- `federated_round_metrics.csv` — per-round federated training/validation metrics
- `federated_metrics.png` — federated accuracy/loss curves compared to the centralized baseline
- `shap_summary_class_*.png` — SHAP summary plot per class
- `shap_bar_per_class.png` — mean absolute SHAP value per class
- `shap_bar_importance.png` — mean absolute SHAP value across all classes

## Configuration

Key parameters can be adjusted near the top of the notebook:

| Parameter | Default | Description |
|---|---|---|
| `RECORDS` | `['100', '101', '102', '103']` | MIT-BIH records to use |
| `LEFT_WINDOW` / `RIGHT_WINDOW` | 100 / 100 | Samples before/after R-peak per beat |
| `TEST_SIZE` | 0.2 | Test split fraction |
| `NUM_CLIENTS` | 3 | Number of simulated federated clients |
| `NUM_ROUNDS` | 15 | Number of federated communication rounds |
| `LOCAL_EPOCHS` | 3 | Local training epochs per client per round |
| `LEARNING_RATE` | 1e-3 | Optimizer learning rate |
| `BATCH_SIZE` | 64 | Training batch size |
| `MIN_CLASS_COUNT` | 10 | Minimum samples required to keep a class |

## Notes

- Data partitioning across clients is done by simple contiguous array splitting (not IID shuffling), which can result in non-uniform class distributions between clients — the notebook visualizes this via `client_label_distribution.png`.
- Reproducibility is set with fixed seeds for both NumPy and PyTorch (`seed=42`).
- The notebook includes a runtime patch for `wfdb`'s annotation parser to maintain compatibility with NumPy 2.x.

## License

No license file is currently included in this repository. Add one if you intend to allow reuse.
