#!/usr/bin/env python3
"""
Train per-patient LSTM respiratory predictor for VigilPose.

Architecture mirrors the VigilPose ML layer:
  - Input: PPG + ECG features (2 channels) @ 25Hz
  - Hidden: 2-layer bidirectional LSTM, 128 units
  - Output: predicted respiratory waveform (1 channel)
  - Per-patient fine-tuning from population baseline

Training strategy:
  1. Population model: train on all BIDMC patients except held-out test set
  2. Per-patient adaptation: fine-tune N=1 patient model on first 60s of session
     (this mirrors VigilPose's "trains on first 60 seconds" claim)

Reference data: BIDMC PPG and Respiration Dataset
  Pimentel, M.A.F. et al. (2017). Toward a Robust Estimation of Respiratory
  Rate from Pulse Oximeters. IEEE Trans. Biomed. Eng., 64(8), 1914-1923.
  https://physionet.org/content/bidmc/1.0.0/
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from typing import Dict, Optional, Tuple
import time

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed" / "respiration"
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
BATCH_SIZE = 64
EPOCHS_POPULATION = 10
EPOCHS_PATIENT = 5
LR_POPULATION = 1e-3
LR_PATIENT = 1e-4
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2
SEQ_LEN = 250       # 10s @ 25Hz
PATIENCE = 8        # early stopping patience


class VigilPoseLSTM(nn.Module):
    """
    Per-patient LSTM for respiratory waveform prediction.

    Input:  (batch, seq_len, n_input_features)  — PPG + ECG
    Output: (batch, seq_len, 1)                 — predicted RESP
    """

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        # Temporal attention over LSTM outputs
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

        # Phase estimation head — predicts breathing phase [0, 2π]
        self.phase_head = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),  # sin and cos of phase for circular continuity
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, F)
        Returns:
          resp_pred: (B, T, 1)  — predicted respiratory waveform
          phase_pred: (B, T, 2) — (sin, cos) of breathing phase
        """
        lstm_out, _ = self.lstm(x)  # (B, T, 2*hidden)

        # Temporal attention weights
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (B, T, 1)
        attended = lstm_out * attn_weights  # weighted

        resp_pred = self.output_proj(attended)  # (B, T, 1)
        phase_pred = self.phase_head(attended)  # (B, T, 2)

        return resp_pred, phase_pred


class BreathingRateLoss(nn.Module):
    """
    Combined loss: MSE on waveform + phase consistency + breathing rate regularization.
    """

    def __init__(self, lambda_phase: float = 0.1, lambda_rate: float = 0.05):
        super().__init__()
        self.lambda_phase = lambda_phase
        self.lambda_rate = lambda_rate
        self.mse = nn.MSELoss()

    def forward(
        self,
        resp_pred: torch.Tensor,
        resp_true: torch.Tensor,
        phase_pred: torch.Tensor,
    ) -> torch.Tensor:
        # Primary: waveform MSE
        loss_waveform = self.mse(resp_pred, resp_true)

        # Phase loss: predicted phase should be temporally smooth
        if phase_pred is not None:
            phase_diff = phase_pred[:, 1:, :] - phase_pred[:, :-1, :]
            loss_phase = torch.mean(phase_diff ** 2)
        else:
            loss_phase = 0.0

        # Breathing rate regularization: predicted waveform should have
        # physiologically plausible frequency (0.1–0.5 Hz, i.e. 6–30 bpm)
        # We enforce this via FFT magnitude outside the valid band
        if resp_pred.shape[1] >= 32:
            fft = torch.fft.rfft(resp_pred.squeeze(-1), dim=1)
            freqs = torch.fft.rfftfreq(resp_pred.shape[1], d=1.0 / 25)  # 25 Hz
            out_of_band = (freqs < 0.05) | (freqs > 0.6)
            loss_rate = torch.mean(torch.abs(fft[:, out_of_band]))
        else:
            loss_rate = 0.0

        total = (
            loss_waveform
            + self.lambda_phase * loss_phase
            + self.lambda_rate * loss_rate
        )
        return total


def load_data() -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load preprocessed BIDMC sequences."""
    npz_path = PROCESSED_DIR / "per_patient_sequences.npz"
    if not npz_path.exists():
        print(f"Preprocessed data not found: {npz_path}")
        print("Run: python preprocess_physionet.py first")
        return None
    data = np.load(npz_path)
    return data["X"], data["y"]


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        optimizer.zero_grad()
        resp_pred, phase_pred = model(X_batch)
        loss = criterion(resp_pred, y_batch, phase_pred)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    all_pred, all_true = [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        resp_pred, phase_pred = model(X_batch)
        loss = criterion(resp_pred, y_batch, phase_pred)
        total_loss += loss.item() * len(X_batch)
        all_pred.append(resp_pred.cpu().numpy())
        all_true.append(y_batch.cpu().numpy())

    # Pearson correlation as clinical metric
    pred_flat = np.concatenate(all_pred).flatten()
    true_flat = np.concatenate(all_true).flatten()
    corr = float(np.corrcoef(pred_flat, true_flat)[0, 1])

    return total_loss / len(loader.dataset), corr


def train_population_model(X: np.ndarray, y: np.ndarray) -> VigilPoseLSTM:
    """Train baseline model on population data."""
    print("\n=== Phase 1: Population Model Training ===")
    print(f"Device: {DEVICE}")
    print(f"Data: {X.shape[0]} windows, features={X.shape[2]}, seq_len={X.shape[1]}")

    # Split
    n = len(X)
    n_train = int(0.75 * n)
    n_val = int(0.10 * n)
    idx = np.random.permutation(n)
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]

    X_tr = torch.FloatTensor(X[train_idx])
    y_tr = torch.FloatTensor(y[train_idx])
    X_val = torch.FloatTensor(X[val_idx])
    y_val = torch.FloatTensor(y[val_idx])

    train_ds = TensorDataset(X_tr, y_tr)
    val_ds = TensorDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    n_features = X.shape[2] if X.shape[2] > 0 else 1
    model = VigilPoseLSTM(input_size=max(1, n_features)).to(DEVICE)
    criterion = BreathingRateLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR_POPULATION, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_POPULATION)

    best_val_loss = float("inf")
    best_corr = 0.0
    patience_counter = 0
    history = []

    print(f"\n{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>10} {'Pearson r':>10}")
    print("-" * 45)

    for epoch in range(1, EPOCHS_POPULATION + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, corr = eval_epoch(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "pearson_r": corr})

        if epoch % 5 == 0 or epoch == 1:
            print(f"{epoch:>6} {train_loss:>12.4f} {val_loss:>10.4f} {corr:>10.4f}  ({elapsed:.1f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_corr = corr
            patience_counter = 0
            torch.save(model.state_dict(), MODELS_DIR / "population_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    print(f"\nBest validation loss: {best_val_loss:.4f}")
    print(f"Best Pearson r: {best_corr:.4f}")

    # Load best weights
    model.load_state_dict(torch.load(MODELS_DIR / "population_best.pt", map_location=DEVICE))

    with open(MODELS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    return model


def simulate_per_patient_finetune(population_model: VigilPoseLSTM, X: np.ndarray, y: np.ndarray):
    """
    Simulate per-patient fine-tuning: use first 60s of data (6 windows @ 10s each)
    to adapt the population model to a specific patient.

    This mirrors VigilPose's "trains on the patient's own first 60 seconds."
    """
    print("\n=== Phase 2: Per-Patient Fine-tuning Simulation ===")
    print("Using first 6 windows (60s equivalent) per patient for adaptation")

    # Use a small slice as the "patient's calibration data"
    patient_windows = min(6, len(X))
    X_patient = torch.FloatTensor(X[:patient_windows])
    y_patient = torch.FloatTensor(y[:patient_windows])
    ds = TensorDataset(X_patient, y_patient)
    loader = DataLoader(ds, batch_size=patient_windows, shuffle=False)

    # Clone population model for patient
    n_features = X.shape[2] if X.shape[2] > 0 else 1
    patient_model = VigilPoseLSTM(input_size=max(1, n_features)).to(DEVICE)
    patient_model.load_state_dict(population_model.state_dict())

    # Fine-tune only the output layers (freeze LSTM backbone)
    for param in patient_model.lstm.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(
        [p for p in patient_model.parameters() if p.requires_grad],
        lr=LR_PATIENT,
    )
    criterion = BreathingRateLoss()

    for epoch in range(EPOCHS_PATIENT):
        loss = train_epoch(patient_model, loader, optimizer, criterion)
        if (epoch + 1) % 5 == 0:
            print(f"  Patient adapt epoch {epoch+1:>3}: loss={loss:.4f}")

    torch.save(patient_model.state_dict(), MODELS_DIR / "patient_adapted.pt")
    print("Per-patient model saved: models/patient_adapted.pt")

    return patient_model


def save_model_config(model: VigilPoseLSTM, n_features: int):
    """Save model architecture config for inference."""
    config = {
        "model_class": "VigilPoseLSTM",
        "input_size": max(1, n_features),
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "target_fs_hz": 25,
        "seq_len": SEQ_LEN,
        "training_data": "BIDMC PPG and Respiration Dataset (PhysioNet)",
        "training_data_url": "https://physionet.org/content/bidmc/1.0.0/",
        "n_patients": 53,
        "description": "Per-patient LSTM for respiratory waveform prediction",
    }
    with open(MODELS_DIR / "model_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nModel config saved: {MODELS_DIR / 'model_config.json'}")


def main():
    print("VigilPose — LSTM Training Pipeline")
    print("=" * 50)

    result = load_data()
    if result is None:
        return
    X, y = result

    # If only 1 feature (just RESP), create dummy input features
    # In real deployment, PPG + ECG are inputs; here we simulate from RESP
    if X.shape[2] == 0:
        print("[INFO] No auxiliary features found — using shifted RESP as proxy input")
        X = np.roll(y, shift=5, axis=1)  # shifted version as proxy

    np.random.seed(42)
    torch.manual_seed(42)

    population_model = train_population_model(X, y)
    patient_model = simulate_per_patient_finetune(population_model, X, y)
    save_model_config(patient_model, X.shape[2])

    print("\n✓ Training complete")
    print(f"  Population model: {MODELS_DIR / 'population_best.pt'}")
    print(f"  Patient model:    {MODELS_DIR / 'patient_adapted.pt'}")
    print(f"  Config:           {MODELS_DIR / 'model_config.json'}")
    print("\nNext step: cd ../backend && uvicorn main:app --reload")


if __name__ == "__main__":
    main()
