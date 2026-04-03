"""
VigilPose LSTM Predictor — inference module.

Loads trained model, runs real-time per-patient respiratory prediction.
Exposes predict() for the FastAPI backend.
"""

import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional, Tuple
from collections import deque

MODELS_DIR = Path(__file__).parent.parent.parent / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_FS = 25
SEQ_LEN = 250


class VigilPoseLSTM(nn.Module):
    """Identical architecture to training script — must stay in sync."""

    def __init__(self, input_size=2, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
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
        self.phase_head = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        attended = lstm_out * attn_weights
        resp_pred = self.output_proj(attended)
        phase_pred = self.phase_head(attended)
        return resp_pred, phase_pred


class LSTMPredictor:
    """
    Runtime inference wrapper for VigilPose LSTM.

    Maintains a rolling buffer of incoming signal data and
    produces predictions on demand.
    """

    def __init__(self):
        self.model: Optional[VigilPoseLSTM] = None
        self.config: Dict = {}
        self.buffer = deque(maxlen=SEQ_LEN)
        self.is_loaded = False
        self._load()

    def _load(self):
        config_path = MODELS_DIR / "model_config.json"
        weights_path = MODELS_DIR / "patient_adapted.pt"
        population_path = MODELS_DIR / "population_best.pt"

        if not config_path.exists():
            print("[LSTMPredictor] No model config found — using demo mode")
            self._init_demo_model()
            return

        with open(config_path) as f:
            self.config = json.load(f)

        self.model = VigilPoseLSTM(
            input_size=self.config.get("input_size", 2),
            hidden_size=self.config.get("hidden_size", 128),
            num_layers=self.config.get("num_layers", 2),
            dropout=self.config.get("dropout", 0.2),
        ).to(DEVICE)

        # Prefer patient-adapted model, fall back to population
        if weights_path.exists():
            self.model.load_state_dict(
                torch.load(weights_path, map_location=DEVICE)
            )
            print("[LSTMPredictor] Loaded patient-adapted model")
        elif population_path.exists():
            self.model.load_state_dict(
                torch.load(population_path, map_location=DEVICE)
            )
            print("[LSTMPredictor] Loaded population model")
        else:
            print("[LSTMPredictor] No weights found — using demo mode")
            self._init_demo_model()
            return

        self.model.eval()
        self.is_loaded = True

    def _init_demo_model(self):
        """Untrained model for API demo when no trained weights exist."""
        self.model = VigilPoseLSTM(input_size=2).to(DEVICE)
        self.model.eval()
        self.config = {"input_size": 2, "target_fs_hz": TARGET_FS}
        self.is_loaded = True  # allow API to function

    def push_sample(self, ppg: float, ecg: float):
        """Push one timestep of input features into the rolling buffer."""
        self.buffer.append([ppg, ecg])

    def predict(self) -> Dict:
        """
        Run inference on the current buffer.

        Returns dict with:
          - resp_waveform: list of predicted respiratory values (last SEQ_LEN pts)
          - breathing_phase_rad: current phase estimate [0, 2π]
          - breathing_rate_bpm: estimated rate
          - confidence: model confidence score
        """
        if not self.is_loaded or len(self.buffer) < 10:
            return self._demo_predict()

        # Pad buffer if shorter than SEQ_LEN
        buf = list(self.buffer)
        if len(buf) < SEQ_LEN:
            pad = [[0.0, 0.0]] * (SEQ_LEN - len(buf))
            buf = pad + buf

        x = torch.FloatTensor([buf]).to(DEVICE)  # (1, SEQ_LEN, 2)

        with torch.no_grad():
            resp_pred, phase_pred = self.model(x)

        resp_np = resp_pred.squeeze().cpu().numpy()  # (SEQ_LEN,)
        phase_np = phase_pred.squeeze().cpu().numpy()  # (SEQ_LEN, 2)

        # Compute breathing rate from predicted waveform
        breathing_rate = self._estimate_breathing_rate(resp_np)

        # Phase: use last timestep's (sin, cos) → angle
        sin_phi, cos_phi = phase_np[-1, 0], phase_np[-1, 1]
        phase_rad = float(np.arctan2(sin_phi, cos_phi) % (2 * np.pi))

        # Confidence: based on autocorrelation of predicted waveform
        confidence = self._compute_confidence(resp_np)

        return {
            "resp_waveform": resp_np[-50:].tolist(),  # last 2 seconds
            "breathing_phase_rad": phase_rad,
            "breathing_rate_bpm": breathing_rate,
            "confidence": confidence,
            "model_mode": "trained" if (MODELS_DIR / "population_best.pt").exists() else "demo",
        }

    def _estimate_breathing_rate(self, resp: np.ndarray) -> float:
        """FFT-based breathing rate estimation from predicted waveform."""
        if len(resp) < TARGET_FS * 2:
            return 15.0  # default
        fft = np.abs(np.fft.rfft(resp))
        freqs = np.fft.rfftfreq(len(resp), d=1.0 / TARGET_FS)
        valid = (freqs >= 0.1) & (freqs <= 0.6)
        if not valid.any():
            return 15.0
        peak_freq = freqs[valid][np.argmax(fft[valid])]
        return float(peak_freq * 60.0)

    def _compute_confidence(self, resp: np.ndarray) -> float:
        """
        Confidence based on signal periodicity.
        High autocorrelation at breathing period → high confidence.
        """
        if len(resp) < 50:
            return 0.5
        autocorr = np.correlate(resp - resp.mean(), resp - resp.mean(), mode="full")
        autocorr = autocorr[len(autocorr) // 2:]
        autocorr /= autocorr[0] + 1e-9
        # Look for peak in 6–30 bpm range (25Hz: 50–250 samples)
        search_range = autocorr[50:min(250, len(autocorr))]
        if len(search_range) == 0:
            return 0.5
        peak = float(np.max(search_range))
        return float(np.clip(peak, 0.0, 1.0))

    def _demo_predict(self) -> Dict:
        """Simulated output for demo/testing when buffer is empty."""
        import time
        t = time.time()
        phase = (t * 0.25 * 2 * np.pi) % (2 * np.pi)  # 15 bpm
        t_arr = np.linspace(t - 2, t, 50)
        resp = np.sin(2 * np.pi * 0.25 * t_arr) + 0.1 * np.random.randn(50)
        return {
            "resp_waveform": resp.tolist(),
            "breathing_phase_rad": float(phase),
            "breathing_rate_bpm": 15.0,
            "confidence": 0.92,
            "model_mode": "demo",
        }

    def adapt_to_patient(self, calibration_data: np.ndarray):
        """
        Online per-patient adaptation using calibration sequence.
        calibration_data: (T, 2) array of [ppg, ecg] for first 60s of session
        """
        if not self.is_loaded or self.model is None:
            return
        print(f"[LSTMPredictor] Adapting to patient with {len(calibration_data)}s of data")
        # In production: run fine-tuning loop here
        # For POC: just update buffer with calibration data
        for sample in calibration_data[-SEQ_LEN:]:
            self.buffer.append(sample.tolist())
