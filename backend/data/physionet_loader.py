"""
PhysioNet BIDMC data loader for VigilPose inference and evaluation.
"""
import json
import numpy as np
from pathlib import Path
from typing import Generator, Tuple, Optional

PROCESSED_DIR = Path(__file__).parent.parent.parent / "data" / "processed" / "respiration"


def load_processed_sequences() -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load preprocessed sequences. Returns (X, y) or None if not available."""
    path = PROCESSED_DIR / "per_patient_sequences.npz"
    if not path.exists():
        return None
    data = np.load(path)
    return data["X"], data["y"]


def load_patient_stats():
    """Load per-patient respiratory statistics."""
    path = PROCESSED_DIR / "patient_stats.json"
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def stream_patient_data(record_id: str, fs: int = 25) -> Generator:
    """
    Stream preprocessed data for a specific patient record.
    Yields one timestep at a time for real-time simulation.
    """
    data = load_processed_sequences()
    if data is None:
        # Generate synthetic data if no processed data available
        yield from _synthetic_stream(fs)
        return

    X, y = data
    # Stream first available sequence
    if len(X) > 0:
        seq = X[0]  # (seq_len, features)
        for t in range(len(seq)):
            yield {
                "features": seq[t].tolist(),
                "resp_true": float(y[0, t, 0]),
                "timestep": t,
            }


def _synthetic_stream(fs: int = 25):
    """Synthetic data stream for development/demo."""
    import time
    t = 0
    while True:
        phase = (t * 0.25 * 2 * 3.14159) % (2 * 3.14159)
        ppg = 0.8 * np.sin(phase) + 0.05 * np.random.randn()
        ecg = 0.3 * np.sin(phase * 1.1) + 0.02 * np.random.randn()
        resp = np.sin(phase) + 0.05 * np.random.randn()
        yield {"features": [ppg, ecg], "resp_true": float(resp), "timestep": t}
        t += 1
        time.sleep(1.0 / fs)
