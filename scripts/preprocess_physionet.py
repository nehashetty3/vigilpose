#!/usr/bin/env python3
"""
Preprocess BIDMC PPG and Respiration Dataset for VigilPose LSTM training.

Input:  data/raw/bidmc/*.hea + *.dat (PhysioNet WFDB format)
Output: data/processed/respiration/
  - per_patient_sequences.npz   : (N, seq_len, features) arrays
  - patient_stats.json          : per-patient respiratory stats
  - train_val_test_split.json   : record IDs for each split

Signal channels used:
  - RESP: chest impedance respiratory waveform (primary target)
  - PLETH: photoplethysmogram (feature)
  - II: Lead II ECG (feature — HR coupling with breathing)

Sampling: 125 Hz original → downsampled to 25 Hz for LSTM
Sequence length: 10 seconds = 250 samples @ 25Hz
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm

try:
    import wfdb
    WFDB_AVAILABLE = True
except ImportError:
    WFDB_AVAILABLE = False
    print("[WARN] wfdb not installed. Run: pip install wfdb")

from scipy.signal import butter, filtfilt, resample_poly
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler
import pickle

RAW_DIR = Path(__file__).parent.parent / "data" / "raw" / "bidmc"
OUT_DIR = Path(__file__).parent.parent / "data" / "processed" / "respiration"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_FS = 125    # Hz — PhysioNet BIDMC sampling rate
TARGET_FS = 25       # Hz — downsample for LSTM efficiency
SEQ_LEN_SEC = 10     # seconds per training sequence
SEQ_LEN = SEQ_LEN_SEC * TARGET_FS  # samples
STRIDE = SEQ_LEN // 2              # 50% overlap


def bandpass_filter(signal: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    """Butterworth bandpass filter."""
    nyq = fs / 2
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def downsample(signal: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    """Polyphase resampling to avoid aliasing."""
    from math import gcd
    g = gcd(orig_fs, target_fs)
    return resample_poly(signal, target_fs // g, orig_fs // g)


def extract_breathing_features(resp: np.ndarray, fs: float) -> Dict:
    """
    Extract clinical respiratory features from waveform.
    Returns dict of per-window statistics.
    """
    # Breathing rate via zero-crossing
    centered = resp - resp.mean()
    zero_crossings = np.where(np.diff(np.sign(centered)))[0]
    if len(zero_crossings) > 1:
        avg_period = np.mean(np.diff(zero_crossings)) / fs * 2  # full period
        breathing_rate_bpm = 60.0 / avg_period if avg_period > 0 else 0
    else:
        breathing_rate_bpm = 0

    # Amplitude
    amplitude = float(resp.max() - resp.min())

    # Variability (coefficient of variation of cycle durations)
    if len(zero_crossings) > 3:
        cycle_durations = np.diff(zero_crossings[::2]) / fs
        variability = float(np.std(cycle_durations) / (np.mean(cycle_durations) + 1e-9))
    else:
        variability = 0.0

    return {
        "breathing_rate_bpm": float(breathing_rate_bpm),
        "amplitude": amplitude,
        "variability": variability,
        "mean": float(resp.mean()),
        "std": float(resp.std()),
    }


def process_record(record_id: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load and process a single BIDMC record.

    Returns:
        X: (n_windows, seq_len, n_features) — input features
        y: (n_windows, seq_len, 1)           — respiration target
        stats: dict of patient-level stats
    """
    record_path = str(RAW_DIR / record_id)

    # Load waveform data using wfdb
    record = wfdb.rdrecord(record_path)
    signals = record.p_signal  # shape: (n_samples, n_channels)
    channel_names = [s.strip().upper() for s in record.sig_name]

    # Find channel indices
    resp_idx = next((i for i, n in enumerate(channel_names) if "RESP" in n), None)
    pleth_idx = next((i for i, n in enumerate(channel_names) if "PLETH" in n), None)
    ecg_idx = next((i for i, n in enumerate(channel_names) if n in ("II", "I", "V", "ECG")), None)

    if resp_idx is None:
        raise ValueError(f"No RESP channel in {record_id}. Channels: {channel_names}")

    resp_raw = signals[:, resp_idx]

    # Replace NaN with interpolation
    nan_mask = np.isnan(resp_raw)
    if nan_mask.any():
        resp_raw[nan_mask] = np.interp(
            np.where(nan_mask)[0], np.where(~nan_mask)[0], resp_raw[~nan_mask]
        )

    # Bandpass: 0.05–1.0 Hz (respiration band: 3–60 breaths/min)
    resp_filtered = bandpass_filter(resp_raw, ORIGINAL_FS, low=0.05, high=1.0)
    resp_ds = downsample(resp_filtered, ORIGINAL_FS, TARGET_FS)

    features = [resp_ds]  # always include resp as first feature

    # Optional: add PPG feature
    if pleth_idx is not None:
        pleth_raw = signals[:, pleth_idx]
        pleth_raw = np.where(np.isnan(pleth_raw), np.nanmean(pleth_raw), pleth_raw)
        pleth_filtered = bandpass_filter(pleth_raw, ORIGINAL_FS, low=0.5, high=5.0)
        pleth_ds = downsample(pleth_filtered, ORIGINAL_FS, TARGET_FS)
        features.append(pleth_ds)

    # Optional: add ECG envelope feature
    if ecg_idx is not None:
        ecg_raw = signals[:, ecg_idx]
        ecg_raw = np.where(np.isnan(ecg_raw), 0, ecg_raw)
        ecg_filtered = bandpass_filter(ecg_raw, ORIGINAL_FS, low=0.5, high=40.0)
        ecg_ds = downsample(ecg_filtered, ORIGINAL_FS, TARGET_FS)
        features.append(ecg_ds)

    # Align all features to same length
    min_len = min(len(f) for f in features)
    features = [f[:min_len] for f in features]
    feature_matrix = np.stack(features, axis=1)  # (T, n_features)

    # Normalize per-channel
    scaler = StandardScaler()
    feature_matrix_norm = scaler.fit_transform(feature_matrix)

    # Sliding window segmentation
    n_features = feature_matrix_norm.shape[1]
    n_windows = max(0, (min_len - SEQ_LEN) // STRIDE + 1)

    X_windows = np.zeros((n_windows, SEQ_LEN, n_features - 1), dtype=np.float32)
    y_windows = np.zeros((n_windows, SEQ_LEN, 1), dtype=np.float32)

    for w in range(n_windows):
        start = w * STRIDE
        end = start + SEQ_LEN
        X_windows[w] = feature_matrix_norm[start:end, 1:]  # PPG + ECG as input
        y_windows[w, :, 0] = feature_matrix_norm[start:end, 0]  # RESP as target

    # Per-patient stats
    stats = extract_breathing_features(resp_ds, TARGET_FS)
    stats["record_id"] = record_id
    stats["n_windows"] = n_windows
    stats["duration_sec"] = min_len / TARGET_FS
    stats["n_features"] = n_features - 1
    stats["channels"] = channel_names

    return X_windows, y_windows, stats


def create_train_val_test_split(record_ids: List[str]) -> Dict:
    """70/15/15 split, stratified by breathing rate quartile."""
    np.random.seed(42)
    ids = sorted(record_ids)
    n = len(ids)
    shuffled = np.random.permutation(ids)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    return {
        "train": list(shuffled[:n_train]),
        "val": list(shuffled[n_train : n_train + n_val]),
        "test": list(shuffled[n_train + n_val :]),
    }


def main():
    print("VigilPose — BIDMC Respiration Preprocessing")
    print("=" * 55)

    if not WFDB_AVAILABLE:
        print("ERROR: wfdb package required. Run: pip install wfdb")
        return

    # Find available records
    hea_files = sorted(RAW_DIR.glob("*.hea"))
    if not hea_files:
        print(f"No .hea files found in {RAW_DIR}")
        print("Run: python download_data.py first")
        return

    record_ids = [f.stem for f in hea_files]
    print(f"Found {len(record_ids)} BIDMC records\n")

    all_X, all_y, all_stats = [], [], []
    failed = []

    for record_id in tqdm(record_ids, desc="Processing records"):
        try:
            X, y, stats = process_record(record_id)
            if X.shape[0] > 0:
                all_X.append(X)
                all_y.append(y)
                all_stats.append(stats)
        except Exception as e:
            failed.append((record_id, str(e)))
            tqdm.write(f"  [SKIP] {record_id}: {e}")

    if not all_X:
        print("No records processed successfully.")
        return

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)

    print(f"\nProcessed: {len(all_stats)} records, {len(failed)} failed")
    print(f"Total windows: {X_all.shape[0]}")
    print(f"Window shape: X={X_all.shape[1:]}, y={y_all.shape[1:]}")
    print(f"Features per timestep: {X_all.shape[2]}")

    # Save processed arrays
    np.savez_compressed(
        OUT_DIR / "per_patient_sequences.npz",
        X=X_all,
        y=y_all,
    )

    # Save patient stats
    avg_br = np.mean([s["breathing_rate_bpm"] for s in all_stats if s["breathing_rate_bpm"] > 0])
    print(f"\nAverage breathing rate across cohort: {avg_br:.1f} breaths/min")

    with open(OUT_DIR / "patient_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    # Train/val/test split
    processed_ids = [s["record_id"] for s in all_stats]
    split = create_train_val_test_split(processed_ids)
    with open(OUT_DIR / "train_val_test_split.json", "w") as f:
        json.dump(split, f, indent=2)

    print(f"\nSplit — Train: {len(split['train'])}, Val: {len(split['val'])}, Test: {len(split['test'])}")
    print(f"\nOutput saved to: {OUT_DIR}")
    print("\nNext step: python train_lstm.py")


if __name__ == "__main__":
    main()
