#!/usr/bin/env python3
"""
Preprocess NYU Depth V2 dataset for VigilPose surface reconstruction.

Input:  data/raw/nyu_depth/nyu_depth_v2_labeled.mat
Output: data/processed/depth/
  - surface_patches.npz   : cropped torso-region depth patches
  - surface_stats.json    : normalization statistics
  - sample_frames.npy     : 100 sample frames for visualization

The NYU Depth V2 dataset contains 1449 RGBD frames of indoor scenes.
We extract regions that simulate body surface topology for training
the surface reconstruction + drift detection pipeline.

Reference: Silberman, N., Hoiem, D., Kohli, P., & Fergus, R. (2012).
Indoor segmentation and support inference from rgbd images.
ECCV 2012. https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html
"""

import json
import numpy as np
from pathlib import Path
from typing import Tuple, List
import warnings

warnings.filterwarnings("ignore")

RAW_MAT = Path(__file__).parent.parent / "data" / "raw" / "nyu_depth" / "nyu_depth_v2_labeled.mat"
FALLBACK_DIR = Path(__file__).parent.parent / "data" / "raw" / "nyu_depth" / "synthetic_fallback"
OUT_DIR = Path(__file__).parent.parent / "data" / "processed" / "depth"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PATCH_H, PATCH_W = 128, 128   # output patch size
MAX_DEPTH_MM = 3000            # clip at 3m


def load_nyu_mat(mat_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load NYU Depth V2 .mat file.
    Returns (rgb_images, depth_images) as numpy arrays.
    rgb:   (1449, 480, 640, 3) uint8
    depth: (1449, 480, 640)    float32 in meters
    """
    try:
        import h5py
        with h5py.File(mat_path, "r") as f:
            # NYU mat is stored transposed in HDF5
            depths = np.array(f["depths"]).transpose(0, 2, 1)   # (1449, 480, 640)
            images = np.array(f["images"]).transpose(0, 3, 2, 1)  # (1449, 480, 640, 3)
        return images, depths
    except Exception as e:
        raise RuntimeError(f"Failed to load NYU Depth mat: {e}")


def extract_surface_patch(depth_frame: np.ndarray, patch_h: int, patch_w: int) -> np.ndarray:
    """
    Extract the central region of a depth frame (simulates body surface FOV).
    Normalizes depth to be relative to mean surface distance.
    """
    H, W = depth_frame.shape
    cy, cx = H // 2, W // 2
    y0, y1 = cy - patch_h // 2, cy + patch_h // 2
    x0, x1 = cx - patch_w // 2, cx + patch_w // 2
    patch = depth_frame[y0:y1, x0:x1].copy()

    # Convert to mm
    patch_mm = patch * 1000.0

    # Clip unrealistic values
    patch_mm = np.clip(patch_mm, 200, MAX_DEPTH_MM)

    # Normalize relative to median (simulate surface-relative displacement)
    median_depth = np.median(patch_mm[patch_mm > 200])
    patch_relative = patch_mm - median_depth

    return patch_relative.astype(np.float32)


def compute_surface_drift(patches: np.ndarray, reference_idx: int = 0) -> np.ndarray:
    """
    Compute point-by-point drift from a reference frame.
    This mirrors the inter-session anatomical drift detection in VigilPose.

    Returns: (N, H, W) drift maps in mm
    """
    reference = patches[reference_idx]
    drifts = patches - reference
    return drifts


def generate_motion_sequences(patches: np.ndarray, seq_len: int = 50) -> np.ndarray:
    """
    Create sliding-window sequences of depth patches for motion analysis.
    Returns: (n_seq, seq_len, H, W)
    """
    N = patches.shape[0]
    n_seq = max(0, N - seq_len + 1)
    sequences = np.zeros((n_seq, seq_len, PATCH_H, PATCH_W), dtype=np.float32)
    for i in range(n_seq):
        sequences[i] = patches[i : i + seq_len]
    return sequences


def process_nyu_data():
    """Main processing pipeline for NYU Depth V2."""
    print("Loading NYU Depth V2...")
    images, depths = load_nyu_mat(RAW_MAT)
    print(f"Loaded {depths.shape[0]} frames, shape {depths.shape[1:]}")

    patches = []
    for i in range(depths.shape[0]):
        patch = extract_surface_patch(depths[i], PATCH_H, PATCH_W)
        patches.append(patch)

    patches = np.stack(patches)  # (1449, 128, 128)
    return patches


def process_fallback_data():
    """Process synthetic fallback depth data."""
    print("Loading synthetic fallback depth data...")
    frames = np.load(FALLBACK_DIR / "depth_frames.npy")
    print(f"Loaded {frames.shape[0]} synthetic frames, shape {frames.shape[1:]}")

    from PIL import Image
    patches = []
    for i in range(frames.shape[0]):
        frame = frames[i]
        # Resize to patch size
        img = Image.fromarray(frame).resize((PATCH_W, PATCH_H), Image.BILINEAR)
        patch = np.array(img, dtype=np.float32)
        patches.append(patch)

    return np.stack(patches)


def main():
    print("VigilPose — Depth Surface Preprocessing")
    print("=" * 50)

    # Choose data source
    if RAW_MAT.exists():
        patches = process_nyu_data()
        data_source = "nyu_depth_v2"
    elif (FALLBACK_DIR / "depth_frames.npy").exists():
        print("[INFO] Using synthetic fallback depth data")
        patches = process_fallback_data()
        data_source = "synthetic_fallback"
    else:
        print("No depth data found. Run: python download_data.py first")
        return

    print(f"Patches shape: {patches.shape}")

    # Compute drift maps
    print("Computing surface drift maps...")
    drifts = compute_surface_drift(patches)

    # Global statistics
    stats = {
        "data_source": data_source,
        "n_frames": int(patches.shape[0]),
        "patch_size": [PATCH_H, PATCH_W],
        "depth_mean_mm": float(np.mean(patches)),
        "depth_std_mm": float(np.std(patches)),
        "drift_mean_mm": float(np.mean(np.abs(drifts))),
        "drift_max_mm": float(np.max(np.abs(drifts))),
        "drift_p95_mm": float(np.percentile(np.abs(drifts), 95)),
    }

    print(f"\nSurface statistics:")
    print(f"  Mean depth deviation: {stats['depth_mean_mm']:.1f} mm")
    print(f"  Drift 95th percentile: {stats['drift_p95_mm']:.1f} mm")

    # Save
    print("\nSaving processed data...")
    np.savez_compressed(
        OUT_DIR / "surface_patches.npz",
        patches=patches,
        drifts=drifts,
    )

    # Save sample frames for visualization
    sample_indices = np.linspace(0, len(patches) - 1, 100, dtype=int)
    np.save(OUT_DIR / "sample_frames.npy", patches[sample_indices])

    with open(OUT_DIR / "surface_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nOutput saved to: {OUT_DIR}")
    print(f"  surface_patches.npz — {patches.shape}")
    print(f"  sample_frames.npy   — 100 samples for viz")
    print(f"  surface_stats.json  — normalization stats")
    print("\nNext step: python train_lstm.py")


if __name__ == "__main__":
    main()
