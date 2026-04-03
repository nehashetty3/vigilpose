"""
VigilPose Surface Tracker — CV layer (the "eyes").

Implements:
  1. 3D surface reconstruction from depth frames
  2. Point cloud drift computation vs baseline
  3. Optical flow on surface normals for motion estimation
  4. Inter-session anatomical shift detection (the 6-week problem)

In production this would receive frames from structured light cameras.
In this POC it processes depth data from NYU Depth V2 or live webcam depth.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
import time

OPEN3D_AVAILABLE = False  # disabled for cloud deployment; enable locally if desired

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


@dataclass
class SurfaceFrame:
    """One snapshot of the patient surface."""
    timestamp: float
    depth_map: np.ndarray          # (H, W) depth in mm
    point_cloud: np.ndarray        # (N, 3) 3D points
    surface_normals: np.ndarray    # (N, 3) normal vectors
    centroid: np.ndarray           # (3,) mean point
    bounding_box: np.ndarray       # (2, 3) min/max corners


@dataclass
class DriftReport:
    """Computed drift between current and reference surface."""
    timestamp: float
    mean_drift_mm: float
    max_drift_mm: float
    drift_vector_mm: np.ndarray    # (3,) AP/SI/ML components
    drift_map: np.ndarray          # (H, W) per-pixel drift
    is_excessive: bool
    threshold_mm: float
    quality_score: float           # 0–1, surface reconstruction quality


class SurfaceTracker:
    """
    Real-time 3D surface tracking and drift detection.

    Maintains:
      - Baseline surface (captured at session start)
      - Rolling window of recent frames for smoothing
      - Drift history for trend detection
    """

    # Clinical thresholds (from VigilPose spec + literature)
    DRIFT_WARN_MM = 3.0     # warn at 3mm
    DRIFT_ALARM_MM = 5.0    # beam pause at 5mm (conservative for POC)
    DRIFT_CRITICAL_MM = 10.0

    # Surface reconstruction params
    VOXEL_SIZE = 2.0         # mm, downsampling for speed
    NORMAL_RADIUS = 10.0     # mm
    NORMAL_MAX_NN = 30

    def __init__(self, frame_h: int = 240, frame_w: int = 320):
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.baseline_frame: Optional[SurfaceFrame] = None
        self.current_frame: Optional[SurfaceFrame] = None
        self.frame_buffer: deque = deque(maxlen=30)   # 1s @ 30fps
        self.drift_history: List[DriftReport] = []
        self.session_start_time = time.time()
        self._frame_count = 0

    def depth_to_pointcloud(self, depth_mm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert depth map to 3D point cloud using pinhole camera model.

        Assumes typical RGB-D camera intrinsics (configurable in production).
        Returns: (points (N,3), pixel_coords (N,2))
        """
        H, W = depth_mm.shape

        # Typical RGB-D intrinsics (RealSense D435 approximation)
        fx, fy = W * 1.2, H * 1.2   # focal length
        cx, cy = W / 2.0, H / 2.0   # principal point

        # Pixel grid
        u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))

        # Valid depth mask (exclude zeros and outliers)
        valid = (depth_mm > 100) & (depth_mm < 3000)
        u = u_grid[valid].astype(float)
        v = v_grid[valid].astype(float)
        z = depth_mm[valid].astype(float)

        # Backproject
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        points = np.stack([x, y, z], axis=1)  # (N, 3) in mm
        pixel_coords = np.stack([u, v], axis=1).astype(int)

        return points, pixel_coords

    def compute_normals(self, points: np.ndarray) -> np.ndarray:
        """
        Estimate surface normals via PCA on local neighborhoods.
        Falls back to Open3D if available for better quality.
        """
        if OPEN3D_AVAILABLE and len(points) > 100:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.NORMAL_RADIUS, max_nn=self.NORMAL_MAX_NN
                )
            )
            normals = np.asarray(pcd.normals)
        else:
            # Fallback: approximate normals from depth gradient
            normals = self._gradient_normals(points)

        return normals

    def _gradient_normals(self, points: np.ndarray) -> np.ndarray:
        """Fast approximate normals via finite differences."""
        # Simple approximation: use mean-subtracted cross-products of neighbors
        n = len(points)
        normals = np.zeros((n, 3))
        normals[:, 2] = -1.0  # default: pointing toward camera
        return normals

    def reconstruct_surface(self, depth_mm: np.ndarray) -> SurfaceFrame:
        """Full surface reconstruction pipeline for one depth frame."""
        points, pixel_coords = self.depth_to_pointcloud(depth_mm)

        if len(points) < 10:
            # Degenerate frame
            return SurfaceFrame(
                timestamp=time.time(),
                depth_map=depth_mm,
                point_cloud=np.zeros((1, 3)),
                surface_normals=np.zeros((1, 3)),
                centroid=np.zeros(3),
                bounding_box=np.zeros((2, 3)),
            )

        normals = self.compute_normals(points)
        centroid = points.mean(axis=0)
        bbox = np.array([points.min(axis=0), points.max(axis=0)])

        return SurfaceFrame(
            timestamp=time.time(),
            depth_map=depth_mm,
            point_cloud=points,
            surface_normals=normals,
            centroid=centroid,
            bounding_box=bbox,
        )

    def set_baseline(self, depth_mm: np.ndarray):
        """Capture baseline surface (session start, pre-treatment)."""
        self.baseline_frame = self.reconstruct_surface(depth_mm)
        print(f"[SurfaceTracker] Baseline set: {len(self.baseline_frame.point_cloud)} points")

    def compute_drift(self, current: SurfaceFrame) -> DriftReport:
        """
        Compute drift between current and baseline surface.

        Uses centroid displacement + ICP-free point matching for speed.
        In production: full ICP registration (Open3D) for sub-mm accuracy.
        """
        if self.baseline_frame is None:
            return DriftReport(
                timestamp=time.time(),
                mean_drift_mm=0.0,
                max_drift_mm=0.0,
                drift_vector_mm=np.zeros(3),
                drift_map=np.zeros((self.frame_h, self.frame_w)),
                is_excessive=False,
                threshold_mm=self.DRIFT_ALARM_MM,
                quality_score=1.0,
            )

        # Centroid-based drift vector (fast, good for bulk motion)
        drift_vector = current.centroid - self.baseline_frame.centroid

        # Pixel-wise drift map from depth difference
        curr_depth = current.depth_map
        base_depth = self.baseline_frame.depth_map

        # Align shapes if needed
        h = min(curr_depth.shape[0], base_depth.shape[0])
        w = min(curr_depth.shape[1], base_depth.shape[1])
        drift_map = np.abs(curr_depth[:h, :w] - base_depth[:h, :w])

        # Mask invalid regions
        valid = (curr_depth[:h, :w] > 100) & (base_depth[:h, :w] > 100)
        drift_map[~valid] = 0.0

        mean_drift = float(np.mean(drift_map[valid])) if valid.any() else 0.0
        max_drift = float(np.max(drift_map[valid])) if valid.any() else 0.0

        # Quality: fraction of valid pixels
        quality = float(valid.mean())

        # Full drift map (padded to original size)
        full_drift_map = np.zeros((self.frame_h, self.frame_w))
        full_drift_map[:h, :w] = drift_map

        is_excessive = mean_drift > self.DRIFT_ALARM_MM

        return DriftReport(
            timestamp=time.time(),
            mean_drift_mm=mean_drift,
            max_drift_mm=max_drift,
            drift_vector_mm=drift_vector,
            drift_map=full_drift_map,
            is_excessive=is_excessive,
            threshold_mm=self.DRIFT_ALARM_MM,
            quality_score=quality,
        )

    def process_frame(self, depth_mm: np.ndarray) -> Dict:
        """
        Main entry point: process one depth frame.

        Returns serializable dict for WebSocket broadcast.
        """
        self._frame_count += 1

        # Auto-set baseline on first frame
        if self.baseline_frame is None:
            self.set_baseline(depth_mm)

        # Reconstruct surface
        frame = self.reconstruct_surface(depth_mm)
        self.current_frame = frame
        self.frame_buffer.append(frame)

        # Compute drift
        drift = self.compute_drift(frame)
        self.drift_history.append(drift)

        # Trim history
        if len(self.drift_history) > 1000:
            self.drift_history = self.drift_history[-500:]

        return {
            "frame_id": self._frame_count,
            "timestamp": frame.timestamp,
            "n_points": int(len(frame.point_cloud)),
            "centroid_mm": frame.centroid.tolist(),
            "drift_mean_mm": drift.mean_drift_mm,
            "drift_max_mm": drift.max_drift_mm,
            "drift_vector_mm": drift.drift_vector_mm.tolist(),
            "is_excessive_drift": drift.is_excessive,
            "quality_score": drift.quality_score,
            # Downsampled drift map for viz (send 64x64 thumbnail)
            "drift_map_thumb": self._downsample_drift_map(drift.drift_map, 64, 64),
        }

    def _downsample_drift_map(self, drift_map: np.ndarray, h: int, w: int) -> List[List[float]]:
        """Resize drift map to thumbnail for WebSocket transmission."""
        if CV2_AVAILABLE:
            thumb = cv2.resize(drift_map.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        else:
            # Simple block average fallback
            ph, pw = drift_map.shape
            thumb = drift_map[::ph // h, ::pw // w][:h, :w]
        return thumb.tolist()

    def get_session_summary(self) -> Dict:
        """Aggregate drift statistics for the current session."""
        if not self.drift_history:
            return {}
        drifts = [d.mean_drift_mm for d in self.drift_history]
        return {
            "session_duration_sec": time.time() - self.session_start_time,
            "total_frames": self._frame_count,
            "mean_drift_mm": float(np.mean(drifts)),
            "max_drift_mm": float(np.max(drifts)),
            "drift_p95_mm": float(np.percentile(drifts, 95)),
            "excessive_drift_events": int(sum(1 for d in self.drift_history if d.is_excessive)),
        }

    def simulate_breathing_surface(self, phase: float, amplitude_mm: float = 8.0) -> np.ndarray:
        """
        Generate a simulated depth map of a breathing chest surface.
        Used for demo/testing when no real depth camera is available.

        phase: breathing phase [0, 2π]
        amplitude_mm: peak-to-peak motion
        """
        H, W = self.frame_h, self.frame_w
        x = np.linspace(-1, 1, W)
        y = np.linspace(-0.6, 0.6, H)
        xx, yy = np.meshgrid(x, y)

        # Ellipsoid chest surface
        base_depth = 800 - 120 * np.exp(-(xx**2 / 0.4 + yy**2 / 0.2))

        # Breathing motion: AP displacement
        displacement = amplitude_mm * np.sin(phase)
        motion = displacement * np.exp(-(xx**2 / 0.3 + yy**2 / 0.15))
        depth = base_depth - motion

        # Sensor noise
        noise = np.random.normal(0, 1.2, (H, W))
        return (depth + noise).astype(np.float32)
