"""
VigilPose Anomaly Detector — beam pause logic.

Implements the multi-signal anomaly pipeline:
  1. Displacement threshold monitoring (CV layer input)
  2. Breathing prediction anomaly (LSTM layer input)
  3. Composite Precision Score computation
  4. Beam pause / resume signals

Clinical threshold design:
  - Positional: 5mm (AP), 7mm (SI), 3mm (ML) — conservative defaults
  - Prediction confidence: pause if confidence < 0.6 for >2 consecutive windows
  - Drift trend: pause if 3mm/min cumulative drift detected
"""

import time
import numpy as np
from typing import Dict, List, Optional
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class BeamState(str, Enum):
    SYNCING = "SYNCING"        # calibrating, not treating
    ACTIVE = "ACTIVE"          # beam on, treating
    PAUSED = "PAUSED"          # beam paused, monitoring
    ALARM = "ALARM"            # human intervention required
    IDLE = "IDLE"              # session not started


@dataclass
class AnomalyEvent:
    timestamp: float
    event_type: str            # "displacement", "prediction", "drift_trend", "patient_distress"
    severity: str              # "warning", "pause", "alarm"
    description: str
    value: float
    threshold: float


class AnomalyDetector:
    """
    Multi-signal anomaly detection with beam state management.

    Precision Score (0–100):
      = 0.4 * position_score
      + 0.3 * prediction_confidence_score
      + 0.2 * surface_quality_score
      + 0.1 * drift_trend_score
    """

    # Positional thresholds (mm)
    THRESHOLD_AP_WARN = 3.0
    THRESHOLD_AP_PAUSE = 5.0
    THRESHOLD_SI_WARN = 5.0
    THRESHOLD_SI_PAUSE = 7.0
    THRESHOLD_ML_WARN = 2.0
    THRESHOLD_ML_PAUSE = 3.0

    # Prediction confidence
    CONF_WARN = 0.70
    CONF_PAUSE = 0.55

    # Drift trend (mm per minute)
    DRIFT_TREND_WARN = 2.0
    DRIFT_TREND_PAUSE = 3.0

    # Beam pause cooldown: don't unpause for at least N seconds
    PAUSE_COOLDOWN_SEC = 3.0

    def __init__(self):
        self.beam_state = BeamState.IDLE
        self.events: List[AnomalyEvent] = []
        self.precision_history: deque = deque(maxlen=300)   # 5min @ 1Hz
        self.drift_history: deque = deque(maxlen=60)        # 1min @ 1Hz
        self.confidence_streak = 0   # consecutive low-confidence windows
        self._last_pause_time: float = 0.0
        self._session_start: float = time.time()

    def start_session(self):
        self.beam_state = BeamState.SYNCING
        self._session_start = time.time()
        self.events.clear()
        self.precision_history.clear()
        self.drift_history.clear()
        print("[AnomalyDetector] Session started — SYNCING")

    def begin_treatment(self):
        if self.beam_state == BeamState.SYNCING:
            self.beam_state = BeamState.ACTIVE
            print("[AnomalyDetector] Beam ACTIVE — treatment begun")

    def evaluate(
        self,
        drift_mm: float,
        drift_vector_mm: List[float],
        prediction_confidence: float,
        surface_quality: float,
        breathing_rate_bpm: float,
    ) -> Dict:
        """
        Evaluate all signals and update beam state.

        Returns complete status dict for WebSocket broadcast.
        """
        now = time.time()
        ap, si, ml = (drift_vector_mm + [0, 0, 0])[:3]

        triggered_events = []

        # --- 1. Positional threshold check ---
        if abs(ap) > self.THRESHOLD_AP_PAUSE or abs(si) > self.THRESHOLD_SI_PAUSE or abs(ml) > self.THRESHOLD_ML_PAUSE:
            event = AnomalyEvent(
                timestamp=now,
                event_type="displacement",
                severity="pause",
                description=f"Displacement exceeded pause threshold: AP={ap:.1f}mm SI={si:.1f}mm ML={ml:.1f}mm",
                value=max(abs(ap), abs(si), abs(ml)),
                threshold=self.THRESHOLD_AP_PAUSE,
            )
            triggered_events.append(event)
            self._trigger_beam_pause(event)

        elif abs(ap) > self.THRESHOLD_AP_WARN or abs(si) > self.THRESHOLD_SI_WARN or abs(ml) > self.THRESHOLD_ML_WARN:
            triggered_events.append(AnomalyEvent(
                timestamp=now,
                event_type="displacement",
                severity="warning",
                description=f"Displacement warning: AP={ap:.1f}mm SI={si:.1f}mm ML={ml:.1f}mm",
                value=drift_mm,
                threshold=self.THRESHOLD_AP_WARN,
            ))

        # --- 2. Prediction confidence check ---
        if prediction_confidence < self.CONF_PAUSE:
            self.confidence_streak += 1
        else:
            self.confidence_streak = 0

        if self.confidence_streak >= 3:
            event = AnomalyEvent(
                timestamp=now,
                event_type="prediction",
                severity="pause",
                description=f"Low prediction confidence for {self.confidence_streak} consecutive windows (conf={prediction_confidence:.2f})",
                value=prediction_confidence,
                threshold=self.CONF_PAUSE,
            )
            triggered_events.append(event)
            self._trigger_beam_pause(event)

        # --- 3. Drift trend detection ---
        self.drift_history.append((now, drift_mm))
        drift_trend = self._compute_drift_trend()
        if drift_trend > self.DRIFT_TREND_PAUSE:
            event = AnomalyEvent(
                timestamp=now,
                event_type="drift_trend",
                severity="pause",
                description=f"Cumulative drift trend: {drift_trend:.1f} mm/min",
                value=drift_trend,
                threshold=self.DRIFT_TREND_PAUSE,
            )
            triggered_events.append(event)
            self._trigger_beam_pause(event)

        # --- 4. Physiological plausibility check ---
        if breathing_rate_bpm > 0 and (breathing_rate_bpm < 6 or breathing_rate_bpm > 40):
            triggered_events.append(AnomalyEvent(
                timestamp=now,
                event_type="patient_distress",
                severity="warning",
                description=f"Unusual breathing rate: {breathing_rate_bpm:.1f} bpm",
                value=breathing_rate_bpm,
                threshold=40.0,
            ))

        self.events.extend(triggered_events)

        # --- Compute Precision Score ---
        precision_score = self._compute_precision_score(
            drift_mm=drift_mm,
            confidence=prediction_confidence,
            quality=surface_quality,
            drift_trend=drift_trend,
        )
        self.precision_history.append(precision_score)

        # --- Auto-resume if conditions clear ---
        self._maybe_resume(now, drift_mm, prediction_confidence)

        return {
            "beam_state": self.beam_state.value,
            "precision_score": round(precision_score, 1),
            "precision_history": list(self.precision_history)[-60:],
            "events": [self._event_to_dict(e) for e in triggered_events],
            "recent_events": [self._event_to_dict(e) for e in self.events[-10:]],
            "drift_trend_mm_per_min": round(drift_trend, 2),
            "confidence_streak": self.confidence_streak,
            "session_duration_sec": round(now - self._session_start, 1),
            "thresholds": {
                "ap_pause_mm": self.THRESHOLD_AP_PAUSE,
                "si_pause_mm": self.THRESHOLD_SI_PAUSE,
                "ml_pause_mm": self.THRESHOLD_ML_PAUSE,
                "confidence_pause": self.CONF_PAUSE,
            },
        }

    def _trigger_beam_pause(self, event: AnomalyEvent):
        if self.beam_state == BeamState.ACTIVE:
            self.beam_state = BeamState.PAUSED
            self._last_pause_time = time.time()
            print(f"[AnomalyDetector] BEAM PAUSED — {event.description}")

    def _maybe_resume(self, now: float, drift_mm: float, confidence: float):
        """Resume beam if all conditions are clear and cooldown has elapsed."""
        if self.beam_state != BeamState.PAUSED:
            return
        if now - self._last_pause_time < self.PAUSE_COOLDOWN_SEC:
            return
        if drift_mm < self.THRESHOLD_AP_WARN and confidence > self.CONF_WARN and self.confidence_streak == 0:
            self.beam_state = BeamState.ACTIVE
            print("[AnomalyDetector] Beam RESUMED — conditions clear")

    def _compute_precision_score(
        self,
        drift_mm: float,
        confidence: float,
        quality: float,
        drift_trend: float,
    ) -> float:
        """
        Composite Precision Score (0–100).
        Higher = better targeting accuracy.
        """
        # Position score: 100 at 0mm drift, 0 at 10mm
        pos_score = max(0.0, 100.0 - drift_mm * 10.0)

        # Confidence score
        conf_score = confidence * 100.0

        # Surface quality score
        qual_score = quality * 100.0

        # Drift trend score: 100 at 0 mm/min, 0 at 5 mm/min
        trend_score = max(0.0, 100.0 - drift_trend * 20.0)

        composite = (
            0.40 * pos_score
            + 0.30 * conf_score
            + 0.20 * qual_score
            + 0.10 * trend_score
        )
        return float(np.clip(composite, 0.0, 100.0))

    def _compute_drift_trend(self) -> float:
        """Linear drift trend over last 60 seconds (mm/min)."""
        if len(self.drift_history) < 5:
            return 0.0
        times = np.array([t for t, _ in self.drift_history])
        drifts = np.array([d for _, d in self.drift_history])
        if times[-1] - times[0] < 1.0:
            return 0.0
        # Linear regression slope
        t_centered = times - times[0]
        slope = np.polyfit(t_centered, drifts, 1)[0]  # mm/sec
        return float(slope * 60.0)  # mm/min

    def _event_to_dict(self, event: AnomalyEvent) -> Dict:
        return {
            "timestamp": event.timestamp,
            "type": event.event_type,
            "severity": event.severity,
            "description": event.description,
            "value": round(event.value, 3),
            "threshold": event.threshold,
        }

    def force_pause(self, reason: str = "Manual pause"):
        self.beam_state = BeamState.PAUSED
        self._last_pause_time = time.time()
        self.events.append(AnomalyEvent(
            timestamp=time.time(),
            event_type="manual",
            severity="pause",
            description=reason,
            value=0.0,
            threshold=0.0,
        ))

    def force_resume(self):
        if self.beam_state == BeamState.PAUSED:
            self.beam_state = BeamState.ACTIVE

    def get_beam_pause_signal(self) -> bool:
        """Boolean beam interlock signal — True means STOP the beam."""
        return self.beam_state in (BeamState.PAUSED, BeamState.ALARM)
