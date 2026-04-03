"""
VigilPose FastAPI Backend

Endpoints:
  GET  /health              — service health check
  GET  /session             — current session state
  POST /session/start       — start a new treatment session
  POST /session/end         — end session, return summary
  POST /beam/pause          — manual beam pause
  POST /beam/resume         — manual beam resume
  POST /adapt               — trigger per-patient LSTM adaptation
  WS   /ws/stream           — real-time data stream (JSON frames @ ~10Hz)

WebSocket frame format (server → client):
  {
    "type": "frame",
    "ts": 1234567890.123,
    "surface": { ... SurfaceTracker output },
    "prediction": { ... LSTMPredictor output },
    "anomaly": { ... AnomalyDetector output },
    "signal": {
      "breathing_waveform": [...],
      "breathing_rate_bpm": 15.2,
      "phase_rad": 1.57
    }
  }
"""

import asyncio
import json
import math
import time
import numpy as np
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from models.lstm_predictor import LSTMPredictor
from models.surface_tracker import SurfaceTracker
from models.anomaly_detector import AnomalyDetector, BeamState

# ── Singleton model instances ──────────────────────────────────────────────────
lstm = LSTMPredictor()
tracker = SurfaceTracker(frame_h=240, frame_w=320)
detector = AnomalyDetector()

# ── Session state ──────────────────────────────────────────────────────────────
class SessionState:
    def __init__(self):
        self.active = False
        self.session_id: Optional[str] = None
        self.start_time: Optional[float] = None
        self.frame_count = 0
        self.connected_clients: List[WebSocket] = []

session = SessionState()

# ── App lifespan ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("VigilPose backend starting...")
    print(f"  LSTM model loaded: {lstm.is_loaded}")
    yield
    print("VigilPose backend shutting down...")

app = FastAPI(
    title="VigilPose API",
    description="Proton Therapy Motion Intelligence — Real-time backend",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic models ────────────────────────────────────────────────────────────
class SessionStartRequest(BaseModel):
    patient_id: str = "P001"
    fraction_number: int = 1
    prescribed_dose_gy: float = 2.0

class BeamCommandRequest(BaseModel):
    reason: str = ""

# ── REST endpoints ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "lstm_loaded": lstm.is_loaded,
        "beam_state": detector.beam_state.value,
        "session_active": session.active,
        "uptime_sec": round(time.time() - (session.start_time or time.time()), 1),
    }


@app.get("/session")
def get_session():
    return {
        "active": session.active,
        "session_id": session.session_id,
        "start_time": session.start_time,
        "frame_count": session.frame_count,
        "beam_state": detector.beam_state.value,
        "surface_summary": tracker.get_session_summary(),
    }


@app.post("/session/start")
def start_session(req: SessionStartRequest):
    import uuid
    session.active = True
    session.session_id = str(uuid.uuid4())[:8].upper()
    session.start_time = time.time()
    session.frame_count = 0
    detector.start_session()
    # Set a fresh baseline on next surface frame
    tracker.baseline_frame = None
    return {
        "session_id": session.session_id,
        "patient_id": req.patient_id,
        "fraction": req.fraction_number,
        "message": "Session started. Syncing baseline surface...",
    }


@app.post("/session/end")
def end_session():
    if not session.active:
        raise HTTPException(400, "No active session")
    summary = tracker.get_session_summary()
    summary["session_id"] = session.session_id
    summary["beam_state_final"] = detector.beam_state.value
    summary["total_events"] = len(detector.events)
    session.active = False
    detector.beam_state = BeamState.IDLE
    return summary


@app.post("/beam/pause")
def pause_beam(req: BeamCommandRequest):
    detector.force_pause(req.reason or "Manual pause via API")
    return {"beam_state": detector.beam_state.value}


@app.post("/beam/resume")
def resume_beam():
    detector.force_resume()
    return {"beam_state": detector.beam_state.value}


@app.post("/beam/begin-treatment")
def begin_treatment():
    detector.begin_treatment()
    return {"beam_state": detector.beam_state.value}


# ── WebSocket stream ───────────────────────────────────────────────────────────

def generate_demo_frame(t: float) -> Dict:
    """
    Generate a realistic simulated frame for demo/dev mode.
    Simulates: breathing motion, minor drift, occasional anomalies.
    """
    # Breathing: 15 bpm (0.25 Hz), with slight variability
    br_hz = 0.25 + 0.01 * math.sin(t * 0.05)
    phase = (t * br_hz * 2 * math.pi) % (2 * math.pi)

    # Simulate slow cumulative drift (1mm over 5 minutes)
    drift_trend = 0.003 * (t % 300)  # resets every 5min
    ap_drift = drift_trend + 1.5 * math.sin(phase)
    si_drift = 0.3 * math.sin(phase * 0.7)
    ml_drift = 0.1 * math.sin(phase * 1.3)

    # Breathing waveform (50 samples = 2s at 25Hz)
    t_arr = np.linspace(t - 2, t, 50)
    resp = np.sin(2 * math.pi * br_hz * t_arr)
    resp += 0.1 * np.sin(2 * math.pi * br_hz * 2 * t_arr)  # harmonic
    resp += 0.05 * np.random.randn(50)

    # Surface: use tracker's sim
    depth_frame = tracker.simulate_breathing_surface(phase, amplitude_mm=8.0)
    surface_data = tracker.process_frame(depth_frame)

    # LSTM prediction (feed simulated PPG/ECG proxies)
    ppg_val = 0.8 * math.sin(phase) + 0.1 * np.random.randn()
    ecg_val = 0.3 * math.sin(phase * 1.1) + 0.05 * np.random.randn()
    lstm.push_sample(ppg_val, ecg_val)
    prediction = lstm.predict()

    # Anomaly evaluation
    anomaly = detector.evaluate(
        drift_mm=abs(ap_drift),
        drift_vector_mm=[ap_drift, si_drift, ml_drift],
        prediction_confidence=prediction["confidence"],
        surface_quality=surface_data["quality_score"],
        breathing_rate_bpm=prediction["breathing_rate_bpm"],
    )

    return {
        "type": "frame",
        "ts": t,
        "surface": surface_data,
        "prediction": prediction,
        "anomaly": anomaly,
        "signal": {
            "breathing_waveform": resp.tolist(),
            "breathing_rate_bpm": round(br_hz * 60, 1),
            "phase_rad": round(phase, 4),
            "ap_displacement_mm": round(ap_drift, 3),
            "si_displacement_mm": round(si_drift, 3),
            "ml_displacement_mm": round(ml_drift, 3),
        },
    }


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    session.connected_clients.append(websocket)
    print(f"[WS] Client connected. Total: {len(session.connected_clients)}")

    try:
        while True:
            t = time.time()
            frame = generate_demo_frame(t)
            session.frame_count += 1
            await websocket.send_text(json.dumps(frame, default=str))
            await asyncio.sleep(0.1)  # 10Hz

    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        print(f"[WS] Error: {e}")
    finally:
        if websocket in session.connected_clients:
            session.connected_clients.remove(websocket)


@app.websocket("/ws/control")
async def websocket_control(websocket: WebSocket):
    """Receive control commands from frontend via WebSocket."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            cmd = json.loads(data)
            action = cmd.get("action")
            if action == "pause":
                detector.force_pause("WebSocket command")
                await websocket.send_text(json.dumps({"ack": "paused"}))
            elif action == "resume":
                detector.force_resume()
                await websocket.send_text(json.dumps({"ack": "resumed"}))
            elif action == "begin_treatment":
                detector.begin_treatment()
                await websocket.send_text(json.dumps({"ack": "treatment_active"}))
    except WebSocketDisconnect:
        pass
