# VigilPose — Proton Therapy Motion Intelligence

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-ee4c2c?style=flat-square&logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi)
![React](https://img.shields.io/badge/React-18-61dafb?style=flat-square&logo=react)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-POC-orange?style=flat-square)

**A computer vision + AI system that closes the real-time safety loop in radiotherapy.**

[Live Demo](https://vigilpose.vercel.app) · [Backend API](https://vigilpose-backend.onrender.com/health) · [Report Bug](../../issues)

</div>

---

## The Problem

Proton therapy is physically precise — but **humanly blind**.

Treatments are delivered in millimetre-accurate beams. But once the patient is positioned and the room clears, no system is continuously watching whether they move. A single deep breath can shift the tumour 10mm. Existing solutions require active patient cooperation, have no motion prediction, and leave a gap for irregular or unexpected movement.

## What VigilPose Does

VigilPose closes this loop with a two-layer real-time AI pipeline:

| Layer | Role | Implementation |
|---|---|---|
| **CV Layer** (Eyes) | 3D surface reconstruction, drift detection | Depth map → point cloud, centroid tracking, pixel-wise drift maps |
| **ML Layer** (Brain) | Per-patient respiratory prediction | Bidirectional LSTM trained on real PhysioNet data, fine-tuned per patient |
| **Anomaly Detector** | Beam interlock logic | AP/SI/ML displacement thresholds, confidence monitoring, drift trends |
| **Dashboard** | Real-time clinical display | React + WebSocket, <100ms latency, live waveform + 3D surface |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       CV LAYER  (Eyes)                           │
│   Depth frame → Point cloud (18k pts) → Surface normals         │
│   Centroid drift · Pixel-wise drift map · Quality score         │
└───────────────────────────┬─────────────────────────────────────┘
                             │  displacement vector (AP/SI/ML mm)
┌───────────────────────────▼─────────────────────────────────────┐
│                       ML LAYER  (Brain)                          │
│   Input: PPG + ECG features @ 25 Hz                             │
│   Architecture: 2-layer BiDir LSTM (128h) + Temporal Attention  │
│   Output: respiratory waveform · phase [0,2π] · rate (bpm)      │
│   Training: BIDMC PhysioNet (53 ICU patients, real waveforms)   │
│   Adaptation: fine-tunes on patient's first 60s each session    │
└───────────────────────────┬─────────────────────────────────────┘
                             │  prediction + confidence
┌───────────────────────────▼─────────────────────────────────────┐
│                   ANOMALY DETECTOR  (Interlock)                  │
│   AP > 5mm OR SI > 7mm OR ML > 3mm  → BEAM PAUSE               │
│   Confidence < 0.55 for 3 windows   → BEAM PAUSE               │
│   Drift trend > 3mm/min             → BEAM PAUSE               │
│   Precision Score = 0.4·pos + 0.3·conf + 0.2·quality + 0.1·trend│
└───────────────────────────┬─────────────────────────────────────┘
                             │  WebSocket @ 10 Hz
┌───────────────────────────▼─────────────────────────────────────┐
│               FASTAPI BACKEND + REACT DASHBOARD                  │
│   REST: session management, beam control, patient adaptation     │
│   WS /ws/stream — real-time frame broadcast                     │
│   UI: waveform · 3D surface viewer · event log · precision gauge│
└─────────────────────────────────────────────────────────────────┘
```

---

## Real Data Sources

| Dataset | Source | Use |
|---|---|---|
| **BIDMC PPG and Respiration Dataset** | [PhysioNet](https://physionet.org/content/bidmc/1.0.0/) | LSTM training — 53 real ICU patients, 8-min recordings at 125Hz |
| **NYU Depth V2** | [NYU](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) | Surface reconstruction — 1449 RGB-D frames |

> Pimentel, M.A.F. et al. (2017). *Toward a Robust Estimation of Respiratory Rate from Pulse Oximeters*. IEEE Trans. Biomed. Eng., 64(8), 1914–1923.

---

## Tech Stack

**Backend:** FastAPI · PyTorch · scipy · wfdb · numpy · opencv · WebSockets

**Frontend:** React 18 · Vite · Recharts · Three.js · custom WebSocket hook

**Infra:** Render (backend) · Vercel (frontend) · Docker

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/vigilpose.git
cd vigilpose

# Install
cd backend && pip install -r requirements.txt
cd ../frontend && npm install

# Download real data and train (~30 min GPU)
cd scripts
python download_data.py
python preprocess_physionet.py
python preprocess_depth.py
python train_lstm.py

# Run
cd ../backend && uvicorn main:app --reload --port 8000
cd ../frontend && npm run dev   # http://localhost:5173
```

Docker:
```bash
docker-compose up --build
```

---

## Deployment (Free)

**Backend → Render**
1. Push to GitHub → [render.com](https://render.com) → New Web Service
2. Root dir: `backend/` · Build: `pip install -r requirements.txt`
3. Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`

**Frontend → Vercel**
1. [vercel.com](https://vercel.com) → Import → root dir: `frontend/`
2. Add env var: `VITE_WS_URL=wss://your-render-url.onrender.com/ws/stream`
3. Deploy

---

## API

| | Endpoint | |
|---|---|---|
| `GET` | `/health` | Service status |
| `POST` | `/session/start` | Start session |
| `POST` | `/beam/pause` | Pause beam |
| `POST` | `/beam/resume` | Resume beam |
| `WS` | `/ws/stream` | Live frames @ 10Hz |

---

## Honest Scope

This is a **research proof-of-concept** — every algorithm is real, the training data is real.

It does not interface with actual beam hardware, use structured light cameras, or have clinical validation.

**Resume-accurate description:**
> *"Built a full-stack real-time motion intelligence system for radiotherapy: 3D surface tracking, per-patient BiDir LSTM respiratory predictor trained on 53-patient PhysioNet dataset, multi-signal anomaly detection with beam interlock logic, live clinical dashboard with WebSocket streaming at 10Hz."*

---

## License

MIT
