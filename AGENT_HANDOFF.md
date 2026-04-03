# VigilPose — Complete Agent Handoff Document
# Training · Deployment · Frontend Architecture

---

## SECTION 1: PROJECT STRUCTURE OVERVIEW

The project lives in a folder called `vigilpose/` with this exact layout:

```
vigilpose/
├── .github/workflows/ci.yml     ← GitHub Actions CI (auto-runs on push)
├── .gitignore
├── README.md
├── render.yaml                  ← Render deployment config (backend)
├── docker-compose.yml           ← Full-stack local dev
│
├── scripts/                     ← Run these IN ORDER to prepare data + train
│   ├── download_data.py
│   ├── preprocess_physionet.py
│   ├── preprocess_depth.py
│   └── train_lstm.py
│
├── backend/
│   ├── main.py                  ← FastAPI entry point (start here for backend)
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── models/
│   │   ├── lstm_predictor.py    ← LSTM inference wrapper
│   │   ├── surface_tracker.py   ← 3D surface CV layer
│   │   └── anomaly_detector.py  ← Beam interlock logic
│   └── data/
│       └── physionet_loader.py  ← Data streaming utils
│
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── main.jsx             ← React entry point
│       ├── App.jsx              ← Root component, layout, API calls
│       ├── index.css            ← All CSS variables and global styles
│       ├── hooks/
│       │   └── useWebSocket.js  ← WebSocket connection + data processing
│       └── components/
│           ├── BeamStatus.jsx   ← Animated gauge + beam controls
│           ├── WaveformChart.jsx← Recharts waveforms (3 chart types)
│           ├── SurfaceViewer.jsx← 3D canvas surface viewer
│           └── SessionPanel.jsx ← Metrics table + event log + header
```

---

## SECTION 2: TRAINING PIPELINE (run on a machine with Python 3.11+)

### Prerequisites
```bash
pip install -r backend/requirements.txt
# Additional packages only needed for training (not deployed):
pip install wfdb h5py matplotlib scipy torch
```

### Step 1 — Download real datasets

Run from the project root:
```bash
cd scripts
python download_data.py
```

What this does:
- Downloads the BIDMC PPG and Respiration Dataset from PhysioNet (physionet.org)
  - 53 ICU patients, 8-minute recordings each
  - Files: bidmc_01.hea, bidmc_01.dat, bidmc_01.csv (one set per patient, up to bidmc_53)
  - Saves to: vigilpose/data/raw/bidmc/
  - Size: ~50MB total
  - No login required — it is an open-access dataset
- Downloads NYU Depth V2 labeled dataset (~2.8GB .mat file)
  - Saves to: vigilpose/data/raw/nyu_depth/nyu_depth_v2_labeled.mat
  - If the NYU download fails (common — their server is unreliable), the script
    automatically generates a synthetic chest-surface depth fallback
    saved to: data/raw/nyu_depth/synthetic_fallback/depth_frames.npy
  - The synthetic fallback is clearly labeled and fine for POC use

Expected output:
```
BIDMC: 53 records downloaded
NYU Depth: Downloaded (2800 MB)   ← or "Using synthetic fallback"
```

If download is interrupted, re-run the same script — it skips already-downloaded files.

---

### Step 2 — Preprocess respiration data

```bash
python preprocess_physionet.py
```

What this does:
- Loads each BIDMC patient's waveform file using the wfdb library
- Finds the RESP (respiratory), PLETH (PPG), and II (ECG) channels
- Applies a Butterworth bandpass filter (0.05–1.0 Hz for breathing, 0.5–5.0 Hz for PPG)
- Downsamples from 125 Hz to 25 Hz using polyphase resampling
- Segments into sliding windows: 10 seconds long, 50% overlap
- Normalises each channel with StandardScaler
- Saves outputs to vigilpose/data/processed/respiration/:
  - per_patient_sequences.npz — shape (N_windows, 250, 2): X inputs (PPG+ECG), y targets (RESP)
  - patient_stats.json — per-patient breathing rate, amplitude, variability
  - train_val_test_split.json — 70/15/15 record split

Expected output:
```
Processed: 53 records, 0 failed
Total windows: ~15000
Window shape: X=(250, 2), y=(250, 1)
Average breathing rate across cohort: 17.3 breaths/min
Split — Train: 37, Val: 8, Test: 8
```

---

### Step 3 — Preprocess depth data

```bash
python preprocess_depth.py
```

What this does:
- Loads nyu_depth_v2_labeled.mat (or synthetic fallback)
- Extracts 128×128 central patches from each frame (simulating chest surface FOV)
- Converts depth to millimetres relative to surface median
- Computes pixel-wise drift maps vs frame 0
- Saves to vigilpose/data/processed/depth/:
  - surface_patches.npz — shape (N_frames, 128, 128)
  - sample_frames.npy — 100 sample frames for visualisation
  - surface_stats.json — mean/std/drift statistics

Expected output:
```
Loaded 1449 frames, shape (480, 640)
Patches shape: (1449, 128, 128)
Mean depth deviation: -0.3 mm
Drift 95th percentile: 18.4 mm
```

---

### Step 4 — Train the LSTM model

```bash
python train_lstm.py
```

What this does:

PHASE 1 — Population model (trains on all 53 patients):
- Architecture: 2-layer bidirectional LSTM, 128 hidden units per direction
  - Input: (batch, 250 timesteps, 2 features) — PPG + ECG
  - LSTM output: (batch, 250, 256) — bidirectional doubles the size
  - Temporal attention layer over LSTM outputs
  - Output projection: → (batch, 250, 1) predicted respiratory waveform
  - Phase head: → (batch, 250, 2) sin/cos of breathing phase
- Loss: composite of waveform MSE + phase smoothness + breathing rate regularisation
- Training: AdamW optimiser, cosine LR schedule, early stopping (patience=8)
- 50 epochs max, batch size 64
- Saves best weights to: vigilpose/models/population_best.pt

PHASE 2 — Per-patient adaptation:
- Loads the population model
- Freezes the LSTM backbone (only output layers are trainable)
- Fine-tunes on the first 6 windows (60 seconds equivalent) of data
- 20 epochs, lower LR (1e-4)
- Saves to: vigilpose/models/patient_adapted.pt

Also saves:
- vigilpose/models/model_config.json — architecture config for inference
- vigilpose/models/training_history.json — epoch-by-epoch loss + Pearson r

Expected output:
```
Phase 1: Population Model Training
 Epoch   Train Loss   Val Loss  Pearson r
     1     0.8821     0.8634     0.4231  (2.3s)
     5     0.4102     0.3891     0.7122
    10     0.2843     0.2701     0.8234
    ...
    35     0.1823     0.1799     0.9012
Early stopping at epoch 38

Best validation loss: 0.1799
Best Pearson r: 0.9012

Phase 2: Per-Patient Fine-tuning
  Patient adapt epoch   5: loss=0.1234
  Patient adapt epoch  10: loss=0.0981
  Patient adapt epoch  15: loss=0.0834
  Patient adapt epoch  20: loss=0.0792

Training complete
  Population model: models/population_best.pt
  Patient model:    models/patient_adapted.pt
  Config:           models/model_config.json
```

Training time estimates:
- GPU (CUDA): ~25–40 minutes for population model
- CPU only: ~2–4 hours for population model
- Per-patient fine-tune: ~2 minutes either way

To use GPU (if available):
```bash
pip install torch==2.3.1  # (without +cpu suffix)
python train_lstm.py       # auto-detects CUDA
```

---

## SECTION 3: DEPLOYING THE BACKEND (Render — free tier)

### What Render's free tier gives you:
- 1 web service, always-on until idle 15 min, then spins down
- 512MB RAM, shared CPU
- Custom domain available
- Wakes up in ~30 seconds when someone hits it
- Enough for a portfolio/demo project

### Step-by-step Render deployment:

1. Push your project to GitHub:
```bash
cd vigilpose
git init
git add .
git commit -m "Initial commit — VigilPose POC"
git remote add origin https://github.com/YOUR_USERNAME/vigilpose.git
git push -u origin main
```

2. Go to https://render.com → Sign up → New → Web Service

3. Connect your GitHub account → Select the vigilpose repo

4. Fill in these settings EXACTLY:
   - Name: vigilpose-backend
   - Region: Oregon (US West) — or closest to you
   - Branch: main
   - Root Directory: backend
   - Runtime: Python 3
   - Build Command: pip install -r requirements.txt
   - Start Command: uvicorn main:app --host 0.0.0.0 --port $PORT
   - Plan: Free

5. Add environment variable:
   - Key: DEMO_MODE  Value: true

6. Click "Create Web Service"

7. Wait ~3–5 minutes for first deploy. Check the logs tab.

8. Your backend URL will be: https://vigilpose-backend.onrender.com
   Test it: https://vigilpose-backend.onrender.com/health
   Expected response: {"status":"ok","lstm_loaded":true,"beam_state":"IDLE","session_active":false,...}

IMPORTANT — Uploading trained model weights to Render:
After training locally, the .pt files are in vigilpose/models/.
They are gitignored (too large). To get them onto Render:

Option A (simplest for free): Add model weights to git temporarily
  - Edit .gitignore, comment out the models/*.pt lines
  - git add models/population_best.pt models/patient_adapted.pt models/model_config.json
  - git commit -m "Add trained weights"
  - git push
  - Render auto-redeploys

Option B (cleaner): Use a free file host
  - Upload .pt files to Hugging Face Hub (free, designed for this)
  - Add code to lstm_predictor.py to download from HF on startup:
    from huggingface_hub import hf_hub_download
    weights_path = hf_hub_download(repo_id="YOUR_HF_USERNAME/vigilpose", filename="patient_adapted.pt")

Note: Without trained weights, the backend still runs in demo mode.
The frontend works completely — it just uses generated signal data instead of real LSTM output.
For a resume demo, demo mode is perfectly acceptable.

---

## SECTION 4: DEPLOYING THE FRONTEND (Vercel — free tier)

### What Vercel's free tier gives you:
- Unlimited deployments
- Global CDN
- Custom domain
- Auto-deploy on every git push
- Perfect for React/Vite apps

### Step-by-step Vercel deployment:

1. Go to https://vercel.com → Sign up with GitHub

2. Click "Add New Project" → Import your vigilpose GitHub repo

3. Configure the project:
   - Framework Preset: Vite
   - Root Directory: frontend    ← IMPORTANT: must set this
   - Build Command: npm run build    (auto-detected)
   - Output Directory: dist          (auto-detected)
   - Install Command: npm install    (auto-detected)

4. Add Environment Variables (click "Environment Variables" section):
   - VITE_WS_URL = wss://vigilpose-backend.onrender.com/ws/stream
     (replace with your actual Render URL, use wss:// not ws:// for HTTPS Vercel)

5. Click Deploy

6. Your frontend URL: https://vigilpose.vercel.app (or similar auto-generated URL)

7. On every git push to main, Vercel auto-redeploys. Takes ~60 seconds.

### Connecting frontend to backend after deploy:

The only file that needs updating is:
  frontend/src/App.jsx — line at the top:
  const API = 'http://localhost:8000'
  Change to:
  const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'
  Then add VITE_API_URL = https://vigilpose-backend.onrender.com in Vercel env vars.

---

## SECTION 5: RUNNING LOCALLY (development)

### Option A — Two terminals (fastest)

Terminal 1 — Backend:
```bash
cd vigilpose/backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
# Runs at http://localhost:8000
# API docs at http://localhost:8000/docs
```

Terminal 2 — Frontend:
```bash
cd vigilpose/frontend
npm install
npm run dev
# Runs at http://localhost:5173
```

### Option B — Docker (requires Docker Desktop)
```bash
cd vigilpose
docker-compose up --build
# Backend: http://localhost:8000
# Frontend: http://localhost:3000
```

---

## SECTION 6: COMPLETE FRONTEND ARCHITECTURE
## (Read this if redesigning the UI in Stitch AI or any other tool)

This section explains EXACTLY how the frontend works, what data it receives,
what every variable means, and what the backend contract is.
A new UI can be built from scratch in any framework as long as it honours this contract.

---

### 6.1 — The single source of truth: useWebSocket.js

File: frontend/src/hooks/useWebSocket.js

This hook is the brain of the entire frontend. It does three things:
1. Opens and maintains a WebSocket connection to the backend
2. Processes every incoming frame into typed history arrays
3. Exposes data and a sendCommand function to the rest of the app

The hook exports this exact object:

```javascript
{
  connected: boolean,          // true = WebSocket is open and receiving data
  latestFrame: object | null,  // the most recent raw frame from backend (see schema below)
  waveformHistory: array,      // [{t: timestamp_ms, v: float}] — up to 200 points
  precisionHistory: array,     // [{t: frame_count, score: float 0-100}] — up to 120 points
  driftHistory: array,         // [{t: frame_count, ap: mm, si: mm, ml: mm}] — up to 120 points
  events: array,               // [{type, severity, description, value, threshold, timestamp}]
  sendCommand: function,       // sendCommand('pause') | sendCommand('resume') | sendCommand('begin_treatment')
  frameCount: number,          // total frames received since page load
}
```

The WebSocket URL is:
- Local dev:  ws://localhost:8000/ws/stream
- Production: wss://YOUR-RENDER-URL.onrender.com/ws/stream
  Set via env variable: VITE_WS_URL in Vercel dashboard

Auto-reconnect: if the connection drops, it retries every 2 seconds forever.

---

### 6.2 — The WebSocket frame schema (what the backend sends every 100ms)

Every 100ms (10Hz) the backend sends a JSON object with this exact shape.
Every field listed here is guaranteed to exist — the backend always sends all of them.

```javascript
{
  type: "frame",                    // always "frame"
  ts: 1234567890.123,               // unix timestamp float (seconds)

  surface: {
    frame_id: 1234,                 // integer, increments every frame
    timestamp: 1234567890.123,      // unix timestamp float
    n_points: 18432,                // integer — number of 3D surface points reconstructed
    centroid_mm: [x, y, z],         // 3-float array — mean surface position in mm
    drift_mean_mm: 1.24,            // float — average displacement from baseline in mm
    drift_max_mm: 3.81,             // float — maximum displacement from baseline in mm
    drift_vector_mm: [ap, si, ml],  // 3-float array — AP/SI/ML displacement components
    is_excessive_drift: false,      // boolean — true if drift_mean_mm > 5mm threshold
    quality_score: 0.94,            // float 0.0–1.0 — fraction of valid depth pixels
    drift_map_thumb: [[...], ...]   // 64×64 nested array of floats — drift heatmap thumbnail
                                    // each value is drift in mm at that pixel
                                    // use to colour-code the 3D surface or show a heatmap
  },

  prediction: {
    resp_waveform: [f1, f2, ...],   // array of 50 floats — last 2 seconds of predicted
                                    // respiratory signal at 25Hz, normalised -1 to 1 range
    breathing_phase_rad: 1.5708,    // float — current phase in radians [0, 2π]
                                    // 0=start of inhale, π=peak, 2π=end of exhale
    breathing_rate_bpm: 15.2,       // float — estimated breaths per minute
    confidence: 0.93,               // float 0.0–1.0 — model prediction confidence
                                    // < 0.55 triggers beam pause
    model_mode: "demo",             // string — "demo" (no weights) or "trained"
  },

  anomaly: {
    beam_state: "ACTIVE",           // string enum: "IDLE"|"SYNCING"|"ACTIVE"|"PAUSED"|"ALARM"
    precision_score: 97.3,          // float 0–100 — composite targeting accuracy score
                                    // formula: 0.4*position + 0.3*confidence + 0.2*quality + 0.1*trend
    precision_history: [97,96,...], // array of up to 60 recent precision scores (server-side)
    events: [],                     // array of NEW events this frame (usually empty)
                                    // each event: {type, severity, description, value, threshold, timestamp}
    recent_events: [...],           // array of last 10 events across all frames
    drift_trend_mm_per_min: 0.12,   // float — linear regression slope of drift over last 60s
    confidence_streak: 0,           // integer — consecutive low-confidence windows
    session_duration_sec: 134.5,    // float — seconds since session.start() was called
    thresholds: {
      ap_pause_mm: 5.0,             // float — AP axis beam pause threshold
      si_pause_mm: 7.0,             // float — SI axis beam pause threshold
      ml_pause_mm: 3.0,             // float — ML axis beam pause threshold
      confidence_pause: 0.55,       // float — confidence floor before beam pause
    }
  },

  signal: {
    breathing_waveform: [f1,...],   // array of 50 floats — same as prediction.resp_waveform
                                    // (redundant — kept for backwards compat)
    breathing_rate_bpm: 15.2,       // float — same as prediction.breathing_rate_bpm
    phase_rad: 1.5708,              // float — same as prediction.breathing_phase_rad
    ap_displacement_mm: 1.24,       // float — anterior-posterior displacement (most clinically important)
    si_displacement_mm: 0.41,       // float — superior-inferior displacement
    ml_displacement_mm: 0.11,       // float — mediolateral displacement
  }
}
```

---

### 6.3 — The REST API (used for button clicks, not real-time data)

Base URL local: http://localhost:8000
Base URL production: https://YOUR-RENDER-URL.onrender.com

All these are called with fetch() in App.jsx.
In a new UI, call these same endpoints with the same method/body.

POST /session/start
  Body: { "patient_id": "P001", "fraction_number": 1, "prescribed_dose_gy": 2.0 }
  Response: { "session_id": "A7F2B3C1", "patient_id": "P001", "fraction": 1, "message": "..." }
  Effect: resets the surface baseline, resets drift history, sets beam to SYNCING state
  When to call: when the user clicks "Start Session" or "New Patient"

POST /session/end
  Body: (none)
  Response: { "session_id": "...", "mean_drift_mm": ..., "total_events": ..., ... }
  Effect: sets beam to IDLE, clears session state
  When to call: "End Session" button

POST /beam/pause
  Body: { "reason": "Manual pause" }
  Response: { "beam_state": "PAUSED" }
  Effect: immediately sets beam_state to PAUSED in all subsequent WS frames
  When to call: "Pause Beam" button

POST /beam/resume
  Body: (none)
  Response: { "beam_state": "ACTIVE" }
  Effect: sets beam_state back to ACTIVE if conditions are safe
  When to call: "Resume" button

POST /beam/begin-treatment
  Body: (none)
  Response: { "beam_state": "ACTIVE" }
  Effect: transitions from SYNCING → ACTIVE
  When to call: after a session starts and baseline is set (shown when beam_state === "SYNCING")

GET /health
  Response: { "status": "ok", "lstm_loaded": true, "beam_state": "IDLE", "session_active": false }
  When to call: on page load to check if backend is reachable

GET /session
  Response: full session state including surface_summary
  When to call: on page load to restore state if user refreshed

---

### 6.4 — Component-by-component breakdown

#### App.jsx — root layout and API calls

This is the only file that calls the REST API.
It holds two pieces of local state:
  - sessionId (string | null) — the 8-char session ID returned by /session/start
  - sessionActive (boolean) — controls which button shows (Start vs End)

It reads beamState and precisionScore from latestFrame:
  const beamState = latestFrame?.anomaly?.beam_state || 'IDLE'
  const precisionScore = latestFrame?.anomaly?.precision_score || 0

Layout is a CSS grid: 200px | flex-1 | 200px columns, single row, fixed header + footer.
  - Left column: BeamStatus + session button + model info
  - Centre column: WaveformChart + DriftChart + PrecisionChart + SurfaceViewer
  - Right column: MetricsPanel + EventLog

If redesigning in Stitch AI:
  - Keep all fetch() calls exactly as they are — just move the buttons to wherever looks good
  - The data source (useVigilPoseStream hook) can be imported into any component
  - All CSS variables are defined in index.css — you can change colors there without touching components


#### BeamStatus.jsx — the animated beam gauge

Props it receives:
  - beamState: string — "IDLE" | "SYNCING" | "ACTIVE" | "PAUSED" | "ALARM"
  - precisionScore: number 0–100
  - onPause: function — call this when user clicks Pause
  - onResume: function — call this when user clicks Resume
  - onBeginTreatment: function — call this when user clicks Begin Treatment

What it renders:
  - A 180×180 HTML canvas with an animated radial gauge
    - 36 tick marks around the outside, filled proportionally to precisionScore
    - Rotating arc when state is ACTIVE or SYNCING
    - Color changes based on state (green=ACTIVE, amber=PAUSED, cyan=SYNCING, red=ALARM)
    - Crosshair in the centre
    - Glow effect via radialGradient
  - Large text label showing state name and sub-label
  - Large number showing precision score
  - One button that changes based on state:
    - SYNCING → "BEGIN TREATMENT" button (calls onBeginTreatment)
    - ACTIVE → "PAUSE BEAM" button (calls onPause)
    - PAUSED → "RESUME" button (calls onResume)

To replace this component in Stitch AI:
  Keep the same 4 props. The button calls are what matter — the visual can be anything.
  The beamState string determines which button to show.


#### WaveformChart.jsx — three chart types (all use Recharts)

Exports three components:

WaveformChart — respiratory waveform line chart
  Props:
    - data: [{t: number, v: number}] — from waveformHistory (the hook)
    - title: string — label above chart
    - color: string — hex color for the line
    - height: number — canvas height in pixels
  Renders: AreaChart with gradient fill, zero reference line, auto-scaled Y axis

DriftChart — 3-axis displacement over time
  Props:
    - data: [{t, ap, si, ml}] — from driftHistory (the hook)
    - height: number
  Renders: ComposedChart with 3 Line components (cyan=AP, violet=SI, green=ML)
    Plus two dashed reference lines at y=+5 and y=-5 (the ±5mm threshold)

PrecisionChart — precision score over time
  Props:
    - data: [{t, score}] — from precisionHistory (the hook)
    - height: number
  Renders: AreaChart with green fill, reference line at y=80

To replace in Stitch AI:
  Pull data from useVigilPoseStream():
    const { waveformHistory, driftHistory, precisionHistory } = useVigilPoseStream()
  Feed these arrays into whatever chart library Stitch AI generates.
  The data shapes are already clean for charting.


#### SurfaceViewer.jsx — draggable 3D surface canvas

Props:
  - driftMapThumb: number[][] | null — 64×64 nested array from frame.surface.drift_map_thumb
  - driftMeanMm: number — from frame.surface.drift_mean_mm
  - nPoints: number — from frame.surface.n_points

What it renders:
  A 280×200 HTML canvas with a rotating 3D mesh:
  - 20×16 grid of points forming a chest-surface ellipsoid
  - Each quad is coloured based on drift value:
    - Low drift (0mm): cyan (#00d4ff)
    - High drift (8mm+): red (#ff3b4e)
    - Intermediate: interpolated
  - The drift values come from driftMapThumb — each point samples the nearest cell
  - Rotates automatically at 0.003 rad/frame
  - User can drag to rotate manually (mouse events on the canvas)
  - Shows drift annotation (Δ X.X mm) and point count in top-left

To replace in Stitch AI:
  This is the hardest component to replace because it uses raw canvas + 3D math.
  If Stitch AI can't do custom canvas, simplest replacement is:
  - A colour-coded 64×64 heatmap of driftMapThumb (just render the array as image pixels)
  - Or a three.js PlaneGeometry where vertex Y positions come from driftMapThumb values
  The key data is frame.surface.drift_map_thumb — a 64×64 matrix of mm values


#### SessionPanel.jsx — exports three components

MetricsPanel
  Props: frame (the full latestFrame object from the hook, or null)
  Renders a table of 10 key metrics extracted from frame.signal, frame.prediction,
  frame.surface, and frame.anomaly. Each row is label → value with colour coding.
  Values shown:
    - Breathing rate (bpm) from signal.breathing_rate_bpm
    - Phase (°) from signal.phase_rad * 180/π
    - AP displacement (mm) from signal.ap_displacement_mm
    - SI displacement (mm) from signal.si_displacement_mm
    - ML displacement (mm) from signal.ml_displacement_mm
    - Surface drift (mm) from surface.drift_mean_mm
    - Surface points from surface.n_points
    - LSTM confidence (%) from prediction.confidence * 100
    - Drift trend (mm/min) from anomaly.drift_trend_mm_per_min
    - Session time (M:SS) from anomaly.session_duration_sec

EventLog
  Props: events (the events array from the hook)
  Renders a scrollable log of anomaly events with coloured severity dots
  Event objects have: { type, severity, description, value, threshold, timestamp }
  Severity colours: warning=#ffb800, pause=#ff3b4e, info=#00d4ff

SessionHeader
  Props: connected, sessionId, beamState, frameCount
  Renders the top bar: logo, connection indicator, beam state dot, session ID, frame counter


#### index.css — all design tokens

All colours are CSS variables on :root. Change these to retheme the whole app:

  --bg-void: #020608           ← page background (near black)
  --bg-panel: #070d12          ← panel backgrounds
  --bg-card: #0a1520           ← card backgrounds
  --bg-elevated: #0f1f2e       ← elevated elements
  --border: #1a3048            ← default border color
  --border-bright: #2a4a6a     ← hover/active borders

  --cyan: #00d4ff              ← primary accent (AP axis, titles, links)
  --cyan-dim: #007a99          ← dimmed cyan
  --green: #00ff88             ← positive/active states
  --green-dim: #00994d
  --amber: #ffb800             ← warnings
  --red: #ff3b4e               ← errors, beam paused
  --violet: #a855f7            ← SI axis, secondary accent

  --text-primary: #e8f4ff      ← main text
  --text-secondary: #7aa8c8    ← secondary text
  --text-muted: #3d6480        ← labels, metadata

Fonts used:
  - JetBrains Mono (monospace) — all numeric/data display, labels, buttons
  - Space Grotesk (sans-serif) — headers and titles only
  Both loaded from Google Fonts in index.html


---

### 6.5 — How to build a completely new UI in Stitch AI

If you replace the entire frontend in Stitch AI, here is the minimal integration
contract your new UI must follow. The backend doesn't change at all.

STEP 1 — Install the hook
Copy useWebSocket.js into your new project exactly as-is.
It has no dependencies outside React core hooks and the browser WebSocket API.
Update the WS_URL constant to match your deployment.

STEP 2 — Use the hook in your root component
```javascript
import { useVigilPoseStream } from './hooks/useWebSocket'

function YourApp() {
  const { connected, latestFrame, waveformHistory, driftHistory,
          precisionHistory, events, frameCount } = useVigilPoseStream()
  // ... your UI
}
```

STEP 3 — Wire your buttons to REST calls
These are plain fetch() calls. Put them wherever your buttons are:

```javascript
// Start session button
await fetch('https://YOUR-RENDER-URL.onrender.com/session/start', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ patient_id: 'P001', fraction_number: 1, prescribed_dose_gy: 2.0 })
})

// Pause beam button
await fetch('https://YOUR-RENDER-URL.onrender.com/beam/pause', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ reason: 'Manual pause' })
})

// Resume beam button
await fetch('https://YOUR-RENDER-URL.onrender.com/beam/resume', { method: 'POST' })

// Begin treatment button (shown only when beamState === 'SYNCING')
await fetch('https://YOUR-RENDER-URL.onrender.com/beam/begin-treatment', { method: 'POST' })
```

STEP 4 — Display the key values
Map these data paths to your UI elements:

| What to show              | Data path                                          | Type    |
|---------------------------|----------------------------------------------------|---------|
| Connection status         | connected                                          | boolean |
| Beam state                | latestFrame?.anomaly?.beam_state                   | string  |
| Precision score           | latestFrame?.anomaly?.precision_score              | 0–100   |
| Breathing rate            | latestFrame?.signal?.breathing_rate_bpm            | float   |
| Breathing phase           | latestFrame?.signal?.phase_rad                     | 0–2π    |
| AP displacement           | latestFrame?.signal?.ap_displacement_mm            | mm      |
| SI displacement           | latestFrame?.signal?.si_displacement_mm            | mm      |
| ML displacement           | latestFrame?.signal?.ml_displacement_mm            | mm      |
| Surface drift             | latestFrame?.surface?.drift_mean_mm                | mm      |
| LSTM confidence           | latestFrame?.prediction?.confidence                | 0–1     |
| Waveform chart data       | waveformHistory → [{t, v}]                         | array   |
| Drift chart data          | driftHistory → [{t, ap, si, ml}]                   | array   |
| Precision chart data      | precisionHistory → [{t, score}]                    | array   |
| Event log                 | events → [{type, severity, description}]           | array   |

STEP 5 — Beam state logic
The beamState string drives which button to show:
  - "IDLE"    → show "Start Session" button
  - "SYNCING" → show "Begin Treatment" button (baseline being captured)
  - "ACTIVE"  → show "Pause Beam" button
  - "PAUSED"  → show "Resume" button
  - "ALARM"   → show "Operator Required" warning, no button

STEP 6 — Threshold colouring
Colour your displacement values red when they approach limits:
  - AP: warn at 3mm, red at 5mm
  - SI: warn at 5mm, red at 7mm
  - ML: warn at 2mm, red at 3mm
  - LSTM confidence: warn below 0.70, red below 0.55
  - Precision score: green above 85, amber 65–85, red below 65

---

## SECTION 7: TROUBLESHOOTING

### Backend won't start
- Check Python version: python --version (need 3.11+)
- Check all imports work: cd backend && python -c "from main import app; print('OK')"
- Port conflict: uvicorn main:app --port 8001

### WebSocket not connecting
- Check CORS: the backend allows all origins (*) by default
- Check URL: ws:// for HTTP, wss:// for HTTPS (Vercel is HTTPS so always use wss://)
- Render free tier sleeps after 15min — first connection takes 30s to wake up

### Training fails
- wfdb not found: pip install wfdb
- BIDMC files missing: re-run download_data.py
- Out of memory: reduce BATCH_SIZE in train_lstm.py from 64 to 32

### Render deploy fails
- Check root directory is set to "backend" not the project root
- Check start command exactly: uvicorn main:app --host 0.0.0.0 --port $PORT
- $PORT is injected by Render — do not hardcode a port number

### Vercel deploy fails
- Check root directory is set to "frontend"
- Check VITE_WS_URL env var is set with wss:// prefix
- Run locally first: cd frontend && npm run build (must succeed before deploying)
