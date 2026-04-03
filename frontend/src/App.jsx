import React, { useState, useCallback } from 'react'
import { useVigilPoseStream } from './hooks/useWebSocket'
import BeamStatus from './components/BeamStatus'
import SurfaceViewer from './components/SurfaceViewer'
import { WaveformChart, DriftChart, PrecisionChart } from './components/WaveformChart'
import { MetricsPanel, EventLog, SessionHeader } from './components/SessionPanel'

const API = 'http://localhost:8000'

export default function App() {
  const {
    connected, latestFrame, waveformHistory,
    precisionHistory, driftHistory, events, frameCount,
  } = useVigilPoseStream()

  const [sessionId, setSessionId] = useState(null)
  const [sessionActive, setSessionActive] = useState(false)

  const beamState = latestFrame?.anomaly?.beam_state || 'IDLE'
  const precisionScore = latestFrame?.anomaly?.precision_score || 0

  const startSession = useCallback(async () => {
    try {
      const r = await fetch(`${API}/session/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patient_id: 'P001', fraction_number: 1, prescribed_dose_gy: 2.0 }),
      })
      const data = await r.json()
      setSessionId(data.session_id)
      setSessionActive(true)
    } catch (e) {
      console.error('Failed to start session:', e)
    }
  }, [])

  const endSession = useCallback(async () => {
    try {
      await fetch(`${API}/session/end`, { method: 'POST' })
      setSessionActive(false)
    } catch (e) {
      console.error('Failed to end session:', e)
    }
  }, [])

  const pauseBeam = useCallback(async () => {
    try { await fetch(`${API}/beam/pause`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ reason: 'Manual pause' }) }) }
    catch (e) { console.error(e) }
  }, [])

  const resumeBeam = useCallback(async () => {
    try { await fetch(`${API}/beam/resume`, { method: 'POST' }) }
    catch (e) { console.error(e) }
  }, [])

  const beginTreatment = useCallback(async () => {
    try { await fetch(`${API}/beam/begin-treatment`, { method: 'POST' }) }
    catch (e) { console.error(e) }
  }, [])

  return (
    <div style={{
      width: '100vw', height: '100vh', background: 'var(--bg-void)',
      display: 'flex', flexDirection: 'column', padding: '14px 16px',
      gap: 12, overflow: 'hidden',
    }}>
      {/* Header */}
      <SessionHeader
        connected={connected}
        sessionId={sessionId}
        beamState={beamState}
        frameCount={frameCount}
      />

      {/* Main grid */}
      <div style={{
        flex: 1, display: 'grid', minHeight: 0,
        gridTemplateColumns: '200px 1fr 200px',
        gridTemplateRows: '1fr',
        gap: 10,
      }}>

        {/* LEFT COLUMN — Beam status + session control */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minHeight: 0 }}>
          <BeamStatus
            beamState={beamState}
            precisionScore={precisionScore}
            onPause={pauseBeam}
            onResume={resumeBeam}
            onBeginTreatment={beginTreatment}
          />

          {/* Session control */}
          <div style={{
            background: 'var(--bg-card)', border: '1px solid var(--border)',
            borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column', gap: 8,
          }}>
            <div style={{
              fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)',
              letterSpacing: '0.12em', fontWeight: 600,
            }}>SESSION</div>
            {!sessionActive ? (
              <button
                onClick={startSession}
                style={{
                  padding: '10px 0', background: 'rgba(0,212,255,0.08)',
                  border: '1px solid rgba(0,212,255,0.3)', borderRadius: 5,
                  color: '#00d4ff', fontFamily: 'JetBrains Mono', fontSize: 10,
                  fontWeight: 600, letterSpacing: '0.1em', cursor: 'pointer',
                  width: '100%',
                }}
              >
                START SESSION
              </button>
            ) : (
              <button
                onClick={endSession}
                style={{
                  padding: '10px 0', background: 'rgba(255,59,78,0.08)',
                  border: '1px solid rgba(255,59,78,0.3)', borderRadius: 5,
                  color: '#ff3b4e', fontFamily: 'JetBrains Mono', fontSize: 10,
                  fontWeight: 600, letterSpacing: '0.1em', cursor: 'pointer',
                  width: '100%',
                }}
              >
                END SESSION
              </button>
            )}
          </div>

          {/* Model info */}
          <div style={{
            background: 'var(--bg-card)', border: '1px solid var(--border)',
            borderRadius: 8, padding: 12, flex: 1,
          }}>
            <div style={{
              fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)',
              letterSpacing: '0.12em', fontWeight: 600, marginBottom: 8,
            }}>MODEL</div>
            <MiniStat label="MODE" value={latestFrame?.prediction?.model_mode?.toUpperCase() || '—'} color="var(--cyan)" />
            <MiniStat label="LSTM CONF" value={`${(((latestFrame?.prediction?.confidence || 0) * 100)).toFixed(0)}%`} color="#00ff88" />
            <MiniStat label="SURFACE Q" value={`${(((latestFrame?.surface?.quality_score || 0) * 100)).toFixed(0)}%`} color="#a855f7" />
            <MiniStat label="DATA" value="PhysioNet" color="var(--text-secondary)" />
          </div>
        </div>

        {/* CENTER COLUMN — Charts */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minHeight: 0, overflow: 'hidden' }}>
          <WaveformChart
            data={waveformHistory}
            title="RESPIRATORY WAVEFORM (LSTM PREDICTION)"
            color="#00d4ff"
            height={130}
          />
          <DriftChart data={driftHistory} height={110} />
          <PrecisionChart data={precisionHistory} height={90} />
          <div style={{ flex: 1 }}>
            <SurfaceViewer
              driftMapThumb={latestFrame?.surface?.drift_map_thumb}
              driftMeanMm={latestFrame?.surface?.drift_mean_mm || 0}
              nPoints={latestFrame?.surface?.n_points || 0}
            />
          </div>
        </div>

        {/* RIGHT COLUMN — Metrics + Events */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, minHeight: 0, overflow: 'hidden' }}>
          <MetricsPanel frame={latestFrame} />
          <div style={{ flex: 1 }}>
            <EventLog events={events} />
          </div>
        </div>
      </div>

      {/* Bottom ticker */}
      <div style={{
        display: 'flex', gap: 20, paddingTop: 8,
        borderTop: '1px solid var(--border)',
        fontFamily: 'JetBrains Mono', fontSize: 9,
        color: 'var(--text-muted)', letterSpacing: '0.08em', flexWrap: 'wrap',
      }}>
        <span>TRAINING DATA: BIDMC PHYSIONET (N=53 ICU PATIENTS)</span>
        <span>·</span>
        <span>SURFACE: NYU DEPTH V2 / SYNTHETIC FALLBACK</span>
        <span>·</span>
        <span>LSTM: 2-LAYER BIDIR 128H + TEMPORAL ATTENTION</span>
        <span>·</span>
        <span>POC — NOT CLINICALLY VALIDATED</span>
      </div>
    </div>
  )
}

function MiniStat({ label, value, color }) {
  return (
    <div style={{
      display: 'flex', justifyContent: 'space-between', alignItems: 'center',
      padding: '3px 0', borderBottom: '1px solid var(--border)',
    }}>
      <span style={{ fontFamily: 'JetBrains Mono', fontSize: 9, color: 'var(--text-muted)' }}>{label}</span>
      <span style={{ fontFamily: 'JetBrains Mono', fontSize: 10, fontWeight: 600, color }}>{value}</span>
    </div>
  )
}
