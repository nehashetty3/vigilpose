import React from 'react'

function MetricRow({ label, value, unit, color = 'var(--text-primary)', warn = false }) {
  return (
    <div style={{
      display: 'flex', justifyContent: 'space-between', alignItems: 'baseline',
      padding: '5px 0', borderBottom: '1px solid var(--border)',
    }}>
      <span style={{
        fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)',
        letterSpacing: '0.06em',
      }}>{label}</span>
      <span style={{
        fontFamily: 'JetBrains Mono', fontSize: 13, fontWeight: 600,
        color: warn ? '#ffb800' : color,
      }}>
        {value}
        {unit && <span style={{ fontSize: 9, fontWeight: 400, color: 'var(--text-muted)', marginLeft: 3 }}>{unit}</span>}
      </span>
    </div>
  )
}

export function MetricsPanel({ frame }) {
  if (!frame) return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 8, padding: 12,
    }}>
      <div style={{ fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)', letterSpacing: '0.12em', marginBottom: 8, fontWeight: 600 }}>
        LIVE METRICS
      </div>
      <div style={{ color: 'var(--text-muted)', fontSize: 11, textAlign: 'center', padding: '20px 0' }}>
        Waiting for data...
      </div>
    </div>
  )

  const sig = frame.signal || {}
  const pred = frame.prediction || {}
  const surf = frame.surface || {}
  const anom = frame.anomaly || {}

  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 8, padding: 12,
    }}>
      <div style={{
        fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)',
        letterSpacing: '0.12em', marginBottom: 8, fontWeight: 600,
      }}>LIVE METRICS</div>

      <MetricRow
        label="BREATHING RATE"
        value={(sig.breathing_rate_bpm || pred.breathing_rate_bpm || 0).toFixed(1)}
        unit="bpm"
        color="var(--cyan)"
        warn={(sig.breathing_rate_bpm || 0) > 35 || (sig.breathing_rate_bpm || 0) < 8}
      />
      <MetricRow
        label="PHASE"
        value={((sig.phase_rad || 0) * 180 / Math.PI).toFixed(0)}
        unit="°"
        color="var(--cyan)"
      />
      <MetricRow
        label="AP DISPLACEMENT"
        value={(sig.ap_displacement_mm || 0).toFixed(2)}
        unit="mm"
        color="#00d4ff"
        warn={Math.abs(sig.ap_displacement_mm || 0) > 3}
      />
      <MetricRow
        label="SI DISPLACEMENT"
        value={(sig.si_displacement_mm || 0).toFixed(2)}
        unit="mm"
        color="#a855f7"
        warn={Math.abs(sig.si_displacement_mm || 0) > 5}
      />
      <MetricRow
        label="ML DISPLACEMENT"
        value={(sig.ml_displacement_mm || 0).toFixed(2)}
        unit="mm"
        color="#00ff88"
        warn={Math.abs(sig.ml_displacement_mm || 0) > 2}
      />
      <MetricRow
        label="SURFACE DRIFT"
        value={(surf.drift_mean_mm || 0).toFixed(2)}
        unit="mm"
        color={surf.drift_mean_mm > 5 ? '#ff3b4e' : '#00ff88'}
        warn={surf.drift_mean_mm > 3}
      />
      <MetricRow
        label="SURFACE PTS"
        value={(surf.n_points || 0).toLocaleString()}
        color="var(--text-secondary)"
      />
      <MetricRow
        label="LSTM CONFIDENCE"
        value={((pred.confidence || 0) * 100).toFixed(0)}
        unit="%"
        color={pred.confidence > 0.7 ? '#00ff88' : '#ffb800'}
        warn={(pred.confidence || 0) < 0.6}
      />
      <MetricRow
        label="DRIFT TREND"
        value={(anom.drift_trend_mm_per_min || 0).toFixed(2)}
        unit="mm/min"
        color="var(--text-secondary)"
        warn={(anom.drift_trend_mm_per_min || 0) > 2}
      />
      <MetricRow
        label="SESSION TIME"
        value={formatDuration(anom.session_duration_sec || 0)}
        color="var(--text-secondary)"
      />
    </div>
  )
}

export function EventLog({ events = [] }) {
  const SEVERITY_COLORS = {
    warning: '#ffb800',
    pause: '#ff3b4e',
    alarm: '#ff3b4e',
    info: '#00d4ff',
  }

  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 8, padding: 12, display: 'flex', flexDirection: 'column',
    }}>
      <div style={{
        fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)',
        letterSpacing: '0.12em', marginBottom: 8, fontWeight: 600,
      }}>EVENT LOG</div>

      <div className="panel-scroll" style={{ maxHeight: 160, display: 'flex', flexDirection: 'column', gap: 4 }}>
        {events.length === 0 ? (
          <div style={{ color: 'var(--text-muted)', fontSize: 10, fontFamily: 'JetBrains Mono', padding: '8px 0' }}>
            No events recorded
          </div>
        ) : events.map((ev, i) => (
          <div key={i} style={{
            display: 'flex', gap: 8, alignItems: 'flex-start',
            padding: '4px 6px', borderRadius: 4,
            background: ev.severity === 'pause' ? 'rgba(255,59,78,0.06)' : 'transparent',
            border: `1px solid ${ev.severity === 'pause' ? 'rgba(255,59,78,0.15)' : 'transparent'}`,
          }}>
            <div style={{
              width: 6, height: 6, borderRadius: '50%', flexShrink: 0, marginTop: 3,
              background: SEVERITY_COLORS[ev.severity] || '#3d6480',
              boxShadow: `0 0 4px ${SEVERITY_COLORS[ev.severity] || 'transparent'}`,
            }} />
            <div style={{ flex: 1 }}>
              <div style={{
                fontFamily: 'JetBrains Mono', fontSize: 9,
                color: SEVERITY_COLORS[ev.severity] || 'var(--text-muted)',
                letterSpacing: '0.06em', fontWeight: 600,
              }}>
                {ev.type?.toUpperCase()} · {ev.severity?.toUpperCase()}
              </div>
              <div style={{ fontFamily: 'JetBrains Mono', fontSize: 9, color: 'var(--text-muted)', marginTop: 1 }}>
                {ev.description}
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export function SessionHeader({ connected, sessionId, beamState, frameCount }) {
  const stateColors = {
    ACTIVE: '#00ff88', PAUSED: '#ffb800', SYNCING: '#00d4ff',
    ALARM: '#ff3b4e', IDLE: '#3d6480',
  }
  const stateColor = stateColors[beamState] || '#3d6480'

  return (
    <div style={{
      display: 'flex', alignItems: 'center', justifyContent: 'space-between',
      padding: '0 0 16px 0', borderBottom: '1px solid var(--border)',
      marginBottom: 16, flexWrap: 'wrap', gap: 8,
    }}>
      {/* Logo */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <div style={{
          width: 36, height: 36, borderRadius: 8,
          background: 'linear-gradient(135deg, rgba(0,212,255,0.2), rgba(0,255,136,0.1))',
          border: '1px solid rgba(0,212,255,0.3)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: 16,
        }}>⊕</div>
        <div>
          <div style={{
            fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 17,
            letterSpacing: '-0.02em', color: 'var(--text-primary)',
          }}>
            VigilPose
          </div>
          <div style={{
            fontFamily: 'JetBrains Mono', fontSize: 9, color: 'var(--text-muted)',
            letterSpacing: '0.1em',
          }}>
            PROTON THERAPY MOTION INTELLIGENCE
          </div>
        </div>
      </div>

      {/* Status row */}
      <div style={{ display: 'flex', gap: 20, alignItems: 'center', flexWrap: 'wrap' }}>
        {/* WS Connection */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <div style={{
            width: 7, height: 7, borderRadius: '50%',
            background: connected ? '#00ff88' : '#ff3b4e',
            boxShadow: connected ? '0 0 8px #00ff88' : '0 0 8px #ff3b4e',
          }} />
          <span style={{ fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)' }}>
            {connected ? 'LIVE' : 'DISCONNECTED'}
          </span>
        </div>

        {/* Beam state */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <div style={{
            width: 7, height: 7, borderRadius: '50%',
            background: stateColor,
            boxShadow: `0 0 8px ${stateColor}`,
          }} />
          <span style={{ fontFamily: 'JetBrains Mono', fontSize: 10, color: stateColor, letterSpacing: '0.08em' }}>
            {beamState}
          </span>
        </div>

        {/* Session ID */}
        {sessionId && (
          <div style={{ fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)' }}>
            SESSION <span style={{ color: 'var(--cyan)' }}>{sessionId}</span>
          </div>
        )}

        {/* Frame count */}
        <div style={{ fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)' }}>
          {frameCount.toLocaleString()} <span style={{ opacity: 0.5 }}>frames</span>
        </div>
      </div>
    </div>
  )
}

function formatDuration(sec) {
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}
