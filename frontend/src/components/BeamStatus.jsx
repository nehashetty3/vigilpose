import React, { useEffect, useRef } from 'react'

const STATE_CONFIG = {
  ACTIVE: {
    label: 'BEAM ACTIVE',
    sub: 'Treating — synchronised',
    color: '#00ff88',
    glow: 'rgba(0,255,136,0.3)',
    bg: 'rgba(0,255,136,0.06)',
    border: 'rgba(0,255,136,0.35)',
    pulse: true,
  },
  PAUSED: {
    label: 'BEAM PAUSED',
    sub: 'Motion threshold exceeded',
    color: '#ffb800',
    glow: 'rgba(255,184,0,0.3)',
    bg: 'rgba(255,184,0,0.06)',
    border: 'rgba(255,184,0,0.35)',
    pulse: false,
  },
  SYNCING: {
    label: 'SYNCING',
    sub: 'Calibrating surface baseline',
    color: '#00d4ff',
    glow: 'rgba(0,212,255,0.3)',
    bg: 'rgba(0,212,255,0.06)',
    border: 'rgba(0,212,255,0.35)',
    pulse: true,
  },
  ALARM: {
    label: '⚠ ALARM',
    sub: 'Operator intervention required',
    color: '#ff3b4e',
    glow: 'rgba(255,59,78,0.4)',
    bg: 'rgba(255,59,78,0.08)',
    border: 'rgba(255,59,78,0.5)',
    pulse: true,
  },
  IDLE: {
    label: 'IDLE',
    sub: 'No active session',
    color: '#3d6480',
    glow: 'transparent',
    bg: 'rgba(0,0,0,0.2)',
    border: '#1a3048',
    pulse: false,
  },
}

export default function BeamStatus({ beamState = 'IDLE', precisionScore = 0, onPause, onResume, onBeginTreatment }) {
  const cfg = STATE_CONFIG[beamState] || STATE_CONFIG.IDLE
  const canvasRef = useRef(null)
  const animRef = useRef(null)
  const phaseRef = useRef(0)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    const W = canvas.width, H = canvas.height
    const cx = W / 2, cy = H / 2
    const R = Math.min(W, H) * 0.38

    const draw = () => {
      ctx.clearRect(0, 0, W, H)
      phaseRef.current += 0.025

      const phi = phaseRef.current
      const isAlarm = beamState === 'ALARM'
      const isActive = beamState === 'ACTIVE'
      const isSyncing = beamState === 'SYNCING'
      const isPaused = beamState === 'PAUSED'

      // Outer glow ring
      const glowAlpha = isAlarm
        ? 0.4 + 0.4 * Math.sin(phi * 3)
        : isActive
        ? 0.15 + 0.1 * Math.sin(phi)
        : 0.08
      const grad = ctx.createRadialGradient(cx, cy, R * 0.85, cx, cy, R * 1.3)
      // grad.addColorStop(0, cfg.color.replace(')', `, ${glowAlpha})`).replace('rgb', 'rgba').replace('#', 'rgba(') + '00')
      // Simpler approach:
      const glowColor = hexToRgba(cfg.color, glowAlpha)
      const glowOuter = hexToRgba(cfg.color, 0)
      const grad2 = ctx.createRadialGradient(cx, cy, R * 0.85, cx, cy, R * 1.4)
      grad2.addColorStop(0, glowColor)
      grad2.addColorStop(1, glowOuter)
      ctx.beginPath()
      ctx.arc(cx, cy, R * 1.4, 0, Math.PI * 2)
      ctx.fillStyle = grad2
      ctx.fill()

      // Ticks (36 segments)
      for (let i = 0; i < 36; i++) {
        const angle = (i / 36) * Math.PI * 2 - Math.PI / 2
        const filled = i < Math.round((precisionScore / 100) * 36)
        const tickLen = i % 3 === 0 ? 10 : 5
        const x1 = cx + Math.cos(angle) * (R + 4)
        const y1 = cy + Math.sin(angle) * (R + 4)
        const x2 = cx + Math.cos(angle) * (R + 4 + tickLen)
        const y2 = cy + Math.sin(angle) * (R + 4 + tickLen)
        ctx.beginPath()
        ctx.moveTo(x1, y1)
        ctx.lineTo(x2, y2)
        ctx.strokeStyle = filled ? cfg.color : '#1a3048'
        ctx.lineWidth = i % 3 === 0 ? 2 : 1
        ctx.stroke()
      }

      // Main circle
      ctx.beginPath()
      ctx.arc(cx, cy, R, 0, Math.PI * 2)
      ctx.fillStyle = cfg.bg
      ctx.fill()
      ctx.strokeStyle = cfg.color
      ctx.lineWidth = isAlarm ? 2.5 + Math.sin(phi * 3) : 1.5
      ctx.globalAlpha = isAlarm ? 0.6 + 0.4 * Math.abs(Math.sin(phi * 3)) : 0.7
      ctx.stroke()
      ctx.globalAlpha = 1

      // Rotating arc (active/syncing only)
      if (isActive || isSyncing) {
        ctx.beginPath()
        ctx.arc(cx, cy, R, phi - Math.PI / 2, phi + Math.PI / 2 - Math.PI / 2)
        ctx.strokeStyle = cfg.color
        ctx.lineWidth = 3
        ctx.globalAlpha = 0.8
        ctx.stroke()
        ctx.globalAlpha = 1
      }

      // Crosshair
      const crossLen = R * 0.25
      ctx.strokeStyle = hexToRgba(cfg.color, 0.3)
      ctx.lineWidth = 1
      ctx.setLineDash([4, 4])
      ctx.beginPath()
      ctx.moveTo(cx - crossLen, cy)
      ctx.lineTo(cx + crossLen, cy)
      ctx.moveTo(cx, cy - crossLen)
      ctx.lineTo(cx, cy + crossLen)
      ctx.stroke()
      ctx.setLineDash([])

      // Center dot
      ctx.beginPath()
      ctx.arc(cx, cy, isPaused ? 4 + 2 * Math.abs(Math.sin(phi * 2)) : 4, 0, Math.PI * 2)
      ctx.fillStyle = cfg.color
      ctx.globalAlpha = isActive ? 0.9 : 0.5
      ctx.fill()
      ctx.globalAlpha = 1

      animRef.current = requestAnimationFrame(draw)
    }

    draw()
    return () => cancelAnimationFrame(animRef.current)
  }, [beamState, precisionScore])

  return (
    <div style={{
      background: 'var(--bg-card)',
      border: `1px solid ${cfg.border}`,
      borderRadius: 10,
      padding: '20px 16px',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      gap: 12,
      position: 'relative',
      overflow: 'hidden',
      boxShadow: `0 0 30px ${cfg.glow}`,
      transition: 'border-color 0.4s, box-shadow 0.4s',
    }}>
      {/* Background pulse for ALARM */}
      {beamState === 'ALARM' && (
        <div style={{
          position: 'absolute', inset: 0, borderRadius: 10,
          background: 'rgba(255,59,78,0.04)',
          animation: 'pulse-red 1.5s ease-in-out infinite',
        }} />
      )}

      <canvas ref={canvasRef} width={180} height={180} style={{ borderRadius: '50%' }} />

      <div style={{ textAlign: 'center' }}>
        <div style={{
          fontFamily: 'JetBrains Mono, monospace',
          fontSize: 13,
          fontWeight: 700,
          letterSpacing: '0.12em',
          color: cfg.color,
          marginBottom: 4,
        }}>
          {cfg.label}
        </div>
        <div style={{ fontSize: 11, color: 'var(--text-muted)', letterSpacing: '0.06em' }}>
          {cfg.sub}
        </div>
      </div>

      <div style={{
        fontFamily: 'JetBrains Mono, monospace',
        fontSize: 28,
        fontWeight: 700,
        color: cfg.color,
        letterSpacing: '-0.02em',
        lineHeight: 1,
      }}>
        {precisionScore.toFixed(1)}
        <span style={{ fontSize: 12, fontWeight: 400, color: 'var(--text-muted)', marginLeft: 4 }}>/ 100</span>
      </div>
      <div style={{ fontSize: 10, color: 'var(--text-muted)', letterSpacing: '0.1em', marginTop: -8 }}>
        PRECISION SCORE
      </div>

      {/* Controls */}
      <div style={{ display: 'flex', gap: 8, width: '100%', marginTop: 4 }}>
        {beamState === 'SYNCING' && (
          <button onClick={onBeginTreatment} style={btnStyle('#00ff88', 'rgba(0,255,136,0.1)')}>
            BEGIN TREATMENT
          </button>
        )}
        {beamState === 'ACTIVE' && (
          <button onClick={onPause} style={btnStyle('#ffb800', 'rgba(255,184,0,0.1)')}>
            PAUSE BEAM
          </button>
        )}
        {beamState === 'PAUSED' && (
          <button onClick={onResume} style={btnStyle('#00d4ff', 'rgba(0,212,255,0.1)')}>
            RESUME
          </button>
        )}
      </div>
    </div>
  )
}

function btnStyle(color, bg) {
  return {
    flex: 1,
    padding: '8px 0',
    background: bg,
    border: `1px solid ${color}40`,
    borderRadius: 5,
    color: color,
    fontFamily: 'JetBrains Mono, monospace',
    fontSize: 10,
    fontWeight: 600,
    letterSpacing: '0.1em',
    cursor: 'pointer',
    transition: 'background 0.2s',
  }
}

function hexToRgba(hex, alpha) {
  if (hex.startsWith('#')) {
    const r = parseInt(hex.slice(1, 3), 16)
    const g = parseInt(hex.slice(3, 5), 16)
    const b = parseInt(hex.slice(5, 7), 16)
    return `rgba(${r},${g},${b},${alpha})`
  }
  return hex
}
