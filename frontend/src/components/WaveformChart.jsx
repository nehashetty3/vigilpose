import React, { useMemo } from 'react'
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, ReferenceLine, Area, AreaChart, ComposedChart,
} from 'recharts'

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null
  return (
    <div style={{
      background: 'var(--bg-elevated)', border: '1px solid var(--border-bright)',
      borderRadius: 4, padding: '6px 10px',
      fontFamily: 'JetBrains Mono', fontSize: 11, color: 'var(--text-secondary)',
    }}>
      {payload[0]?.value?.toFixed(4)}
    </div>
  )
}

export function WaveformChart({ data = [], title = 'RESPIRATORY WAVEFORM', color = '#00d4ff', height = 120 }) {
  const displayData = data.slice(-150)

  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 8, padding: '12px 12px 6px',
    }}>
      <div style={{
        display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8,
      }}>
        <span style={{
          fontFamily: 'JetBrains Mono', fontSize: 10, letterSpacing: '0.12em',
          color: 'var(--text-muted)', fontWeight: 600,
        }}>{title}</span>
        <span style={{
          fontFamily: 'JetBrains Mono', fontSize: 9, color: color, opacity: 0.7,
        }}>
          {displayData.length} pts
        </span>
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <AreaChart data={displayData} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
          <defs>
            <linearGradient id={`grad-${color.replace('#','')}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor={color} stopOpacity={0.18} />
              <stop offset="95%" stopColor={color} stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="2 4" stroke="var(--border)" vertical={false} />
          <XAxis dataKey="t" hide />
          <YAxis domain={['auto', 'auto']} tick={{ fontSize: 9 }} tickCount={3} />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine y={0} stroke="var(--border-bright)" strokeDasharray="3 3" />
          <Area
            type="monotoneX"
            dataKey="v"
            stroke={color}
            strokeWidth={1.5}
            fill={`url(#grad-${color.replace('#','')})`}
            dot={false}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}

export function DriftChart({ data = [], height = 110 }) {
  const displayData = data.slice(-100)
  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 8, padding: '12px 12px 6px',
    }}>
      <div style={{
        fontFamily: 'JetBrains Mono', fontSize: 10, letterSpacing: '0.12em',
        color: 'var(--text-muted)', fontWeight: 600, marginBottom: 8,
      }}>
        DISPLACEMENT (mm)
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={displayData} margin={{ top: 4, right: 4, bottom: 0, left: -15 }}>
          <CartesianGrid strokeDasharray="2 4" stroke="var(--border)" vertical={false} />
          <XAxis dataKey="t" hide />
          <YAxis domain={[-12, 12]} tick={{ fontSize: 9 }} tickCount={5} />
          <Tooltip
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null
              return (
                <div style={{
                  background: 'var(--bg-elevated)', border: '1px solid var(--border-bright)',
                  borderRadius: 4, padding: '6px 10px',
                  fontFamily: 'JetBrains Mono', fontSize: 10,
                }}>
                  {payload.map(p => (
                    <div key={p.dataKey} style={{ color: p.color }}>
                      {p.dataKey.toUpperCase()}: {p.value?.toFixed(2)}mm
                    </div>
                  ))}
                </div>
              )
            }}
          />
          {/* Threshold bands */}
          <ReferenceLine y={5} stroke="#ffb800" strokeDasharray="4 4" strokeWidth={1} label={{ value: '+5mm', position: 'right', fill: '#ffb800', fontSize: 8 }} />
          <ReferenceLine y={-5} stroke="#ffb800" strokeDasharray="4 4" strokeWidth={1} />
          <ReferenceLine y={0} stroke="var(--border-bright)" strokeWidth={1} />
          <Line type="monotoneX" dataKey="ap" stroke="#00d4ff" strokeWidth={1.5} dot={false} isAnimationActive={false} name="AP" />
          <Line type="monotoneX" dataKey="si" stroke="#a855f7" strokeWidth={1.5} dot={false} isAnimationActive={false} name="SI" />
          <Line type="monotoneX" dataKey="ml" stroke="#00ff88" strokeWidth={1.5} dot={false} isAnimationActive={false} name="ML" />
        </ComposedChart>
      </ResponsiveContainer>
      <div style={{ display: 'flex', gap: 12, marginTop: 4, paddingLeft: 4 }}>
        {[['AP', '#00d4ff'], ['SI', '#a855f7'], ['ML', '#00ff88']].map(([label, color]) => (
          <div key={label} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <div style={{ width: 16, height: 2, background: color, borderRadius: 1 }} />
            <span style={{ fontFamily: 'JetBrains Mono', fontSize: 9, color: 'var(--text-muted)' }}>{label}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

export function PrecisionChart({ data = [], height = 100 }) {
  const displayData = data.slice(-100)
  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 8, padding: '12px 12px 6px',
    }}>
      <div style={{
        fontFamily: 'JetBrains Mono', fontSize: 10, letterSpacing: '0.12em',
        color: 'var(--text-muted)', fontWeight: 600, marginBottom: 8,
      }}>
        PRECISION SCORE HISTORY
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <AreaChart data={displayData} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
          <defs>
            <linearGradient id="grad-precision" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#00ff88" stopOpacity={0.25} />
              <stop offset="95%" stopColor="#00ff88" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="2 4" stroke="var(--border)" vertical={false} />
          <XAxis dataKey="t" hide />
          <YAxis domain={[0, 100]} tick={{ fontSize: 9 }} tickCount={3} />
          <ReferenceLine y={80} stroke="#00ff88" strokeDasharray="3 3" strokeWidth={1} opacity={0.4} />
          <Area
            type="monotoneX"
            dataKey="score"
            stroke="#00ff88"
            strokeWidth={1.5}
            fill="url(#grad-precision)"
            dot={false}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}
