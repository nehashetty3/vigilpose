import React, { useRef, useEffect, useCallback } from 'react'

const W = 280, H = 200

function project3D(x, y, z, rotX, rotY) {
  // Rotate around Y axis
  const cosY = Math.cos(rotY), sinY = Math.sin(rotY)
  const x1 = x * cosY - z * sinY
  const z1 = x * sinY + z * cosY
  // Rotate around X axis
  const cosX = Math.cos(rotX), sinX = Math.sin(rotX)
  const y2 = y * cosX - z1 * sinX
  const z2 = y * sinX + z1 * cosX
  // Simple perspective
  const fov = 600
  const dz = fov / (fov + z2 + 300)
  return [x1 * dz + W / 2, y2 * dz + H / 2, z2]
}

export default function SurfaceViewer({ driftMapThumb, driftMeanMm = 0, nPoints = 0 }) {
  const canvasRef = useRef(null)
  const rotRef = useRef({ x: 0.35, y: 0.5 })
  const animRef = useRef(null)
  const driftMapRef = useRef(driftMapThumb)
  const driftRef = useRef(driftMeanMm)
  const isDraggingRef = useRef(false)
  const lastMouseRef = useRef({ x: 0, y: 0 })

  // Update refs without re-creating canvas
  useEffect(() => { driftMapRef.current = driftMapThumb }, [driftMapThumb])
  useEffect(() => { driftRef.current = driftMeanMm }, [driftMeanMm])

  const buildSurface = useCallback(() => {
    // Generate chest-surface grid (20x16 mesh)
    const cols = 20, rows = 16
    const points = []
    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const u = (col / (cols - 1)) * 2 - 1   // -1 to 1
        const v = (row / (rows - 1)) * 1.2 - 0.6
        // Ellipsoid base
        const base = -30 * Math.exp(-(u * u / 0.4 + v * v / 0.2))
        // Use drift map thumbnail if available
        const dm = driftMapRef.current
        let driftVal = 0
        if (dm && dm.length > 0) {
          const r = Math.min(Math.floor((row / rows) * dm.length), dm.length - 1)
          const c = Math.min(Math.floor((col / cols) * dm[0].length), dm[0].length - 1)
          driftVal = Math.min(dm[r][c] / 20, 8)  // scale to visual range
        }
        const x = u * 110
        const y = v * 80
        const z = base - driftVal
        points.push({ x, y, z, u, v, driftVal })
      }
    }
    return { points, cols, rows }
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')

    const draw = () => {
      ctx.clearRect(0, 0, W, H)

      // Dark background with subtle grid
      ctx.fillStyle = '#070d12'
      ctx.fillRect(0, 0, W, H)

      const { points, cols, rows } = buildSurface()
      const rotX = rotRef.current.x
      const rotY = rotRef.current.y

      // Auto-rotate slowly
      rotRef.current.y += 0.003

      // Project all points
      const proj = points.map(p => {
        const [sx, sy, sz] = project3D(p.x, p.y, p.z, rotX, rotY)
        return { sx, sy, sz, drift: p.driftVal }
      })

      // Draw surface quads (back to front)
      const quads = []
      for (let row = 0; row < rows - 1; row++) {
        for (let col = 0; col < cols - 1; col++) {
          const i00 = row * cols + col
          const i10 = row * cols + (col + 1)
          const i01 = (row + 1) * cols + col
          const i11 = (row + 1) * cols + (col + 1)
          const avgZ = (proj[i00].sz + proj[i10].sz + proj[i01].sz + proj[i11].sz) / 4
          const avgDrift = (proj[i00].drift + proj[i10].drift + proj[i01].drift + proj[i11].drift) / 4
          quads.push({ i00, i10, i01, i11, avgZ, avgDrift })
        }
      }
      quads.sort((a, b) => b.avgZ - a.avgZ)

      const globalDrift = driftRef.current
      for (const q of quads) {
        const p00 = proj[q.i00], p10 = proj[q.i10]
        const p01 = proj[q.i01], p11 = proj[q.i11]

        // Color: blend cyan → red based on drift
        const d = Math.min(q.avgDrift / 8, 1)
        const r = Math.round(0 + d * 255)
        const g = Math.round(212 - d * 180)
        const b = Math.round(255 - d * 200)
        const alpha = 0.55 + 0.1 * (1 - d)

        ctx.beginPath()
        ctx.moveTo(p00.sx, p00.sy)
        ctx.lineTo(p10.sx, p10.sy)
        ctx.lineTo(p11.sx, p11.sy)
        ctx.lineTo(p01.sx, p01.sy)
        ctx.closePath()
        ctx.fillStyle = `rgba(${r},${g},${b},${alpha})`
        ctx.fill()
        ctx.strokeStyle = `rgba(${r},${g},${b},0.25)`
        ctx.lineWidth = 0.5
        ctx.stroke()
      }

      // Draw axis indicator (bottom-left)
      const ax = 28, ay = H - 22
      const axLen = 14
      const axDirs = [
        { dir: [1, 0, 0], label: 'AP', color: '#00d4ff' },
        { dir: [0, 1, 0], label: 'SI', color: '#a855f7' },
        { dir: [0, 0, 1], label: 'ML', color: '#00ff88' },
      ]
      for (const { dir, label, color } of axDirs) {
        const [px, py] = project3D(dir[0] * axLen, dir[1] * axLen, dir[2] * axLen, rotX, rotY)
        const [ox, oy] = project3D(0, 0, 0, rotX, rotY)
        const dx = px - ox, dy = py - oy
        ctx.beginPath()
        ctx.moveTo(ax, ay)
        ctx.lineTo(ax + dx, ay + dy)
        ctx.strokeStyle = color
        ctx.lineWidth = 1.5
        ctx.stroke()
        ctx.fillStyle = color
        ctx.font = '9px JetBrains Mono'
        ctx.fillText(label, ax + dx + 2, ay + dy + 3)
      }

      // Drift annotation
      const driftColor = globalDrift > 5 ? '#ff3b4e' : globalDrift > 3 ? '#ffb800' : '#00ff88'
      ctx.fillStyle = driftColor
      ctx.font = '600 11px JetBrains Mono'
      ctx.fillText(`Δ ${globalDrift.toFixed(1)} mm`, 8, 16)
      ctx.fillStyle = 'var(--text-muted)'
      ctx.font = '9px JetBrains Mono'
      ctx.fillText(`${nPoints.toLocaleString()} pts`, 8, 28)

      animRef.current = requestAnimationFrame(draw)
    }

    draw()
    return () => cancelAnimationFrame(animRef.current)
  }, [buildSurface, nPoints])

  // Mouse drag to rotate
  const onMouseDown = (e) => {
    isDraggingRef.current = true
    lastMouseRef.current = { x: e.clientX, y: e.clientY }
  }
  const onMouseMove = (e) => {
    if (!isDraggingRef.current) return
    const dx = e.clientX - lastMouseRef.current.x
    const dy = e.clientY - lastMouseRef.current.y
    rotRef.current.y += dx * 0.01
    rotRef.current.x += dy * 0.01
    lastMouseRef.current = { x: e.clientX, y: e.clientY }
  }
  const onMouseUp = () => { isDraggingRef.current = false }

  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 8, overflow: 'hidden', position: 'relative',
    }}>
      <div style={{
        padding: '8px 12px',
        fontFamily: 'JetBrains Mono', fontSize: 10, letterSpacing: '0.12em',
        color: 'var(--text-muted)', fontWeight: 600,
        borderBottom: '1px solid var(--border)',
        display: 'flex', justifyContent: 'space-between',
      }}>
        <span>SURFACE RECONSTRUCTION</span>
        <span style={{ color: 'var(--text-muted)', fontSize: 9 }}>drag to rotate</span>
      </div>
      <canvas
        ref={canvasRef}
        width={W}
        height={H}
        style={{ display: 'block', cursor: 'grab', width: '100%' }}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseUp}
      />
    </div>
  )
}
