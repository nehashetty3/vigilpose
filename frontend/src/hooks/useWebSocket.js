import { useState, useEffect, useRef, useCallback } from 'react'

const WS_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8000/ws/stream'
const RECONNECT_DELAY_MS = 2000
const MAX_WAVEFORM_POINTS = 200

export function useVigilPoseStream() {
  const [connected, setConnected] = useState(false)
  const [latestFrame, setLatestFrame] = useState(null)
  const [waveformHistory, setWaveformHistory] = useState([])
  const [precisionHistory, setPrecisionHistory] = useState([])
  const [driftHistory, setDriftHistory] = useState([])
  const [events, setEvents] = useState([])
  const wsRef = useRef(null)
  const reconnectRef = useRef(null)
  const frameCountRef = useRef(0)

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return

    try {
      const ws = new WebSocket(WS_URL)
      wsRef.current = ws

      ws.onopen = () => {
        setConnected(true)
        console.log('[WS] Connected to VigilPose stream')
        if (reconnectRef.current) clearTimeout(reconnectRef.current)
      }

      ws.onmessage = (e) => {
        try {
          const frame = JSON.parse(e.data)
          frameCountRef.current++
          setLatestFrame(frame)

          // Update waveform history
          if (frame.signal?.breathing_waveform) {
            const now = Date.now()
            const newPoints = frame.signal.breathing_waveform.map((v, i) => ({
              t: now - (frame.signal.breathing_waveform.length - i) * 40,
              v: parseFloat(v.toFixed(4)),
            }))
            setWaveformHistory(prev => {
              const combined = [...prev, ...newPoints]
              return combined.slice(-MAX_WAVEFORM_POINTS)
            })
          }

          // Update precision history
          if (frame.anomaly?.precision_score !== undefined) {
            setPrecisionHistory(prev => {
              const next = [...prev, {
                t: frameCountRef.current,
                score: frame.anomaly.precision_score,
              }]
              return next.slice(-120)
            })
          }

          // Update drift history
          if (frame.signal?.ap_displacement_mm !== undefined) {
            setDriftHistory(prev => {
              const next = [...prev, {
                t: frameCountRef.current,
                ap: parseFloat((frame.signal.ap_displacement_mm || 0).toFixed(3)),
                si: parseFloat((frame.signal.si_displacement_mm || 0).toFixed(3)),
                ml: parseFloat((frame.signal.ml_displacement_mm || 0).toFixed(3)),
              }]
              return next.slice(-120)
            })
          }

          // Collect anomaly events
          if (frame.anomaly?.events?.length > 0) {
            setEvents(prev => {
              const next = [...frame.anomaly.events, ...prev]
              return next.slice(0, 50)
            })
          }
        } catch (err) {
          console.warn('[WS] Parse error:', err)
        }
      }

      ws.onclose = () => {
        setConnected(false)
        console.log('[WS] Disconnected — reconnecting...')
        reconnectRef.current = setTimeout(connect, RECONNECT_DELAY_MS)
      }

      ws.onerror = (err) => {
        console.warn('[WS] Error:', err)
        ws.close()
      }
    } catch (err) {
      console.warn('[WS] Failed to connect:', err)
      reconnectRef.current = setTimeout(connect, RECONNECT_DELAY_MS)
    }
  }, [])

  useEffect(() => {
    connect()
    return () => {
      if (reconnectRef.current) clearTimeout(reconnectRef.current)
      wsRef.current?.close()
    }
  }, [connect])

  const sendCommand = useCallback((action) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action }))
    }
  }, [])

  return {
    connected,
    latestFrame,
    waveformHistory,
    precisionHistory,
    driftHistory,
    events,
    sendCommand,
    frameCount: frameCountRef.current,
  }
}
