import { useCallback, useEffect, useState } from 'react'
import { VideoPanel } from './components/VideoPanel'
import { TelemetryPanel } from './components/TelemetryPanel'
import { GamepadPanel } from './components/GamepadPanel'
import { ChatPanel } from './components/ChatPanel'
import { AuthButton } from './components/AuthButton'
import { useVideoStream } from './hooks/useVideoStream'
import { useRobotStatus } from './hooks/useRobotStatus'
import { api } from './api'

/**
 * App.tsx -- the four-quadrant console.
 *
 *     ┌──────────────────┬──────────────────┐
 *     │  视频流           │  操作手柄         │
 *     ├──────────────────┼──────────────────┤
 *     │  机器狗参数       │  对话框           │
 *     └──────────────────┴──────────────────┘
 *
 * The camera is not started automatically. On this robot a live stream costs CPU
 * on the same event loop that publishes motion commands, so it stays off until
 * someone asks for it -- and the panel says so rather than showing a black box.
 */

const SESSION_ID = 'web'

export default function App() {
  const [cameraOn, setCameraOn] = useState(false)
  const [busy, setBusy] = useState(false)
  const [banner, setBanner] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const { url, stats } = useVideoStream(cameraOn)
  const { status, error: statusError, stale } = useRobotStatus(1200)

  const startCamera = useCallback(async () => {
    setBusy(true)
    setError(null)
    try {
      await api.cameraStart(5)
      setCameraOn(true)
    } catch (e) {
      setError(`打开摄像头失败：${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setBusy(false)
    }
  }, [])

  const stopCamera = useCallback(async () => {
    setBusy(true)
    try {
      await api.cameraStop()
      setCameraOn(false)
    } catch (e) {
      setError(`关闭摄像头失败：${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setBusy(false)
    }
  }, [])

  // Takes an optional message so it can be handed straight to a callback that may
  // or may not have something to say (login/logout do; a bare refresh does not).
  const showBanner = useCallback((msg?: string) => {
    if (!msg) return
    setBanner(msg)
    window.setTimeout(() => setBanner((b) => (b === msg ? null : b)), 6000)
  }, [])

  // Is this session driving a simulation? The driver reports it on /health, which
  // nothing else in this panel polls, so it is a cheap dedicated check.
  //
  // The banner is not decoration. A simulated dog answers every command, reports
  // battery and lidar, and renders a camera feed -- there is no observable
  // difference from the real one, and the consequences of confusing them range from
  // wasted effort to someone bricking a demo. So the mode is stated, permanently,
  // in the one colour that cannot be mistaken for the interface.
  const [simMode, setSimMode] = useState(false)
  useEffect(() => {
    let cancelled = false
    const check = async () => {
      try {
        const h = await api.driverHealth()
        if (!cancelled) setSimMode(Boolean(h?.sim))
      } catch {
        if (!cancelled) setSimMode(false)
      }
    }
    void check()
    const t = window.setInterval(check, 5000)
    return () => { cancelled = true; window.clearInterval(t) }
  }, [])

  const modelLabel = status
    ? status.link.state === 'connected'
      ? '已连接'
      : status.link.state
    : '…'

  return (
    <div className="app">
      {simMode ? (
        <div className="sim-banner">
          仿真模式 · 这是一台虚拟机器狗，不是真机
        </div>
      ) : null}

      <VideoPanel
        url={url}
        stats={stats}
        onStartCamera={startCamera}
        onStopCamera={stopCamera}
        busy={busy}
      />

      {/* Anchored over the video header's right edge. Chosen because that strip is
          the only always-visible one, and "am I logged in" changes whether
          anything is saved and whether dangerous actions are allowed -- so it
          should not be buried behind a menu. */}
      <div className="auth-slot">
        <AuthButton onError={(m) => setError(m)} onChanged={showBanner} />
      </div>

      <GamepadPanel
        onActionDone={showBanner}
        onError={(m) => setError(m)}
      />

      <TelemetryPanel status={status} stale={stale} error={statusError} />

      <ChatPanel sessionId={SESSION_ID} onError={(m) => setError(m)} />

      {banner ? (
        <div
          style={{
            position: 'fixed', bottom: 16, left: '50%', transform: 'translateX(-50%)',
            background: '#1e293b', border: '1px solid #334155', borderRadius: 8,
            padding: '10px 16px', fontSize: 13, zIndex: 50, maxWidth: '80vw',
          }}
        >
          {banner}
        </div>
      ) : null}

      {error ? (
        <div
          style={{
            position: 'fixed', top: 16, left: '50%', transform: 'translateX(-50%)',
            background: '#450a0a', border: '1px solid #b91c1c', borderRadius: 8,
            padding: '10px 16px', fontSize: 13, zIndex: 50, maxWidth: '80vw',
            display: 'flex', gap: 12, alignItems: 'center',
          }}
        >
          <span>{error}</span>
          <button className="ghost" onClick={() => setError(null)}>关闭</button>
        </div>
      ) : null}

      <div style={{ position: 'fixed', bottom: 4, right: 8, fontSize: 11, color: '#4b5563' }}>
        {modelLabel}
      </div>
    </div>
  )
}
