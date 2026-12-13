/**
 * useVideoStream.ts -- shows the robot camera in the browser.
 *
 * Frames arrive as binary JPEG over a WebSocket and are turned into object URLs.
 *
 * Two details that matter and are easy to get wrong:
 *
 *  * **Revoke the previous object URL.** Creating a blob URL per frame without
 *    releasing it leaks memory at several frames per second until the tab dies.
 *  * **Report a stall, don't just freeze.** If the camera is off or the stream
 *    stops, the last frame stays on screen looking perfectly live. The backend
 *    sends a text "stall" message in that case, and the hook surfaces it so the
 *    UI can say so instead of showing a stale picture as if it were current.
 */

import { useEffect, useRef, useState } from 'react'

export type VideoState = 'connecting' | 'live' | 'stalled' | 'closed'

export interface VideoStats {
  state: VideoState
  fps: number
  frames: number
  width?: number
  height?: number
  detail?: string
}

export function useVideoStream(enabled: boolean) {
  const [url, setUrl] = useState<string | null>(null)
  const [stats, setStats] = useState<VideoStats>({
    state: 'connecting',
    fps: 0,
    frames: 0,
  })

  const lastUrl = useRef<string | null>(null)
  const frames = useRef(0)
  const startedAt = useRef(0)

  useEffect(() => {
    if (!enabled) return

    let ws: WebSocket | null = null
    let retry: number | undefined
    let disposed = false

    const connect = () => {
      if (disposed) return
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      ws = new WebSocket(`${proto}://${location.host}/ws/video`)
      ws.binaryType = 'blob'
      setStats((s) => ({ ...s, state: 'connecting' }))

      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data)
            if (msg.type === 'stall') {
              setStats((s) => ({
                ...s,
                state: 'stalled',
                detail: msg.health?.detail ?? '画面已停止更新',
              }))
            } else if (msg.type === 'hello') {
              setStats((s) => ({ ...s, detail: msg.health?.detail }))
            }
          } catch {
            /* ignore malformed control message */
          }
          return
        }

        const next = URL.createObjectURL(ev.data as Blob)
        // Release the frame we are replacing; see the note at the top.
        if (lastUrl.current) URL.revokeObjectURL(lastUrl.current)
        lastUrl.current = next
        setUrl(next)

        frames.current += 1
        if (!startedAt.current) startedAt.current = performance.now()
        const elapsed = (performance.now() - startedAt.current) / 1000
        const img = new Image()
        img.onload = () =>
          setStats({
            state: 'live',
            frames: frames.current,
            fps: elapsed > 0 ? frames.current / elapsed : 0,
            width: img.naturalWidth,
            height: img.naturalHeight,
          })
        img.src = next
      }

      ws.onclose = () => {
        if (disposed) return
        setStats((s) => ({ ...s, state: 'closed' }))
        retry = window.setTimeout(connect, 3000)
      }
      ws.onerror = () => setStats((s) => ({ ...s, state: 'stalled', detail: '视频连接出错' }))
    }

    connect()

    return () => {
      disposed = true
      if (retry) window.clearTimeout(retry)
      ws?.close()
      if (lastUrl.current) URL.revokeObjectURL(lastUrl.current)
      lastUrl.current = null
    }
  }, [enabled])

  return { url, stats }
}
