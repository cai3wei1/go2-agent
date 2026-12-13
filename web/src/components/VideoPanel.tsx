/**
 * VideoPanel.tsx -- top-left quadrant: the robot camera.
 *
 * The panel deliberately distinguishes "live" from "we are showing you the last
 * frame we got", because a frozen image on a robot camera looks exactly like a
 * stationary robot. A stale feed that is not labelled as stale is worse than no
 * feed at all.
 */

import type { VideoStats } from '../hooks/useVideoStream'

interface Props {
  url: string | null
  stats: VideoStats
  onStartCamera: () => void
  onStopCamera: () => void
  busy: boolean
}

const STATE_LABEL: Record<VideoStats['state'], string> = {
  connecting: '连接中',
  live: '直播中',
  stalled: '已停止更新',
  closed: '已断开',
}

const STATE_CLASS: Record<VideoStats['state'], string> = {
  connecting: 'warn',
  live: 'ok',
  stalled: 'bad',
  closed: 'bad',
}

export function VideoPanel({ url, stats, onStartCamera, onStopCamera, busy }: Props) {
  return (
    <section className="panel area-video">
      <div className="panel-head">
        <strong>机器狗视角</strong>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          {stats.width ? (
            <span className="pill">
              {stats.width}×{stats.height}
            </span>
          ) : null}
          {stats.fps > 0 ? <span className="pill">{stats.fps.toFixed(1)} fps</span> : null}
          <span className={`pill ${STATE_CLASS[stats.state]}`}>
            <span className="dot" />
            {STATE_LABEL[stats.state]}
          </span>
          <button className="ghost" onClick={onStartCamera} disabled={busy}>
            开摄像头
          </button>
          <button className="ghost" onClick={onStopCamera} disabled={busy}>
            关摄像头
          </button>
        </div>
      </div>

      <div className="panel-body video-body">
        <div className="video-frame">
          {url ? (
            <img src={url} alt="机器人摄像头画面" />
          ) : (
            <div className="video-empty">
              还没有画面。
              <br />
              点右上角「开摄像头」；首次取流通常需要 2-4 秒。
            </div>
          )}
        </div>
        {stats.state === 'stalled' && stats.detail ? (
          <div className="error-bar" style={{ margin: 10 }}>
            {stats.detail}
          </div>
        ) : null}
      </div>
    </section>
  )
}
