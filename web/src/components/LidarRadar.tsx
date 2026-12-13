/**
 * LidarRadar.tsx -- a top-down view of what the lidar sees.
 *
 * ## What was wrong with the first version
 *
 * The backing store was sized square (`width = height = clientWidth * dpr`) while
 * CSS stretched the element into a wide rectangle, so a square bitmap was scaled
 * non-uniformly and every range ring came out as an ellipse. That is not cosmetic:
 * with a distorted plot, an obstacle at four metres looks closer from one direction
 * than another, which is worse than no plot at all.
 *
 * The fix is to guarantee a square box in CSS *and* size the bitmap from both
 * client dimensions, so the two can never disagree again. The scale is derived from
 * `min(w, h)`, and because the box is square that is exact rather than approximate.
 *
 * ## Point cloud, not an eight-sector chart
 *
 * Eight sector distances cannot show shape, and shape is what decides whether the
 * robot fits through a gap. `/lidar/points` returns the sampled body-frame cloud.
 *
 * ## Coordinates
 *
 * Body frame, metres: x forward, y left, z up. The robot is at the centre facing up:
 *
 *     screen_x = centre - y * scale
 *     screen_y = centre - x * scale
 *
 * The `y` negation is the one to get wrong; getting it wrong mirrors the world and
 * still looks plausible. Written out so it can be checked against one known
 * obstacle rather than re-derived.
 *
 * ## Why more points than before
 *
 * The endpoint samples uniformly from the whole accumulated map, most of which sits
 * outside the four-metre view. Asking for 700 meant most samples were clipped away,
 * which is why the first picture looked so sparse. 2500 is still trivial for canvas
 * at 4 Hz and fills the visible disc properly.
 */

import { useEffect, useRef, useState } from 'react'
import { api } from '../api'

/** Metres from the centre to the edge of the view. */
const RANGE_M = 4.0
/**
 * Points to request per frame.
 *
 * The driver filters by height before sampling, so nearly all of these are in the
 * band. A few hundred is enough to read the shape of a room; 900 keeps the near
 * field dense without sending a large payload four times a second.
 */
const POINT_LIMIT = 2500
/** Poll period. The lidar runs at ~15 Hz; 4 Hz is plenty for a human to read. */
const POLL_MS = 250

/**
 * The vertical band, in the body frame, that can actually obstruct the robot.
 *
 * This is the same band `go2_agent/lidar/obstacles.py` measures against
 * (`HEIGHT_BAND_M`), not a number invented for the picture: the bottom edge is
 * where the floor's own noise ends, and the top edge is above the body. Anything
 * outside it cannot be collided with, so drawing it only adds clutter -- floor
 * returns in particular carpet the whole view in noise.
 *
 * Keeping the two definitions in step matters. If the safety layer ignored a chair
 * seat at 55 cm and the display showed it, the picture would disagree with what the
 * robot actually refuses to walk into.
 */
const HEIGHT_BAND_M: [number, number] = [-0.02, 0.60]

/** Spoke bearings, clockwise from forward, matching the driver's convention. */
const SPOKE_DEGS = [0, 45, 90, 135, 180, 225, 270, 315]

/**
 * Horizontal field of view of the front camera, in degrees.
 *
 * Measured on this robot (`FOV_CENTER_DEG` in `go2_agent/calibration.py`), not the
 * nominal figure from a datasheet. Drawn as two rays from the robot so it is
 * obvious where the camera stops seeing -- which is the question that matters when
 * something appears in the lidar but cannot be recognised, or the reverse.
 */
const CAMERA_FOV_DEG = 95.33

type Pt = [number, number, number]

interface Props {
  onError?: (msg: string) => void
}

export function LidarRadar({ onError }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [open, setOpen] = useState(false)
  const [points, setPoints] = useState<Pt[]>([])
  const [total, setTotal] = useState(0)
  const [reason, setReason] = useState<string | null>(null)
  /** How many points across the whole cloud fall inside the height band. */
  const [inBandTotal, setInBandTotal] = useState(0)

  useEffect(() => {
    if (!open) return
    let cancelled = false
    let timer: number | undefined

    const tick = async () => {
      try {
        const r = await api.lidarPoints(POINT_LIMIT,
                                        HEIGHT_BAND_M[0], HEIGHT_BAND_M[1])
        if (cancelled) return
        if (!r.ok) {
          setReason(r.reason ?? '雷达暂时没有数据')
          setPoints([])
        } else {
          // The driver already filtered before sampling, so this pass should remove
          // nothing. It stays as a guard: if the band and the server ever disagree,
          // the picture silently showing out-of-band points would be harder to
          // notice than this being a no-op.
          const all = (r.points ?? []) as Pt[]
          const inBand = all.filter(
            (p) => p[2] >= HEIGHT_BAND_M[0] && p[2] <= HEIGHT_BAND_M[1],
          )
          setReason(null)
          setPoints(inBand)
          setInBandTotal(r.in_band ?? 0)
          setTotal(r.total ?? 0)
        }
      } catch (e) {
        if (!cancelled) {
          const m = e instanceof Error ? e.message : String(e)
          setReason(`读取失败：${m}`)
          onError?.(`雷达读取失败：${m}`)
        }
      }
      if (!cancelled) timer = window.setTimeout(tick, POLL_MS)
    }

    void tick()
    return () => {
      cancelled = true
      if (timer) window.clearTimeout(timer)
    }
  }, [open, onError])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !open) return

    // Size the bitmap from BOTH client dimensions. Deriving height from width is
    // what produced ellipses; the two must come from the element, not from each
    // other.
    const dpr = window.devicePixelRatio || 1
    const cw = canvas.clientWidth || 300
    const ch = canvas.clientHeight || cw
    const bw = Math.round(cw * dpr)
    const bh = Math.round(ch * dpr)
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw
      canvas.height = bh
    }

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const cx = bw / 2
    const cy = bh / 2
    // The box is square, so min() is exact. Using it anyway keeps the drawing
    // uniform even if a future stylesheet breaks that guarantee.
    const scale = (Math.min(bw, bh) / 2 - 14 * dpr) / RANGE_M

    ctx.clearRect(0, 0, bw, bh)

    // ---- range rings ------------------------------------------------------
    for (let r = 1; r <= RANGE_M; r++) {
      ctx.beginPath()
      ctx.arc(cx, cy, r * scale, 0, Math.PI * 2)
      // The outermost ring is the limit of what the view claims to show, so it is
      // drawn more firmly than the intermediate ones.
      ctx.strokeStyle = r === RANGE_M
        ? 'rgba(148, 163, 184, 0.45)'
        : 'rgba(148, 163, 184, 0.16)'
      ctx.lineWidth = (r === RANGE_M ? 1.2 : 1) * dpr
      ctx.stroke()
    }

    // Radial spokes at the eight sector boundaries, so a bearing can be read off.
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.10)'
    ctx.lineWidth = 1 * dpr
    for (const deg of SPOKE_DEGS) {
      const a = (deg - 90) * Math.PI / 180
      ctx.beginPath()
      ctx.moveTo(cx, cy)
      ctx.lineTo(cx + Math.cos(a) * RANGE_M * scale,
                 cy + Math.sin(a) * RANGE_M * scale)
      ctx.stroke()
    }

    // ---- points -----------------------------------------------------------
    // Brightness and size both rise as distance falls: at four metres the obstacle
    // about to be hit is the one worth seeing, and two cues read better than one.
    let nearest = Infinity
    for (const p of points) {
      const [x, y] = p
      const sx = cx - y * scale
      const sy = cy - x * scale
      if (sx < 0 || sx > bw || sy < 0 || sy > bh) continue
      const d = Math.hypot(x, y)
      if (d < nearest) nearest = d
      const near = Math.max(0, 1 - d / RANGE_M)
      ctx.fillStyle = `rgba(${Math.round(140 + near * 115)}, ${
        Math.round(190 + near * 55)}, 255, ${0.30 + near * 0.65})`
      const size = (1.2 + near * 1.6) * dpr
      ctx.beginPath()
      ctx.arc(sx, sy, size / 2, 0, Math.PI * 2)
      ctx.fill()
    }

    // ---- camera field of view ---------------------------------------------
    //
    // Two dashed rays from the robot to the edge of the view. Bearing convention is
    // positive-to-the-right, so
    //     screen_x = centre + sin(bearing) * r
    //     screen_y = centre - cos(bearing) * r
    // which puts 0 degrees straight up and +90 degrees to the right.
    //
    // Drawn after the points so the rays stay visible on top of a dense cloud, and
    // in amber so they cannot be mistaken for the range rings.
    const halfFov = CAMERA_FOV_DEG / 2
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.8)'
    ctx.lineWidth = 1.3 * dpr
    ctx.setLineDash([5 * dpr, 4 * dpr])
    for (const sign of [-1, 1]) {
      const a = (sign * halfFov * Math.PI) / 180
      ctx.beginPath()
      ctx.moveTo(cx, cy)
      ctx.lineTo(cx + Math.sin(a) * RANGE_M * scale,
                 cy - Math.cos(a) * RANGE_M * scale)
      ctx.stroke()
    }
    ctx.setLineDash([])

    // ---- robot ------------------------------------------------------------
    // Real body dimensions, so a gap can be judged against the robot itself
    // instead of guessed at.
    const halfW = (0.35 / 2) * scale
    const halfL = (0.73 / 2) * scale
    ctx.fillStyle = 'rgba(56, 189, 248, 0.95)'
    ctx.strokeStyle = 'rgba(8, 13, 22, 0.9)'
    ctx.lineWidth = 1.5 * dpr
    ctx.beginPath()
    ctx.moveTo(cx, cy - halfL)
    ctx.lineTo(cx + halfW, cy + halfL)
    ctx.lineTo(cx - halfW, cy + halfL)
    ctx.closePath()
    ctx.fill()
    ctx.stroke()

    // ---- labels -----------------------------------------------------------
    // Drawn last, each with a dark halo, so they stay readable on top of points
    // instead of being lost in them.
    const label = (text: string, x: number, y: number) => {
      ctx.font = `${9.5 * dpr}px ui-monospace, monospace`
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.lineWidth = 3 * dpr
      ctx.strokeStyle = 'rgba(8, 13, 22, 0.95)'
      ctx.strokeText(text, x, y)
      ctx.fillStyle = 'rgba(203, 216, 234, 0.9)'
      ctx.fillText(text, x, y)
    }

    for (let r = 1; r <= RANGE_M; r++) {
      label(`${r}m`, cx + r * scale, cy - RANGE_M * scale - 6 * dpr)
    }

    if (Number.isFinite(nearest)) {
      label(`最近 ${nearest.toFixed(1)}m`, cx, cy + RANGE_M * scale + 8 * dpr)
    }
  }, [points, open])

  if (!open) {
    return (
      <div className="radar-collapsed">
        <button className="radar-toggle" onClick={() => setOpen(true)}>
          显示雷达图
        </button>
      </div>
    )
  }

  return (
    <div className="radar">
      <div className="radar-head">
        <span className="radar-title">雷达 · 俯视</span>
        <span className="hint">
          {reason
            ? '无数据'
            : `${points.length} 点 / 高度带内 ${inBandTotal} / 全图 ${total}`}
        </span>
        <button className="radar-toggle" onClick={() => setOpen(false)}>关闭</button>
      </div>
      <canvas ref={canvasRef} className="radar-canvas" />
      <div className="hint radar-note">
        {reason
          ? reason
          : `机体坐标系，米，只显示 ${HEIGHT_BAND_M[0]}~${HEIGHT_BAND_M[1]} 米高度内的点`
            + `（能撞到的高度）。机器人朝上，蓝三角是机身实际大小；`
            + `两条虚线是相机视野（${CAMERA_FOV_DEG.toFixed(0)}°），线外看不到。`
            + `空的方向没有回波，不等于通畅。`}
      </div>
    </div>
  )
}
