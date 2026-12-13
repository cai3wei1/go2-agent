/**
 * Canvas2D.tsx -- the top-down editor and the god view, in one canvas.
 *
 * ## Why one canvas for both
 *
 * The designer and the god view show the same geometry in the same frame. Drawing
 * them separately would mean two transforms, two hit-test grids and two chances to
 * disagree about where a wall is. Here the room is drawn first and the simulation's
 * state is laid over it, so "the robot is inside that sofa" is visible immediately
 * rather than inferred from two pictures.
 *
 * ## Coordinate handling
 *
 * World metres to screen pixels: `sx = ox + x*scale`, `sy = oy - y*scale`. The `y`
 * negation is the one to get wrong -- without it the room is mirrored and everything
 * still looks plausible. Rotated furniture then uses the usual
 * `sx = ox + (x*cos - y*sin)*scale` form.
 *
 * ## Backing store
 *
 * Sized from BOTH client dimensions times devicePixelRatio. Deriving height from
 * width is how the lidar radar ended up drawing ellipses instead of circles; the same
 * mistake here would make distances look different along x and y.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { CatalogEntry, GodSnapshot, Mode, SimObject, Wall, World } from './types'

interface Props {
  world: World
  catalog: CatalogEntry[]
  god: GodSnapshot | null
  mode: Mode
  placeKind: string
  selected: { type: 'object' | 'wall'; index: number } | null
  onSelect: (sel: { type: 'object' | 'wall'; index: number } | null) => void
  onAddWall: (w: Wall) => void
  onAddObject: (kind: string, x: number, y: number) => void
  onMoveObject: (index: number, x: number, y: number) => void
  showCloud: boolean
  showBelief: boolean
}

// The robot's real footprint, from go2_agent/calibration.py. The top-down view shows
// a rectangle at this size so clearances can be judged against the body itself rather
// than guessed at from an arrowhead.
const BODY_LENGTH_M = 0.73
const BODY_WIDTH_M = 0.35

const WALL_DEFAULT_THICKNESS = 0.12
const WALL_DEFAULT_HEIGHT = 2.6

export function Canvas2D(props: Props) {
  const {
    world, catalog, god, mode, placeKind, selected,
    onSelect, onAddWall, onAddObject, onMoveObject, showCloud, showBelief,
  } = props

  const wrapRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [view, setView] = useState({ scale: 46, ox: 300, oy: 260 })
  const [wallStart, setWallStart] = useState<{ x: number; y: number } | null>(null)
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null)
  const dragRef = useRef<{ index: number; dx: number; dy: number } | null>(null)
  const panRef = useRef<{ sx: number; sy: number; ox: number; oy: number } | null>(
    null,
  )

  const toWorld = useCallback(
    (px: number, py: number) => ({
      x: (px - view.ox) / view.scale,
      y: (view.oy - py) / view.scale,
    }),
    [view],
  )

  // -- pointer handling ---------------------------------------------------

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - rect.left
    const py = e.clientY - rect.top
    const p = toWorld(px, py)

    // Middle button or right button pans; that keeps left for editing.
    if (e.button === 1 || e.button === 2) {
      panRef.current = { sx: px, sy: py, ox: view.ox, oy: view.oy }
      e.currentTarget.setPointerCapture(e.pointerId)
      return
    }
    if (e.button !== 0) return

    if (mode === 'wall') {
      if (wallStart === null) {
        setWallStart(p)
      } else {
        const len = Math.hypot(p.x - wallStart.x, p.y - wallStart.y)
        if (len > 0.15) {
          onAddWall({
            x1: wallStart.x, y1: wallStart.y, x2: p.x, y2: p.y,
            thickness: WALL_DEFAULT_THICKNESS, height: WALL_DEFAULT_HEIGHT,
          })
        }
        setWallStart(null)
      }
      return
    }

    if (mode === 'object') {
      onAddObject(placeKind, p.x, p.y)
      return
    }

    // select / drag
    const hitIndex = hitTest(world.objects, p.x, p.y)
    if (hitIndex !== -1) {
      const o = world.objects[hitIndex]
      onSelect({ type: 'object', index: hitIndex })
      dragRef.current = { index: hitIndex, dx: o.x - p.x, dy: o.y - p.y }
      e.currentTarget.setPointerCapture(e.pointerId)
      return
    }
    const wallIndex = hitTestWalls(world.walls, p.x, p.y, view.scale)
    if (wallIndex !== -1) {
      onSelect({ type: 'wall', index: wallIndex })
      return
    }
    onSelect(null)
  }

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - rect.left
    const py = e.clientY - rect.top
    const p = toWorld(px, py)
    setCursor(p)

    if (panRef.current) {
      setView((v) => ({
        ...v,
        ox: panRef.current!.ox + (px - panRef.current!.sx),
        oy: panRef.current!.oy + (py - panRef.current!.sy),
      }))
      return
    }
    if (dragRef.current) {
      const d = dragRef.current
      onMoveObject(d.index, p.x + d.dx, p.y + d.dy)
    }
  }

  const onPointerUp = () => {
    dragRef.current = null
    panRef.current = null
  }

  const onWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - rect.left
    const py = e.clientY - rect.top
    const before = toWorld(px, py)
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12
    setView((v) => {
      const scale = Math.max(6, Math.min(300, v.scale * factor))
      return {
        scale,
        ox: px - before.x * scale,
        oy: py + before.y * scale,
      }
    })
  }

  // -- drawing ------------------------------------------------------------

  useEffect(() => {
    const canvas = canvasRef.current
    const wrap = wrapRef.current
    if (!canvas || !wrap) return

    const dpr = window.devicePixelRatio || 1
    const cw = wrap.clientWidth
    const ch = wrap.clientHeight
    const bw = Math.max(1, Math.round(cw * dpr))
    const bh = Math.max(1, Math.round(ch * dpr))
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw
      canvas.height = bh
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const { scale, ox, oy } = view
    const SX = (x: number) => ox + x * scale
    const SY = (y: number) => oy - y * scale

    ctx.clearRect(0, 0, cw, ch)
    ctx.fillStyle = '#0b1220'
    ctx.fillRect(0, 0, cw, ch)

    // ---- metric grid -----------------------------------------------------
    const step = scale > 70 ? 0.5 : scale > 28 ? 1 : 5
    ctx.lineWidth = 1
    const x0 = Math.floor(-ox / scale / step) * step
    const x1 = (cw - ox) / scale
    const y0 = Math.floor((oy - ch) / scale / step) * step
    const y1 = oy / scale
    ctx.strokeStyle = 'rgba(120, 150, 190, 0.13)'
    for (let x = x0; x <= x1; x += step) {
      ctx.beginPath(); ctx.moveTo(SX(x), 0); ctx.lineTo(SX(x), ch); ctx.stroke()
    }
    for (let y = y0; y <= y1; y += step) {
      ctx.beginPath(); ctx.moveTo(0, SY(y)); ctx.lineTo(cw, SY(y)); ctx.stroke()
    }
    // Axes, so "which way is +x" is never ambiguous.
    ctx.strokeStyle = 'rgba(120, 150, 190, 0.32)'
    ctx.beginPath(); ctx.moveTo(0, SY(0)); ctx.lineTo(cw, SY(0)); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(SX(0), 0); ctx.lineTo(SX(0), ch); ctx.stroke()

    // ---- walls -----------------------------------------------------------
    world.walls.forEach((w, i) => {
      const isSel = selected?.type === 'wall' && selected.index === i
      const dx = w.x2 - w.x1
      const dy = w.y2 - w.y1
      const len = Math.hypot(dx, dy) || 1e-6
      // Thickness drawn at true scale, so a 12 cm wall looks like one.
      const nx = (-dy / len) * (w.thickness / 2)
      const ny = (dx / len) * (w.thickness / 2)
      ctx.beginPath()
      ctx.moveTo(SX(w.x1 + nx), SY(w.y1 + ny))
      ctx.lineTo(SX(w.x2 + nx), SY(w.y2 + ny))
      ctx.lineTo(SX(w.x2 - nx), SY(w.y2 - ny))
      ctx.lineTo(SX(w.x1 - nx), SY(w.y1 - ny))
      ctx.closePath()
      ctx.fillStyle = isSel ? '#8fb4ff' : '#6d7f96'
      ctx.fill()
      if (isSel) {
        ctx.strokeStyle = '#cfe0ff'
        ctx.lineWidth = 2
        ctx.stroke()
      }
    })

    // ---- objects ---------------------------------------------------------
    world.objects.forEach((o, i) => {
      const entry = catalog.find((c) => c.kind === o.kind)
      const w = entry?.width_m ?? 0.5
      const d = entry?.depth_m ?? 0.5
      const isSel = selected?.type === 'object' && selected.index === i
      const col = entry?.color ?? [150, 150, 150]

      ctx.save()
      ctx.translate(SX(o.x), SY(o.y))
      ctx.scale(scale, -scale)
      ctx.rotate(o.yaw)
      ctx.beginPath()
      ctx.rect(-w / 2, -d / 2, w, d)
      ctx.restore()

      ctx.fillStyle = `rgba(${col[0]}, ${col[1]}, ${col[2]}, ${isSel ? 0.95 : 0.65})`
      ctx.fill()
      ctx.strokeStyle = isSel ? '#ffffff' : 'rgba(255,255,255,0.35)'
      ctx.lineWidth = isSel ? 2 : 1
      ctx.stroke()

      // Facing tick: furniture orientation matters for doors and chairs.
      ctx.beginPath()
      ctx.moveTo(SX(o.x), SY(o.y))
      ctx.lineTo(
        SX(o.x + Math.cos(o.yaw) * (w / 2 + 0.12)),
        SY(o.y + Math.sin(o.yaw) * (w / 2 + 0.12)),
      )
      ctx.strokeStyle = 'rgba(255,255,255,0.5)'
      ctx.lineWidth = 1.5
      ctx.stroke()

      // Label, only when there is room for it.
      if (scale > 24) {
        const label = o.kind === 'door' && o.state ? `门·${o.state}` : (entry?.label ?? o.kind)
        ctx.save()
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
        ctx.fillStyle = 'rgba(235, 242, 255, 0.92)'
        ctx.font = '11px ui-sans-serif, system-ui'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        ctx.fillText(label, SX(o.x), SY(o.y))
        ctx.restore()
      }
    })

    // ---- lidar cloud (god view) -----------------------------------------
    if (showCloud && god && god.cloud.length) {
      ctx.fillStyle = 'rgba(140, 190, 255, 0.34)'
      for (const [cx, cy] of god.cloud) {
        ctx.fillRect(SX(cx) - 1, SY(cy) - 1, 2, 2)
      }
    }

    // ---- the wall being drawn -------------------------------------------
    if (mode === 'wall' && wallStart && cursor) {
      ctx.beginPath()
      ctx.moveTo(SX(wallStart.x), SY(wallStart.y))
      ctx.lineTo(SX(cursor.x), SY(cursor.y))
      ctx.strokeStyle = '#f5b301'
      ctx.lineWidth = WALL_DEFAULT_THICKNESS * scale
      ctx.stroke()
    }

    // ---- the robot: truth and belief -------------------------------------
    if (god) {
      const drawRobot = (
        x: number, y: number, yawDeg: number,
        body: string, stroke: string, dashed: boolean,
      ) => {
        const yaw = (yawDeg * Math.PI) / 180
        const hl = BODY_LENGTH_M / 2
        const hw = BODY_WIDTH_M / 2

        ctx.save()
        ctx.translate(SX(x), SY(y))
        ctx.scale(scale, -scale)
        ctx.rotate(yaw)

        // The body itself, at true size.
        ctx.beginPath()
        ctx.rect(-hl, -hw, BODY_LENGTH_M, BODY_WIDTH_M)
        ctx.restore()

        ctx.fillStyle = body
        ctx.fill()
        ctx.strokeStyle = stroke
        ctx.lineWidth = 2
        if (dashed) ctx.setLineDash([6, 4])
        ctx.stroke()
        ctx.setLineDash([])

        // A short tick out of the nose, because a rectangle alone does not say which
        // end is the front and the two headings must be readable at a glance.
        ctx.beginPath()
        ctx.moveTo(SX(x), SY(y))
        ctx.lineTo(SX(x + Math.cos(yaw) * (hl + 0.35)),
                   SY(y + Math.sin(yaw) * (hl + 0.35)))
        ctx.strokeStyle = stroke
        ctx.lineWidth = 2
        ctx.stroke()
      }

      // Solid = where the robot really is; dashed = where it believes it is. The
      // difference between them IS the gyro bias, and a dashed outline reads as
      // "belief" without needing a legend.
      drawRobot(god.true.x, god.true.y, god.true.yaw_deg,
        'rgba(56, 189, 248, 0.9)', '#e0f2fe', false)

      if (showBelief) {
        drawRobot(god.odom.x, god.odom.y, god.odom.yaw_deg,
          'rgba(251, 146, 60, 0.10)', '#fb923c', true)
      }
    }
  }, [world, catalog, god, view, selected, mode, wallStart, cursor, showCloud, showBelief])

  return (
    <div className="canvas-wrap" ref={wrapRef}>
      <canvas
        ref={canvasRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={onPointerUp}
        onWheel={onWheel}
        onContextMenu={(e) => e.preventDefault()}
        style={{ cursor: mode === 'select' ? 'default' : 'crosshair' }}
      />
      <div className="canvas-hint">
        {mode === 'wall'
          ? (wallStart ? '点第二个点完成这面墙' : '点第一个点开始画墙')
          : mode === 'object'
            ? `点击放置：${placeKind}`
            : '拖动家具移动 · 滚轮缩放 · 中键/右键平移'}
        {cursor ? ` · (${cursor.x.toFixed(2)}, ${cursor.y.toFixed(2)})` : ''}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// hit testing
// ---------------------------------------------------------------------------

function hitTest(objects: SimObject[], x: number, y: number): number {
  // Reverse order: the last drawn is on top, so it should be picked first.
  for (let i = objects.length - 1; i >= 0; i--) {
    const o = objects[i]
    const c = Math.cos(-o.yaw)
    const s = Math.sin(-o.yaw)
    const dx = x - o.x
    const dy = y - o.y
    const lx = dx * c - dy * s
    const ly = dx * s + dy * c
    if (Math.abs(lx) <= 0.6 && Math.abs(ly) <= 0.6) return i
  }
  return -1
}

function hitTestWalls(walls: Wall[], x: number, y: number, scale: number): number {
  const tol = 8 / Math.max(1, scale)
  for (let i = walls.length - 1; i >= 0; i--) {
    const w = walls[i]
    const dx = w.x2 - w.x1
    const dy = w.y2 - w.y1
    const l2 = dx * dx + dy * dy
    if (l2 < 1e-9) continue
    const t = Math.max(0, Math.min(1, ((x - w.x1) * dx + (y - w.y1) * dy) / l2))
    const px = w.x1 + t * dx
    const py = w.y1 + t * dy
    if (Math.hypot(x - px, y - py) <= Math.max(tol, w.thickness)) return i
  }
  return -1
}
