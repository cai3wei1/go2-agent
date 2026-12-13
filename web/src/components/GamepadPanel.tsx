/**
 * GamepadPanel.tsx -- the operator's direct controls.
 *
 * These buttons call `POST /robot/action`, which forwards to the driver. They do
 * **not** go through the language model: pressing "forward" should move the robot,
 * not start a conversation about moving. The safety guard still runs inside the
 * driver-side call, so the same limits apply here.
 *
 * ## Everything is reachable
 *
 * The catalogue is fetched from `/robot/actions` and rendered in full, so the panel
 * cannot drift out of date when an action is added. Previously it was a
 * hand-written subset, which meant `sit`, `walk_square`, `heart` and others existed
 * but had no button -- you had to ask the model for them.
 *
 * The D-pad stays as the fast path for the movements a person actually makes while
 * driving; those are excluded from the grid below it rather than duplicated.
 *
 * ## Dangerous actions need two clicks
 *
 * Flips and jumps sitting in a grid are exactly how they get triggered by accident.
 * Selecting one arms the button -- different label, different colour -- and only
 * the second click sends it. It disarms on its own after a few seconds, so a stray
 * first click cannot leave a flip primed.
 *
 * ## One action at a time
 *
 * Every button disables while a command is in flight; the robot accepts one at a
 * time and a queue would make the panel lie about what is happening. The emergency
 * stop is the exception, because it is needed precisely when something is running.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import type { ActionSpec } from '../types'

interface Props {
  onActionDone?: (msg: string) => void
  onError?: (msg: string) => void
}

interface Settings {
  distance: number
  degrees: number
  speed: number
}

interface LogEntry {
  id: number
  label: string
  detail: string
  ok: boolean
}

let logSeq = 0

/** Movements the D-pad already covers, so they are not repeated in the grid. */
const ON_DPAD = new Set([
  'walk_forward', 'walk_backward', 'strafe', 'turn', 'turn_left', 'turn_right',
  'spin', 'stop',
])

/** Display groups, in the order they appear. Anything unlisted falls into 其他. */
const GROUPS: { title: string; names: string[] }[] = [
  {
    title: '姿态',
    names: ['stand_up', 'stand_down', 'sit', 'rise_sit', 'balance_stand',
            'damp', 'recovery_stand', 'ensure_standing'],
  },
  {
    title: '移动（整段）',
    names: ['walk_square', 'patrol', 'face_direction', 'move_velocity'],
  },
  {
    title: '动作',
    names: ['hello', 'stretch', 'content', 'heart', 'dance', 'demo_show'],
  },
]

/** Seconds a dangerous button stays armed before reverting. */
const ARM_SECONDS = 5

/**
 * Short button labels.
 *
 * The action descriptions are written for the model and are full sentences; on a
 * three-per-row grid they truncate mid-word. These are the labels the panel used
 * before it started deriving them, restored, with entries for the actions added
 * since. Anything missing falls back to the first clause of its description, so a
 * new action still gets a readable button instead of an empty one.
 */
const SHORT_LABELS: Record<string, string> = {
  stand_up: '站起',
  stand_down: '趴下',
  sit: '坐下',
  rise_sit: '起立',
  balance_stand: '平衡站',
  damp: '卸力',
  recovery_stand: '倒地恢复',
  ensure_standing: '确保站立',
  walk_square: '走方形',
  patrol: '巡逻',
  face_direction: '朝某向',
  move_velocity: '定速移动',
  hello: '打招呼',
  stretch: '伸懒腰',
  content: '满足',
  heart: '比心',
  dance: '跳舞',
  demo_show: '演示',
  handstand: '倒立',
  backflip: '后空翻',
  left_flip: '左翻',
  front_jump: '前跳',
  front_pounce: '前扑',
}

/** Button text for an action: the short label if known, else a trimmed description. */
function labelFor(name: string, description?: string): string {
  const short = SHORT_LABELS[name]
  if (short) return short
  const head = (description ?? '').split(/[（(，,。]/)[0]?.trim()
  return head && head.length <= 8 ? head : name
}

const KEYMAP: Record<string, { name: string; label: string; params: (s: Settings) => Record<string, unknown> }> = {
  w: { name: 'walk_forward', label: '前进', params: (s) => ({ distance: s.distance, speed: s.speed }) },
  s: { name: 'walk_backward', label: '后退', params: (s) => ({ distance: s.distance, speed: s.speed }) },
  a: { name: 'strafe', label: '左移', params: (s) => ({ distance: s.distance, direction: 'left', speed: s.speed }) },
  d: { name: 'strafe', label: '右移', params: (s) => ({ distance: s.distance, direction: 'right', speed: s.speed }) },
  q: { name: 'turn_left', label: '左转', params: (s) => ({ degrees: s.degrees }) },
  e: { name: 'turn_right', label: '右转', params: (s) => ({ degrees: s.degrees }) },
}

function Slider({ label, value, min, max, step, unit, onChange, hint }: {
  label: string; value: number; min: number; max: number; step: number
  unit: string; onChange: (v: number) => void; hint?: string
}) {
  return (
    <div className="slider" title={hint}>
      <div className="slider-head">
        <span className="slider-label">{label}</span>
        <span className="slider-value">{value}{unit}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
             onChange={(e) => onChange(Number(e.target.value))} />
    </div>
  )
}

export function GamepadPanel({ onActionDone, onError }: Props) {
  const [busy, setBusy] = useState<string | null>(null)
  // 3 m default: the robot walks accurately enough within 5-8 m, and a longer
  // default means fewer round trips for the common "move it over there" request.
  const [distance, setDistance] = useState(3)
  const [degrees, setDegrees] = useState(90)
  const [speed, setSpeed] = useState(0.3)
  const [log, setLog] = useState<LogEntry[]>([])
  const [actions, setActions] = useState<Record<string, ActionSpec>>({})
  const [loadError, setLoadError] = useState<string | null>(null)
  /** Name of the dangerous action awaiting a second click, if any. */
  const [armed, setArmed] = useState<string | null>(null)

  const settings = useRef<Settings>({ distance, degrees, speed })
  settings.current = { distance, degrees, speed }
  const busyRef = useRef<string | null>(null)
  busyRef.current = busy

  // Load the full catalogue once. Doing it here rather than hard-coding means the
  // panel cannot silently miss an action the driver gained.
  useEffect(() => {
    let cancelled = false
    api.actions()
      .then((r) => { if (!cancelled) setActions(r.actions ?? {}) })
      .catch((e) => {
        if (!cancelled) setLoadError(e instanceof Error ? e.message : String(e))
      })
    return () => { cancelled = true }
  }, [])

  // An armed dangerous action disarms itself, so a stray click cannot leave a flip
  // primed indefinitely.
  useEffect(() => {
    if (!armed) return
    const t = window.setTimeout(() => setArmed(null), ARM_SECONDS * 1000)
    return () => window.clearTimeout(t)
  }, [armed])

  const push = useCallback((label: string, detail: string, ok: boolean) => {
    setLog((l) => [{ id: ++logSeq, label, detail, ok }, ...l].slice(0, 8))
  }, [])

  const run = useCallback(async (
    name: string, params: Record<string, unknown>, label: string,
    confirm = false,
  ) => {
    if (busyRef.current) return
    // The sliders start at 0, but every motion action has a positive minimum
    // (0.05 m, 0.05 m/s, 1 deg). Sending 0 would come back as a rejected action, so
    // say why here instead of surfacing a driver error for something the panel
    // itself allowed.
    const zeroParam = Object.entries(params)
      .find(([, v]) => typeof v === 'number' && v <= 0)
    if (zeroParam) {
      push(label, `${zeroParam[0]} 为 0，不会发出动作（最小有效值见滑杆提示）`, false)
      return
    }
    setBusy(label)
    setArmed(null)
    const started = Date.now()
    try {
      // `confirm` is what the two-click interaction produces; without passing it on,
      // the driver refuses every dangerous action.
      const data = await api.robotAction(name, params, confirm)
      if (data?.error) throw new Error(data.error)

      const m = (data?.measured ?? {}) as Record<string, unknown>
      const bits: string[] = []
      if (m.distance_moved !== undefined) bits.push(`位移 ${Number(m.distance_moved).toFixed(2)} m`)
      if (m.commanded_degrees !== undefined) bits.push(`发送 ${m.commanded_degrees}°`)
      if (m.body_height_before !== undefined && m.body_height !== undefined) {
        bits.push(`高度 ${Number(m.body_height_before).toFixed(3)}→${Number(m.body_height).toFixed(3)}`)
      }
      if (m.duration_s !== undefined) bits.push(`${Number(m.duration_s).toFixed(1)} s`)
      const detail = `${data?.message ?? '完成'}${bits.length ? ` · ${bits.join(' · ')}` : ''}`
      push(label, detail, true)
      onActionDone?.(`${label} → ${detail}`)
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e)
      push(label, `${((Date.now() - started) / 1000).toFixed(1)} s · ${msg}`, false)
      onError?.(`${label} 失败：${msg}`)
    } finally {
      setBusy(null)
    }
  }, [onActionDone, onError, push])

  /** Params for a catalogue action: spec defaults, overridden by the sliders where
   *  the action actually takes that parameter. */
  const paramsFor = useCallback((spec: ActionSpec) => {
    const p: Record<string, unknown> = {}
    for (const [pname, info] of Object.entries(spec.params ?? {})) {
      if (info.default !== undefined) p[pname] = info.default
    }
    const has = (k: string) => k in (spec.params ?? {})
    if (has('distance')) p.distance = settings.current.distance
    if (has('degrees')) p.degrees = settings.current.degrees
    if (has('speed')) p.speed = settings.current.speed
    return p
  }, [])

  const stop = useCallback(async () => {
    try {
      await api.emergencyStop()
      push('急停', '已发送 StopMove', true)
      onActionDone?.('已发送急停')
    } catch (e) {
      onError?.(`急停失败：${e instanceof Error ? e.message : String(e)}`)
    }
  }, [onActionDone, onError, push])

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const el = ev.target as HTMLElement | null
      const tag = el?.tagName?.toLowerCase()
      if (tag === 'input' || tag === 'textarea' || el?.isContentEditable) return
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return
      if (ev.key === ' ') { ev.preventDefault(); void stop(); return }
      const k = KEYMAP[ev.key.toLowerCase()]
      if (!k) return
      ev.preventDefault()
      void run(k.name, k.params(settings.current), k.label)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [run, stop])

  // Everything not on the D-pad, split into the display groups. An action the
  // driver knows but these groups do not mention still appears, in 其他 -- a new
  // action is never invisible.
  const groups = useMemo(() => {
    const free = Object.keys(actions).filter((n) => !ON_DPAD.has(n))
    const used = new Set<string>()
    const out = GROUPS.map((g) => {
      const names = g.names.filter((n) => free.includes(n))
      names.forEach((n) => used.add(n))
      return { title: g.title, names }
    }).filter((g) => g.names.length > 0)
    const rest = free.filter((n) => !used.has(n))
    if (rest.length) out.push({ title: '其他', names: rest })
    return out
  }, [actions])

  const press = (name: string) => {
    const spec = actions[name]
    if (!spec) return
    const label = labelFor(name, spec.description)

    // First click on a dangerous action only arms it. The second click is the human
    // confirmation, and it is passed through as `confirm: true`.
    if (spec.dangerous && armed !== name) {
      setArmed(name)
      return
    }
    void run(name, paramsFor(spec), label, spec.dangerous === true)
  }

  return (
    <section className="panel area-gamepad">
      <div className="panel-head">
        <strong>操作手柄</strong>
        <span className="hint">不经过大模型</span>
      </div>

      <div className="panel-body">
        <button className="estop big" onClick={stop} title="空格键">急停 · StopMove</button>

        <div className="pad-wrap">
          <div className="dpad">
            <button className="dp up" disabled={!!busy} title="W"
                    onClick={() => run('walk_forward', { distance, speed }, '前进')}>▲<span className="dp-key">W</span></button>
            <button className="dp left" disabled={!!busy} title="A"
                    onClick={() => run('strafe', { distance, direction: 'left', speed }, '左移')}>◀<span className="dp-key">A</span></button>
            <button className="dp mid" disabled={!!busy} title="停止"
                    onClick={() => run('stop', {}, '停止')}>停</button>
            <button className="dp right" disabled={!!busy} title="D"
                    onClick={() => run('strafe', { distance, direction: 'right', speed }, '右移')}>▶<span className="dp-key">D</span></button>
            <button className="dp down" disabled={!!busy} title="S"
                    onClick={() => run('walk_backward', { distance, speed }, '后退')}>▼<span className="dp-key">S</span></button>
          </div>

          <div className="turn-col">
            <button className="turn" disabled={!!busy} title="Q"
                    onClick={() => run('turn_left', { degrees }, `左转 ${degrees}°`)}>↺<span className="dp-key">Q</span></button>
            <span className="turn-hint">{degrees}°</span>
            <button className="turn" disabled={!!busy} title="E"
                    onClick={() => run('turn_right', { degrees }, `右转 ${degrees}°`)}>↻<span className="dp-key">E</span></button>
          </div>
        </div>

        <div className="sliders">
          <Slider label="距离" value={distance} min={0} max={8} step={0.1}
                  unit=" m" onChange={setDistance}
                  hint="最小有效值 0.05 m；可以分多次小步走，方便贴近目标" />
          <Slider label="角度" value={degrees} min={0} max={180} step={5}
                  unit="°" onChange={setDegrees}
                  hint="最小有效值 1°；要精细对准就用小角度多次转" />
          <Slider label="速度" value={speed} min={0} max={0.5} step={0.02}
                  unit=" m/s" onChange={setSpeed}
                  hint="最小有效值 0.05 m/s；慢速适合狭窄处和精确停位" />
        </div>

        {loadError ? (
          <div className="auth-error">动作列表读取失败：{loadError}</div>
        ) : null}

        {groups.map((g) => (
          <div key={g.title}>
            <div className="section-label">{g.title}</div>
            <div className="action-grid">
              {g.names.map((name) => {
                const spec = actions[name]
                const isArmed = armed === name
                const label = labelFor(name, spec?.description)
                return (
                  <button
                    key={name}
                    disabled={!!busy}
                    className={spec?.dangerous ? `danger${isArmed ? ' armed' : ''}` : ''}
                    title={spec?.dangerous
                      ? `${spec?.description ?? name}（危险动作，需要点两次）`
                      : spec?.description}
                    onClick={() => press(name)}
                  >
                    {isArmed ? `确认${label}？` : label}
                  </button>
                )
              })}
            </div>
          </div>
        ))}

        <div className="section-label">最近动作</div>
        <div className="action-log">
          {log.length === 0 ? (
            <div className="hint">
              按 W/A/S/D 移动，Q/E 转向，空格急停。危险动作（翻跟头/跳跃）需要点两次。
            </div>
          ) : (
            log.map((e) => (
              <div key={e.id} className={`log-line${e.ok ? '' : ' bad'}`}>
                <span className="log-label">{e.label}</span>
                <span className="log-detail">{e.detail}</span>
              </div>
            ))
          )}
        </div>

        {busy ? <div className="hint running">正在执行：{busy}</div> : null}
      </div>
    </section>
  )
}
