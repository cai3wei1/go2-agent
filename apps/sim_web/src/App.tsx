/**
 * App.tsx -- the simulator's own console.
 *
 * Three things it must do, in this order of importance:
 *
 *  1. build a room quickly (walls as segments, furniture by click, drag to move);
 *  2. show the truth next to the belief, because the whole point of the motion and
 *     gyro models is that they diverge and you cannot fix what you cannot see;
 *  3. expose the realism knobs, so "make the lidar lose chair legs" is a slider and
 *     not a code edit.
 *
 * Edits are local until "应用" is pressed. That is deliberate: every edit could be
 * pushed to the running simulation, but then dragging a sofa would move it out from
 * under the robot mid-test and clear the accumulated map on every mouse move. The
 * apply step is the boundary between designing and running.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { Canvas2D } from './Canvas2D'
import type {
  CatalogEntry, GodSnapshot, Mode, SimObject, SimParams, Wall, World,
} from './types'

const EMPTY: World = { walls: [], objects: [] }

export function App() {
  const [world, setWorld] = useState<World>(EMPTY)
  const [catalog, setCatalog] = useState<CatalogEntry[]>([])
  const [god, setGod] = useState<GodSnapshot | null>(null)
  const [params, setParams] = useState<SimParams | null>(null)
  const [paramsDraft, setParamsDraft] = useState<SimParams | null>(null)
  const [scenes, setScenes] = useState<string[]>([])
  const [sceneName, setSceneName] = useState('demo')
  const [mode, setMode] = useState<Mode>('select')
  const [placeKind, setPlaceKind] = useState('chair')
  const [selected, setSelected] = useState<
    { type: 'object' | 'wall'; index: number } | null
  >(null)
  const [dirty, setDirty] = useState(false)
  const [showCloud, setShowCloud] = useState(true)
  const [showBelief, setShowBelief] = useState(true)
  const [msg, setMsg] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const frameRef = useRef<HTMLImageElement | null>(null)

  const flash = useCallback((m: string) => {
    setMsg(m)
    window.setTimeout(() => setMsg((x) => (x === m ? null : x)), 4000)
  }, [])

  const fail = useCallback((e: unknown) => {
    setErr(e instanceof Error ? e.message : String(e))
    window.setTimeout(() => setErr(null), 6000)
  }, [])

  // ---- initial load ----------------------------------------------------
  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const [w, cat, par, sc] = await Promise.all([
          api.world(), api.catalog(), api.params(), api.scenes(),
        ])
        if (cancelled) return
        setWorld({ walls: w.walls ?? [], objects: w.objects ?? [] })
        setCatalog(cat.catalog ?? [])
        setParams(par.params)
        setParamsDraft(structuredClone(par.params))
        setScenes(sc.scenes ?? [])
      } catch (e) {
        if (!cancelled) fail(e)
      }
    })()
    return () => { cancelled = true }
  }, [fail])

  // ---- god view polling -------------------------------------------------
  useEffect(() => {
    let cancelled = false
    const tick = async () => {
      try {
        const g = await api.god(1500)
        if (!cancelled) setGod(g)
      } catch {
        /* the driver may be restarting; the canvas just keeps the last frame */
      }
    }
    void tick()
    const t = window.setInterval(tick, 700)
    return () => { cancelled = true; window.clearInterval(t) }
  }, [])

  // ---- camera preview (same renderer the agent sees) --------------------
  useEffect(() => {
    let cancelled = false
    const tick = () => {
      const img = frameRef.current
      if (!img) return
      // Cache-busting query so the browser re-fetches rather than reusing the frame.
      img.src = `${api.frameUrl()}?t=${Date.now()}`
    }
    const t = window.setInterval(() => { if (!cancelled) tick() }, 1200)
    tick()
    return () => { cancelled = true; window.clearInterval(t) }
  }, [])

  // ---- editing ----------------------------------------------------------
  const addWall = (w: Wall) => {
    setWorld((v) => ({ ...v, walls: [...v.walls, w] }))
    setDirty(true)
    flash('加了一面墙（记得应用）')
  }

  const addObject = (kind: string, x: number, y: number) => {
    const o: SimObject = { kind, x, y, yaw: 0 }
    if (kind === 'door') o.state = 'closed'
    setWorld((v) => ({ ...v, objects: [...v.objects, o] }))
    setDirty(true)
  }

  const moveObject = (index: number, x: number, y: number) => {
    setWorld((v) => {
      const objects = v.objects.slice()
      objects[index] = { ...objects[index], x, y }
      return { ...v, objects }
    })
    setDirty(true)
  }

  const patchSelected = (patch: Partial<SimObject>) => {
    if (!selected || selected.type !== 'object') return
    setWorld((v) => {
      const objects = v.objects.slice()
      objects[selected.index] = { ...objects[selected.index], ...patch }
      return { ...v, objects }
    })
    setDirty(true)
  }

  const deleteSelected = () => {
    if (!selected) return
    setWorld((v) => {
      if (selected.type === 'object') {
        return {
          ...v,
          objects: v.objects.filter((_, i) => i !== selected.index),
        }
      }
      return { ...v, walls: v.walls.filter((_, i) => i !== selected.index) }
    })
    setSelected(null)
    setDirty(true)
  }

  // Delete key removes the selection, which is what everyone expects.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase()
      if (tag === 'input' || tag === 'textarea') return
      if ((e.key === 'Delete' || e.key === 'Backspace') && selected) {
        e.preventDefault()
        deleteSelected()
      }
      if (e.key === 'Escape') { setSelected(null); setMode('select') }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  // ---- apply / scenes ---------------------------------------------------
  const apply = async () => {
    try {
      const r = await api.saveWorld(world)
      setDirty(false)
      flash(`已应用到仿真：${r.walls} 面墙，${r.objects} 件物体`)
    } catch (e) { fail(e) }
  }

  const applyParams = async () => {
    if (!paramsDraft) return
    try {
      const r = await api.saveParams(paramsDraft)
      setParams(r.params)
      setParamsDraft(structuredClone(r.params))
      flash(r.note ?? '参数已应用')
    } catch (e) { fail(e) }
  }

  const saveScene = async () => {
    try {
      await api.saveScene(sceneName)
      setScenes((await api.scenes()).scenes ?? [])
      flash(`场景「${sceneName}」已保存`)
    } catch (e) { fail(e) }
  }

  const loadScene = async (name: string) => {
    try {
      const w = await api.loadScene(name)
      setWorld({ walls: w.walls ?? [], objects: w.objects ?? [] })
      setSelected(null)
      setDirty(false)
      flash(`已载入「${name}」并应用到仿真`)
    } catch (e) { fail(e) }
  }

  const removeScene = async (name: string) => {
    try {
      await api.deleteScene(name)
      setScenes((await api.scenes()).scenes ?? [])
    } catch (e) { fail(e) }
  }

  const refreshAll = async () => {
    try {
      const r = await api.refresh()
      setParams(r.params)
      setParamsDraft(structuredClone(r.params))
      flash(
        `已刷新：雷达点云已清空，参数恢复默认，`
        + `机器人仍在 (${r.kept_pose.x.toFixed(2)}, ${r.kept_pose.y.toFixed(2)})`,
      )
    } catch (e) { fail(e) }
  }

  const resetRobot = async () => {
    try {
      await api.reset({ x: 0, y: 0, yaw_deg: 0 })
      flash('机器人已归位，累积地图已清空')
    } catch (e) { fail(e) }
  }

  const sel = selected && selected.type === 'object'
    ? world.objects[selected.index] : null

  return (
    <div className="sim-app">
      <header className="sim-header">
        <span className="sim-title">Go2 仿真环境</span>
        <span className="sim-sub">虚拟机器狗 · 与真机互斥</span>
        <div className="grow" />
        {dirty ? <span className="chip warn">有未应用的改动</span> : null}
        <button onClick={apply}>应用房间</button>
        <button onClick={refreshAll}>刷新</button>
        <button onClick={resetRobot}>机器人归位</button>
      </header>

      <div className="sim-main">
        <aside className="sim-left">
          <div className="sec">
            <div className="sec-title">工具</div>
            <div className="btn-row">
              <button className={mode === 'select' ? 'on' : ''}
                      onClick={() => { setMode('select'); setMode('select') }}>
                选择/移动
              </button>
              <button className={mode === 'wall' ? 'on' : ''}
                      onClick={() => setMode('wall')}>
                画墙
              </button>
              <button className={mode === 'object' ? 'on' : ''}
                      onClick={() => setMode('object')}>
                放家具
              </button>
            </div>
          </div>

          <div className="sec">
            <div className="sec-title">家具</div>
            <div className="palette">
              {catalog.map((c) => (
                <button
                  key={c.kind}
                  className={placeKind === c.kind ? 'on' : ''}
                  title={`${c.width_m} × ${c.depth_m} × ${c.height_m} m`}
                  onClick={() => { setPlaceKind(c.kind); setMode('object') }}
                >
                  <span className="swatch"
                        style={{ background: `rgb(${c.color.join(',')})` }} />
                  {c.label}
                </button>
              ))}
            </div>
          </div>

          <div className="sec">
            <div className="sec-title">显示</div>
            <label className="check">
              <input type="checkbox" checked={showCloud}
                     onChange={(e) => setShowCloud(e.target.checked)} />
              雷达点云
            </label>
            <label className="check">
              <input type="checkbox" checked={showBelief}
                     onChange={(e) => setShowBelief(e.target.checked)} />
              机器人的「认知位姿」（橙色）
            </label>
          </div>

          <div className="sec">
            <div className="sec-title">选中</div>
            {sel ? (
              <div className="props">
                <div className="kv"><span>类型</span><b>{sel.kind}</b></div>
                <div className="kv"><span>位置</span>
                  <b>{sel.x.toFixed(2)}, {sel.y.toFixed(2)}</b></div>
                <label className="kv">
                  <span>朝向</span>
                  <input type="range" min={-180} max={180} step={5}
                         value={Math.round((sel.yaw * 180) / Math.PI)}
                         onChange={(e) => patchSelected({
                           yaw: (Number(e.target.value) * Math.PI) / 180,
                         })} />
                  <b>{Math.round((sel.yaw * 180) / Math.PI)}°</b>
                </label>
                {sel.kind === 'door' ? (
                  <label className="kv">
                    <span>门状态</span>
                    <select value={sel.state ?? 'closed'}
                            onChange={(e) => patchSelected({ state: e.target.value })}>
                      <option value="closed">关着</option>
                      <option value="ajar">半开</option>
                      <option value="open">开着</option>
                    </select>
                  </label>
                ) : null}
                <button className="danger" onClick={deleteSelected}>删除（Delete）</button>
              </div>
            ) : selected?.type === 'wall' ? (
              <div className="props">
                <div className="kv"><span>类型</span><b>墙</b></div>
                <button className="danger" onClick={deleteSelected}>删除（Delete）</button>
              </div>
            ) : (
              <div className="muted">没有选中对象</div>
            )}
          </div>

          <div className="sec">
            <div className="sec-title">场景</div>
            <div className="btn-row">
              <input value={sceneName} onChange={(e) => setSceneName(e.target.value)}
                     placeholder="场景名" style={{ flex: 1, minWidth: 0 }} />
              <button onClick={saveScene}>保存</button>
            </div>
            <div className="scene-list">
              {scenes.length === 0 ? <div className="muted">还没有保存的场景</div> : null}
              {scenes.map((s) => (
                <div className="scene-row" key={s}>
                  <button className="link" onClick={() => loadScene(s)}>{s}</button>
                  <button className="link danger" onClick={() => removeScene(s)}>删</button>
                </div>
              ))}
            </div>
          </div>
        </aside>

        <main className="sim-center">
          <Canvas2D
            world={world}
            catalog={catalog}
            god={god}
            mode={mode}
            placeKind={placeKind}
            selected={selected}
            onSelect={setSelected}
            onAddWall={addWall}
            onAddObject={addObject}
            onMoveObject={moveObject}
            showCloud={showCloud}
            showBelief={showBelief}
          />
        </main>

        <aside className="sim-right">
          <div className="sec">
            <div className="sec-title">上帝视角</div>
            {god ? (
              <div className="props">
                <div className="kv"><span>真值</span>
                  <b>{god.true.x.toFixed(2)}, {god.true.y.toFixed(2)}</b></div>
                <div className="kv"><span>真值偏航</span>
                  <b>{god.true.yaw_deg.toFixed(1)}°</b></div>
                <div className="kv"><span>认知偏航</span>
                  <b>{god.odom.yaw_deg.toFixed(1)}°</b></div>
                <div className="kv"><span>偏航误差</span>
                  <b className={Math.abs(god.yaw_error_deg) > 5 ? 'bad' : ''}>
                    {god.yaw_error_deg.toFixed(2)}°
                  </b></div>
                <div className="kv"><span>姿态</span><b>{god.posture}</b></div>
                <div className="kv"><span>相机高度</span>
                  <b>{god.camera_height_m?.toFixed(3) ?? '—'} m</b></div>
                <div className="kv"><span>电量</span><b>{god.battery}%</b></div>
                <div className="kv"><span>体素</span><b>{god.lidar.voxels}</b></div>
                <div className="kv"><span>指令/丢包</span>
                  <b>{god.stats.commands} / {god.stats.dropped}</b></div>
                <div className="kv"><span>碰撞</span>
                  <b className={god.stats.collisions > 0 ? 'bad' : ''}>
                    {god.stats.collisions}
                  </b></div>
                <div className="kv"><span>累计里程</span>
                  <b>{god.stats.distance_m.toFixed(2)} m</b></div>
              </div>
            ) : <div className="muted">读不到仿真状态</div>}
          </div>

          <div className="sec">
            <div className="sec-title">机器狗视角</div>
            <img ref={frameRef} className="sim-frame" alt="仿真相机" />
            <div className="muted small">坐下后相机会降下来（0.385 → 0.23 m）</div>
          </div>

          <div className="sec">
            <div className="sec-title">
              参数
              <button className="mini" onClick={applyParams}>应用</button>
            </div>
            {paramsDraft ? (
              <ParamsEditor value={paramsDraft} onChange={setParamsDraft} />
            ) : <div className="muted">读不到参数</div>}
            {params ? null : null}
          </div>
        </aside>
      </div>

      {msg ? <div className="toast ok">{msg}</div> : null}
      {err ? <div className="toast bad">{err}</div> : null}
    </div>
  )
}

// ---------------------------------------------------------------------------
// parameter editor
// ---------------------------------------------------------------------------

/**
 * Every knob, with the group it belongs to and a one-line explanation.
 *
 * The `hint` is not decoration: these parameters change the realism of the simulation,
 * and a slider labelled "过细丢弃概率" is meaningless without saying that it models the
 * lidar failing to see chair legs. It is shown on hover, and as the input's title.
 */
interface ParamSpec {
  group: string
  path: [keyof SimParams, string]
  label: string
  min: number
  max: number
  step: number
  unit?: string
  hint: string
}

const PARAMS: ParamSpec[] = [
  // ---- lidar ---------------------------------------------------------
  { group: '雷达', path: ['lidar', 'voxel_m'], label: '体素大小', min: 0.02,
    max: 0.15, step: 0.01, unit: ' m',
    hint: '累积地图的空间分辨率。真机是 5 cm。越大，椅子腿这类细零件越容易整个消失。' },
  { group: '雷达', path: ['lidar', 'noise_m'], label: '测距噪声', min: 0, max: 0.08,
    step: 0.005, unit: ' m',
    hint: '每个点的距离误差标准差（一倍σ）。真机在几厘米量级，掠射角更大。' },
  { group: '雷达', path: ['lidar', 'dropout'], label: '单线丢点率', min: 0, max: 0.3,
    step: 0.01,
    hint: '每一条激光线不返回任何点的概率。越大，点云越稀。' },
  { group: '雷达', path: ['lidar', 'azimuth_step_deg'], label: '角分辨率', min: 0.25,
    max: 3, step: 0.25, unit: '°',
    hint: '水平方向的采样间隔。角度步长越大，远处细物体被整条跨过的概率越高。' },
  { group: '雷达', path: ['lidar', 'elev_steps'], label: '垂直线数', min: 4, max: 24,
    step: 1,
    hint: '垂直方向的采样层数。层数少，不同高度的物体分辨就差。' },
  { group: '雷达', path: ['lidar', 'max_range_m'], label: '最大距离', min: 4, max: 30,
    step: 1, unit: ' m',
    hint: '超过这个距离的回波被丢弃。' },
  { group: '雷达', path: ['lidar', 'decay_s'], label: '累积衰减', min: 0, max: 120,
    step: 5, unit: ' s',
    hint: '点在地图里保留多久。0 表示永不遗忘——真机的累积地图就是只增不减，会留下人走过之后的“幽灵”。' },
  { group: '雷达', path: ['lidar', 'min_width_m'], label: '最小可测宽度', min: 0,
    max: 0.2, step: 0.01, unit: ' m',
    hint: '窄于这个宽度的零件可能测不到。0 表示不做这个额外判断，只靠体素和角采样自然丢失。' },
  { group: '雷达', path: ['lidar', 'thin_loss'], label: '过细丢弃概率', min: 0, max: 1,
    step: 0.05,
    hint: '当零件窄于上面的宽度时，它这一次完全不返回点的概率。' },

  // ---- motion --------------------------------------------------------
  { group: '运动', path: ['motion', 'drift_lateral_m'], label: '每 2 m 横移', min: 0,
    max: 1, step: 0.05, unit: ' m',
    hint: '直走时的系统性偏移：走 2 米会横向漂多少。实测真机约 0.3 米。它是转弯半径，不是随机抖动，所以走得越远偏得越多。' },
  { group: '运动', path: ['motion', 'drop_probability'], label: '指令丢包率', min: 0,
    max: 0.5, step: 0.01,
    hint: '指令被静默丢弃的概率。被丢的指令仍然返回成功——Agent 不知道，真机也不会告诉它。默认 0。' },
  { group: '运动', path: ['motion', 'yaw_bias_deg'], label: '陀螺仪初始偏差', min: -3,
    max: 3, step: 0.1, unit: '°',
    hint: '上电时偏航角的固定偏差。这一类 MEMS 陀螺（ICM-42688 级）大约 2°/小时不稳定性，所以默认只给 ±0.5°。' },
  { group: '运动', path: ['motion', 'yaw_drift_deg_per_min'], label: '陀螺仪漂移',
    min: 0, max: 10, step: 0.05, unit: '°/min',
    hint: '偏航角随时间缓慢漂移的速度。0.2°/min = 12°/小时，约为传感器指标的 6 倍（因为上报的是滤波估计量，不是原始积分）。' },
  { group: '运动', path: ['motion', 'publish_hz'], label: '速度发布频率', min: 5,
    max: 50, step: 1, unit: ' Hz',
    hint: '真机需要 25 Hz 才走。低于约 12.5 Hz 会完全不动，仿真也复现这个特性。' },
  { group: '运动', path: ['motion', 'accel_ms2'], label: '加速度', min: 0.2, max: 5,
    step: 0.1, unit: ' m/s²',
    hint: '从静止到达指令速度的加速度。越小起步越肉。' },
  { group: '运动', path: ['motion', 'yaw_accel'], label: '角加速度', min: 0.5, max: 10,
    step: 0.1, unit: ' rad/s²',
    hint: '转向时角速度上升的快慢。' },

  // ---- camera --------------------------------------------------------
  { group: '相机', path: ['camera', 'fov_deg'], label: '视野', min: 60, max: 140,
    step: 1, unit: '°',
    hint: '水平视野。真机实测 95.33°，这是标定值。视野越大，边缘畸变越明显。' },
  { group: '相机', path: ['camera', 'pitch_deg'], label: '站立俯仰', min: -30, max: 30,
    step: 1, unit: '°',
    hint: '站立时的相机俯仰角。真机镜头是水平的，所以默认 0。' },
  { group: '相机', path: ['camera', 'sitting_pitch_deg'], label: '坐下俯仰', min: -30,
    max: 90, step: 1, unit: '°',
    hint: '坐下时相机抬头多少度。坐下是为了看清站着装不下的高处物体，所以默认抬头 60°。' },
  { group: '相机', path: ['camera', 'render_scale'], label: '渲染分辨率', min: 0.2,
    max: 1, step: 0.05,
    hint: '相对 1280×720 的缩放。越小越省 CPU，画面越糊。' },
]

function ParamsEditor(
  { value, onChange }: { value: SimParams; onChange: (p: SimParams) => void },
) {
  const get = (p: [keyof SimParams, string]): number => {
    const group = value[p[0]] as unknown as Record<string, number>
    return Number(group[p[1]] ?? 0)
  }
  const set = (p: [keyof SimParams, string], v: number) => {
    if (!Number.isFinite(v)) return
    const next = structuredClone(value)
    const group = next[p[0]] as unknown as Record<string, number>
    group[p[1]] = v
    onChange(next)
  }

  const groups = Array.from(new Set(PARAMS.map((p) => p.group)))

  return (
    <div className="params">
      {groups.map((g) => (
        <details className="pgroup" key={g} open={g === '雷达'}>
          <summary>
            {g}
            <span className="count">{PARAMS.filter((p) => p.group === g).length}</span>
          </summary>
          {PARAMS.filter((p) => p.group === g).map((s) => {
            const v = get(s.path)
            return (
              <div className="param" key={`${s.path[0]}.${s.path[1]}`}
                   title={s.hint}>
                <span className="param-label">{s.label}</span>
                <input
                  type="range"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={v}
                  onChange={(e) => set(s.path, Number(e.target.value))}
                />
                <input
                  className="param-num"
                  type="number"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={v}
                  onChange={(e) => set(s.path, Number(e.target.value))}
                />
                <span className="param-unit">{s.unit ?? ''}</span>
              </div>
            )
          })}
        </details>
      ))}

      <details className="pgroup">
        <summary>其他<span className="count">2</span></summary>
        <label className="check">
          <input type="checkbox" checked={value.allow_collision}
                 onChange={(e) => onChange({ ...value, allow_collision: e.target.checked })} />
          允许碰撞
        </label>
        <label className="check">
          <input type="checkbox" checked={value.enforce_safety}
                 onChange={(e) => onChange({ ...value, enforce_safety: e.target.checked })} />
          安全守卫（与真机一致地拒绝空间不足的转向）
        </label>
      </details>

      <div className="muted small">
        鼠标停在某一项上会显示它的含义。「应用」推给仿真；「刷新」恢复默认。
      </div>
    </div>
  )
}
