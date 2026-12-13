/**
 * TelemetryPanel.tsx -- the robot's parameters.
 *
 * Layout reasoning, from a measured problem in the previous version:
 *
 *   * Eleven values were laid out as a two-row tile grid that filled half its
 *     height, and the four values a driver actually watches were buried among
 *     the seven a driver only consults. So those four become gauges, big enough
 *     to read at a glance, and the rest become a dense row of tiles underneath.
 *   * Nothing is collapsed or hidden. Every field the driver publishes is shown;
 *     ordering carries the emphasis instead of an expander.
 *
 * The distinction kept from the previous version: `telemetry` holds fields
 * actually received, `unavailable` holds fields this firmware never sends. A
 * missing field must not render as a zero, and a never-sent field must not look
 * like "still loading".
 */

import type { RobotFullStatus } from '../types'
import { LidarRadar } from './LidarRadar'
import { Gauge, GAUGE_ZONES } from './Gauge'

interface Props {
  status: RobotFullStatus | null
  stale: boolean
  error: string | null
}

const RAD = 180 / Math.PI

function num(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

function vec(v: unknown): number[] | null {
  return Array.isArray(v) && v.every((x) => typeof x === 'number') ? (v as number[]) : null
}

/** Magnitude of the velocity vector: the speed gauge needs one number, not three. */
function speedOf(vel: number[] | null): number | null {
  if (!vel) return null
  const [x = 0, y = 0, z = 0] = vel
  return Math.sqrt(x * x + y * y + z * z)
}

function Tile({ label, value, unit, missing, hint }: {
  label: string
  value: string
  unit?: string
  missing?: boolean
  hint?: string
}) {
  return (
    <div className={`tile${missing ? ' missing' : ''}`} title={hint}>
      <div className="k">{label}</div>
      <div className="v">
        {value}
        {unit && !missing ? <span className="unit"> {unit}</span> : null}
      </div>
    </div>
  )
}

export function TelemetryPanel({ status, stale, error }: Props) {
  const t = status?.telemetry ?? {}
  const unavailable = status?.unavailable ?? {}
  const link = status?.link
  const st = status?.status

  const height = num(t.body_height)
  const temp = num(t.temperature)                 // IMU temperature
  const motorMax = num(t.motor_temperature_max)
  const yaw = num(t.yaw_speed)
  const rpy = vec(t.rpy)
  const vel = vec(t.velocity)
  const pos = vec(t.position)
  const battery = num(t.battery)
  const voltage = num(t.power_v)
  const cycles = num(t.battery_cycle)
  const batteryAge = num(t.lowstate_age_s)
  const speed = speedOf(vel)

  const standing = height !== null && height >= 0.15

  return (
    <section className="panel area-telemetry">
      <div className="panel-head">
        <strong>机器狗参数</strong>
        <div className="panel-head-right">
          {st ? (
            <span className={`pill ${st.is_fault ? 'bad' : 'ok'}`} title={`状态码 ${st.code}`}>
              {st.label ?? `状态码 ${st.code}`}
            </span>
          ) : null}
          <span className={`pill ${stale ? 'bad' : link?.state === 'connected' ? 'ok' : 'warn'}`}>
            <span className="dot" />
            {stale ? '数据已过期' : link?.state === 'connected' ? '已连接' : link?.state ?? '未知'}
          </span>
        </div>
      </div>

      <div className="panel-body">
        {error ? <div className="error-bar">{error}</div> : null}

        {/* The four values with a meaningful position in a range. */}
        <div className="gauges">
          <Gauge label="电量" value={battery} max={100} unit="%" decimals={0}
                 zones={GAUGE_ZONES.battery} missingText="未读" />
          <Gauge label="速度" value={speed} max={2.5} unit="m/s" decimals={2}
                 zones={GAUGE_ZONES.speed} />
          <Gauge label="电机温度" value={motorMax} max={95} unit="°C" decimals={0}
                 zones={GAUGE_ZONES.motorTemp} />
          <Gauge label="IMU 温度" value={temp} max={110} unit="°C" decimals={0}
                 zones={GAUGE_ZONES.imuTemp} />
        </div>

        {/* Everything else -- present, just not gauge-shaped. */}
        <div className="tgrid">
          <Tile label="机体高度"
                value={height === null ? '—' : height.toFixed(3)} unit="m"
                missing={height === null}
                hint={height !== null && height < 0.15 ? '低于 0.15 m，狗是趴着的' : undefined} />
          <Tile label="姿态"
                value={height === null && !rpy ? '—' : standing ? '站立' : '趴着'}
                missing={height === null && !rpy} />
          <Tile label="偏航角速度"
                value={yaw === null ? '—' : (yaw * RAD).toFixed(1)} unit="°/s"
                missing={yaw === null} />
          <Tile label="姿态角 R/P/Y"
                value={rpy ? rpy.map((x) => (x * RAD).toFixed(1)).join(' / ') : '—'} unit="°"
                missing={!rpy} />
          <Tile label="速度 vx/vy/vz"
                value={vel ? vel.map((x) => x.toFixed(3)).join(' / ') : '—'} unit="m/s"
                missing={!vel} />
          <Tile label="位置 x/y/z"
                value={pos ? pos.map((x) => x.toFixed(2)).join(' / ') : '—'} unit="m"
                missing={!pos} />
          {/* 运动模式 / 步态类型 were removed: both arrived as the bare integer 0
              with no interpretation behind them, and the state pill in the header
              already reports the robot's mode in words. */}
          <Tile label="电压"
                value={voltage === null ? '—' : voltage.toFixed(1)} unit="V"
                missing={voltage === null} />
          <Tile label="电池循环"
                value={cycles === null ? '—' : String(cycles)} unit="次"
                missing={cycles === null} />
          <Tile label="已连接"
                value={link?.connected_for_s == null
                  ? '—' : `${Math.floor(link.connected_for_s / 60)} 分`}
                missing={link?.connected_for_s == null} />
          <Tile label="电量读数"
                value={batteryAge === null ? '—' : batteryAge.toFixed(1)} unit="秒前"
                missing={batteryAge === null}
                hint="电量来自 rt/lf/lowstate，驱动每 5 秒更新一次" />

          {/* Fields the firmware does not publish, dimmed, with the reason. */}
          {Object.entries(unavailable).map(([key, reason]) => (
            <Tile key={key} label={LABELS[key] ?? key} value="未上报" missing hint={reason} />
          ))}
        </div>

        <LidarRadar />

        {status && Object.keys(unavailable).length > 0 ? (
          <div className="note">
            <div><strong>未上报字段（本固件不发送，不是读取失败）：</strong></div>
            {Object.entries(unavailable).map(([k, v]) => (
              <div key={k}>· {k}：{v}</div>
            ))}
          </div>
        ) : status ? null : (
          <div className="hint">正在读取状态…</div>
        )}
      </div>
    </section>
  )
}

const LABELS: Record<string, string> = {
  battery: '电量',
  power_v: '电压',
  range_obstacle: '障碍距离',
  foot_force: '足端受力',
  temperature: '温度',
}
