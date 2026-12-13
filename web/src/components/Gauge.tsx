/**
 * Gauge.tsx -- a circular gauge for the four quantities that have a meaningful
 * "where in the range am I" reading.
 *
 * Why a gauge and not a number for exactly these four: battery, speed, motor
 * temperature and IMU temperature are values where being at 22% or 78 C matters
 * more than the digits. A number tells you what it is; an arc tells you whether
 * you are near an edge without having to remember the thresholds.
 *
 * The colour bands are per-instance on purpose. "Hot" means different things for
 * a motor (30-60 C is normal, 70+ is not) and for the IMU, which idles around
 * 79 C on this robot -- a shared temperature scale would paint a healthy IMU red
 * and teach the user to ignore red.
 *
 * Plain SVG rather than a charting library: this is one arc, and a dependency for
 * one arc is not worth the bundle or the API surface.
 */

export interface GaugeZone {
  /** Upper bound of this band, inclusive. */
  to: number
  color: string
  /** Shown under the value when the needle is inside this band. */
  note?: string
}

interface Props {
  label: string
  value: number | null
  min?: number
  max: number
  unit?: string
  /** Rendered instead of the number when `value` is null. */
  missingText?: string
  /** Coloured bands, low to high. The last one should cover `max`. */
  zones: GaugeZone[]
  /** Decimal places for the readout. */
  decimals?: number
}

const START = 135   // degrees, clockwise from east
const SWEEP = 270   // total arc, leaving a gap at the bottom

function polar(cx: number, cy: number, r: number, deg: number): [number, number] {
  const a = (deg * Math.PI) / 180
  return [cx + r * Math.cos(a), cy + r * Math.sin(a)]
}

/** An arc path from one angle to another, clockwise. */
function arc(cx: number, cy: number, r: number, from: number, to: number): string {
  const [x1, y1] = polar(cx, cy, r, from)
  const [x2, y2] = polar(cx, cy, r, to)
  const large = Math.abs(to - from) > 180 ? 1 : 0
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`
}

function zoneAt(zones: GaugeZone[], v: number): GaugeZone | null {
  for (const z of zones) {
    if (v <= z.to) return z
  }
  return zones[zones.length - 1] ?? null
}

export function Gauge({
  label, value, min = 0, max, unit, missingText = '—',
  zones, decimals = 0,
}: Props) {
  const SIZE = 120
  const CX = SIZE / 2
  const CY = SIZE / 2
  const R = 44
  const W = 9

  const span = max - min
  // Clamp for drawing but keep the real value in the readout: a reading beyond
  // the top of the scale is information, not something to silently trim.
  const clamped = value === null ? null : Math.max(min, Math.min(max, value))
  const frac = clamped === null || span <= 0 ? 0 : (clamped - min) / span
  const endAngle = START + SWEEP * frac

  const active = value === null ? null : zoneAt(zones, value)
  const color = value === null ? 'var(--line)' : (active?.color ?? 'var(--accent)')

  // Ticks at the band boundaries, so the bands are readable without a legend.
  const ticks = zones.slice(0, -1).map((z) => START + SWEEP * ((z.to - min) / span))

  return (
    <div className="gauge" title={`${label}：${value === null ? missingText : `${value.toFixed(decimals)}${unit ?? ''}`}`}>
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} role="img"
           aria-label={`${label} ${value === null ? missingText : value}`}>
        <path d={arc(CX, CY, R, START, START + SWEEP)} fill="none"
              stroke="var(--line)" strokeWidth={W} strokeLinecap="round" />

        {ticks.map((t, i) => {
          const [x1, y1] = polar(CX, CY, R - W / 2 - 2, t)
          const [x2, y2] = polar(CX, CY, R + W / 2 + 2, t)
          return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2}
                       stroke="var(--bg)" strokeWidth="2" />
        })}

        {clamped !== null && frac > 0.001 ? (
          <path d={arc(CX, CY, R, START, endAngle)} fill="none"
                stroke={color} strokeWidth={W} strokeLinecap="round"
                style={{ transition: 'stroke 0.4s ease' }} />
        ) : null}

        {clamped !== null ? (
          <line
            x1={CX} y1={CY}
            x2={polar(CX, CY, R - W / 2 - 4, endAngle)[0]}
            y2={polar(CX, CY, R - W / 2 - 4, endAngle)[1]}
            stroke={color} strokeWidth="2.5" strokeLinecap="round"
            style={{ transition: 'all 0.4s ease' }}
          />
        ) : null}
        <circle cx={CX} cy={CY} r="3.5" fill={color} />

        {value !== null ? (
          <text x={CX} y={CY + 26} textAnchor="middle"
                fill="var(--muted)" fontSize="11" fontFamily="inherit">
            {label}
          </text>
        ) : null}
      </svg>

      <div className="gauge-readout">
        <span className="gauge-value" style={{ color: value === null ? 'var(--muted)' : color }}>
          {value === null ? missingText : value.toFixed(decimals)}
        </span>
        {value !== null && unit ? <span className="gauge-unit">{unit}</span> : null}
      </div>
      {active?.note && value !== null ? (
        <div className="gauge-note" style={{ color: active.color }}>{active.note}</div>
      ) : null}
    </div>
  )
}

/** The four gauges' bands, in one place so the thresholds are auditable.
 *
 * These are display bands, not safety limits. The only hard limit in the system
 * is the driver's turn-clearance check, which refuses a rotation outright; these
 * colours are advisory.
 */
export const GAUGE_ZONES = {
  // Battery: 20% is the level the safety config is written for.
  battery: [
    { to: 20, color: 'var(--bad)', note: '偏低' },
    { to: 50, color: 'var(--warn)', note: '够用' },
    { to: 100, color: 'var(--ok)', note: '充足' },
  ],
  // Velocity magnitude. 0.35 m/s is the default walking speed and 1.0 m/s the
  // commanded ceiling, so the scale is set where the numbers actually live.
  speed: [
    { to: 0.5, color: 'var(--ok)' },
    { to: 1.0, color: 'var(--warn)' },
    { to: 2.5, color: 'var(--bad)' },
  ],
  // Motor temperature: measured range on this robot is 33-58 C.
  motorTemp: [
    { to: 60, color: 'var(--ok)', note: '正常' },
    { to: 72, color: 'var(--warn)', note: '偏高' },
    { to: 95, color: 'var(--bad)', note: '过热' },
  ],
  // IMU temperature. Measured 79 C at rest, which is normal here -- so 'normal'
  // has to extend past that or the gauge cries wolf from the first frame.
  imuTemp: [
    { to: 85, color: 'var(--ok)', note: '正常' },
    { to: 95, color: 'var(--warn)', note: '偏高' },
    { to: 110, color: 'var(--bad)', note: '过热' },
  ],
}
