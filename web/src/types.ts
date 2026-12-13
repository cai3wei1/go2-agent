/**
 * types.ts -- the shapes the agent backend and robot driver actually return.
 *
 * Mirrors the live API, including the parts that are easy to get wrong:
 * `telemetry` only contains fields that were really received, `unavailable`
 * explains the ones this firmware never sends, and `status` is the interpreted
 * state code (the field is named `error_code` upstream but is not an error).
 */

export interface LinkState {
  state: 'connected' | 'disconnected' | 'connecting' | 'stale' | 'disabled'
  robot_ip?: string | null
  connected_for_s?: number | null
  last_error?: string | null
  channel_open?: boolean
  seconds_since_state?: number | null
}

export interface RobotStatus {
  code: number | null
  known: boolean
  name: string | null
  label: string | null
  is_fault: boolean | null
}

export interface MediaHealth {
  state: 'ok' | 'no_track' | 'stopped' | 'no_frames' | 'stale'
  detail: string
  age_s?: number | null
  produced?: number | null
  received?: number | null
}

export interface VideoInfo {
  running?: boolean
  fps_target?: number
  produced?: number
  received?: number
  dropped?: number
  width?: number | null
  height?: number | null
  age_s?: number | null
  has_track?: boolean
}

export interface RobotFullStatus {
  link: LinkState
  /** Only fields actually present in the robot's message. */
  telemetry: Record<string, number | number[] | string | null>
  /** Fields this firmware does not publish, with the reason. */
  unavailable: Record<string, string>
  status: RobotStatus
  media: { video: VideoInfo; video_viewers: number }
  media_health: MediaHealth
}

export interface ActionParam {
  type: string
  description?: string
  default?: unknown
  minimum?: number
  maximum?: number
}

export interface ActionSpec {
  description: string
  dangerous: boolean
  params: Record<string, ActionParam>
}

export interface ToolStep {
  kind: 'tool_call' | 'tool_result' | 'reply' | 'reasoning'
  tool?: string
  args?: Record<string, unknown>
  result?: string
  text?: string
  /**
   * Seconds since the turn began, set by the server. Used to show how long each
   * step took; deliberately not stamped on arrival, which would measure the
   * network rather than the work.
   */
  t?: number
  /** Length of a reasoning block, so the UI can summarise it while collapsed. */
  chars?: number
}

export interface ChatResponse {
  reply: string
  steps: ToolStep[]
  session_id: string
  elapsed_s: number
  needs_confirmation: boolean
}

/**
 * One frame from `POST /api/chat/stream`.
 *
 * `seq` counts events within a turn and `t` is seconds since the turn began. Both
 * are produced by the server rather than stamped on arrival, because arrival time
 * and occurrence time differ whenever events queue up behind one slow tool -- so
 * the client can show real durations instead of network timing.
 */
export interface ChatStreamEvent {
  event: string
  data: {
    kind?: 'tool_call' | 'tool_result' | 'reply' | 'reasoning'
    tool?: string
    args?: Record<string, unknown>
    result?: string
    text?: string
    /** Length of a reasoning block, sent alongside the text. */
    chars?: number
    seq?: number
    t?: number
    session_id?: string
    reply?: string
    /** Every reply this turn produced, joined. The brief view shows this. */
    all_replies?: string
    steps?: ToolStep[]
    elapsed_s?: number
    needs_confirmation?: boolean
    detail?: string
    at?: string
  }
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant' | 'system'
  text: string
  steps?: ToolStep[]
  needsConfirmation?: boolean
  at: number
}

export interface AgentDescription {
  llm: { model: string; base_url: string; configured: boolean; mock: boolean }
  robot: { driver_url: string }
  safety: {
    max_distance_m: number
    max_speed_ms: number
    max_turn_deg: number
    max_telemetry_age_s: number
    min_battery_percent: number | null
    confirm_dangerous: boolean
  }
  tools: string[]
}
