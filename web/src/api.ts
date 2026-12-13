/**
 * api.ts -- every call the UI makes, in one place.
 *
 * All requests go to this origin (the Vite dev server) and are proxied from
 * there, so nothing here needs to know that the agent and the robot driver run
 * on different ports. See vite.config.ts for the proxy table.
 */

import type {
  AgentDescription,
  ChatResponse,
  ChatStreamEvent,
  RobotFullStatus,
} from './types'
import { authHeaders, setToken, type MeResponse } from './auth'

/**
 * Every request carries the bearer token when there is one.
 *
 * Applied centrally rather than per call: a handler that forgot to attach it
 * would silently act as an anonymous caller, which is exactly the kind of bug
 * that looks like "my settings did not save" instead of a bug.
 */
async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  const merged: RequestInit = {
    ...init,
    headers: { ...authHeaders(), ...((init?.headers as Record<string, string>) ?? {}) },
  }
  const res = await fetch(path, merged)
  if (!res.ok) {
    const detail = await res.text().catch(() => '')
    throw new Error(`${res.status} ${res.statusText}${detail ? ` — ${detail.slice(0, 200)}` : ''}`)
  }
  return (await res.json()) as T
}

export const api = {
  health: () => getJson<{ ok: boolean; driver_reachable: boolean; agent: AgentDescription }>('/api/health'),

  agent: () => getJson<AgentDescription>('/api/agent'),

  status: () => getJson<RobotFullStatus>('/api/robot/status'),

  actions: () =>
    getJson<{ count: number; actions: Record<string, import('./types').ActionSpec> }>(
      '/api/robot/actions',
    ),

  /**
   * Interrupt whatever this session is doing and ask for something else instead.
   * The backend stops the robot first, so a walk in progress does not carry on
   * after the instruction that started it has been replaced.
   */
  steer: (message: string, sessionId: string, confirmDangerous = false) =>
    getJson<ChatResponse>('/api/chat/steer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        session_id: sessionId,
        confirm_dangerous: confirmDangerous,
      }),
    }),

  chat: (message: string, sessionId: string, confirmDangerous = false) =>
    getJson<ChatResponse>('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        session_id: sessionId,
        confirm_dangerous: confirmDangerous,
      }),
    }),

  /**
   * The same turn as `chat`, but streamed as it happens.
   *
   * Why this exists: a turn can run for tens of seconds -- `find_object` scans
   * eight directions through the vision model -- and `/chat` returns nothing at
   * all until the whole thing is finished. In detailed mode the user asked to see
   * each tool call and result as it occurs, which is only possible from a stream.
   *
   * Server-Sent Events rather than a WebSocket: the traffic is one-directional for
   * the duration of one request, it is plain HTTP so the existing `/api` proxy
   * carries it unchanged, and the video stream already owns the project's one
   * WebSocket.
   *
   * `fetch` + a manual reader rather than `EventSource`, because `EventSource`
   * cannot issue a POST and the message has to be in the body.
   */
  chatStream: async (
    message: string,
    sessionId: string,
    onEvent: (ev: ChatStreamEvent) => void,
    confirmDangerous = false,
    signal?: AbortSignal,
  ): Promise<void> => {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: authHeaders({
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      }),
      body: JSON.stringify({
        message,
        session_id: sessionId,
        confirm_dangerous: confirmDangerous,
      }),
      signal,
    })
    if (!res.ok) {
      const detail = await res.text().catch(() => '')
      throw new Error(`${res.status} ${res.statusText}${detail ? ` — ${detail.slice(0, 200)}` : ''}`)
    }
    if (!res.body) throw new Error('流式响应没有 body')

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    // Frames are separated by a blank line. A partial frame stays in the buffer
    // until the rest of it arrives, which is what makes this survive chunk
    // boundaries splitting mid-JSON.
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      let sep: number
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const frame = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)
        // Lines starting with ':' are comments -- the keepalives.
        if (!frame || frame.startsWith(':')) continue

        let name = 'message'
        const dataLines: string[] = []
        for (const line of frame.split('\n')) {
          if (line.startsWith('event:')) name = line.slice(6).trim()
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
        }
        if (dataLines.length === 0) continue
        try {
          onEvent({ event: name, data: JSON.parse(dataLines.join('\n')) })
        } catch {
          // A malformed frame must not kill the stream; the next one may be fine.
        }
      }
    }
  },

  /**
   * Run one action directly on the robot, bypassing the model.
   *
   * Used by the operator panel. Kept separate from the agent's tool path on
   * purpose: this is a person pressing a button, not the model deciding.
   */
  /**
   * Run one action directly on the robot, bypassing the model.
   *
   * `confirm` matters for dangerous actions: the backend forwards it to the driver,
   * whose safety guard refuses an unconfirmed flip or jump. The panel implements the
   * two-click interaction, and the second click is what sets this -- without it the
   * confirmation never reached the guard and every dangerous action was refused.
   */
  robotAction: (name: string, params: Record<string, unknown>, confirm = false) =>
    getJson<{ ok?: boolean; action?: string; message?: string; error?: string;
              measured?: Record<string, unknown> }>('/api/robot/action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, params, confirm }),
    }),

  /** The stored transcript for a session, so the panel can refill after a reload. */
  history: (sessionId: string) =>
    getJson<{ session_id: string; workspace: string | null;
              messages: { role: string; content: string }[] }>(
      `/api/history?session_id=${encodeURIComponent(sessionId)}`),

  reset: (sessionId: string) =>
    getJson<{ ok: boolean }>(`/api/reset?session_id=${encodeURIComponent(sessionId)}`, {
      method: 'POST',
    }),

  emergencyStop: () => getJson<{ ok: boolean; error?: string }>('/api/robot/stop', { method: 'POST' }),

  // ---- accounts -----------------------------------------------------------

  /** Who am I, and where does my data live. Answers for anonymous callers too. */
  me: () => getJson<MeResponse>('/api/auth/me'),

  login: async (username: string, password: string) => {
    const out = await getJson<{ ok: boolean; token: string; identity: unknown;
                                workspace: unknown }>('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    })
    // Stored here rather than by the caller, so there is one place a token enters
    // the app and one place it can be audited.
    if (out.token) setToken(out.token)
    return out
  },

  logout: async () => {
    try {
      await getJson<{ ok: boolean }>('/api/auth/logout', { method: 'POST' })
    } finally {
      // Cleared even if the server call failed: a token the user asked to drop
      // should not survive because the network was down.
      setToken(null)
    }
  },

  changePassword: async (username: string, password: string) => {
    const out = await getJson<{ ok: boolean; token: string }>('/api/auth/password', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    })
    if (out.token) setToken(out.token)
    return out
  },

  listUsers: () => getJson<{ ok: boolean; users: { username: string; role: string }[] }>(
    '/api/auth/users'),

  createUser: (username: string, password: string, role = 'operator') =>
    getJson<{ ok: boolean }>('/api/auth/users', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password, role }),
    }),

  deleteUser: (username: string) =>
    getJson<{ ok: boolean }>(`/api/auth/users/${encodeURIComponent(username)}`, {
      method: 'DELETE',
    }),

  workspace: () => getJson<{ ok: boolean; workspace: unknown; usage: unknown }>('/api/workspace'),

  // Straight to the robot driver: these are not agent decisions, they are
  // operator controls, so they bypass the model entirely.
  cameraStart: (fps = 5) =>
    getJson<{ ok: boolean }>('/driver/camera/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fps }),
    }),

  cameraStop: () => getJson<{ ok: boolean }>('/driver/camera/stop', { method: 'POST' }),

  /**
   * The driver's own health, straight from the robot process.
   *
   * The agent's `/api/health` says whether the *agent* can reach the driver; this
   * one also says whether that driver is a simulator. Separate calls because they
   * answer different questions and only this one carries the mode.
   */
  driverHealth: () =>
    getJson<{ ok: boolean; link?: string; sim?: boolean;
              media?: { state?: string; detail?: string } }>('/driver/health'),

  /**
   * Sampled lidar points in the BODY frame, in metres: x forward, y left, z up.
   *
   * Goes straight to the driver rather than through the agent: this is a sensor
   * reading for the operator's eyes, not something the model needs to broker.
   * `limit` caps the sample; a full frame is ~18k points, far more than a 260 px
   * picture can show.
   */
  lidarPoints: (limit = 900, zMin?: number, zMax?: number) => {
    // The band is applied by the driver BEFORE it samples. Filtering the sample here
    // instead would spend the whole sample budget on floor points -- measured: 2500
    // samples yielded only 518 usable points that way, fewer than no filter at all.
    const q = new URLSearchParams({ limit: String(limit) })
    if (zMin !== undefined) q.set('z_min', String(zMin))
    if (zMax !== undefined) q.set('z_max', String(zMax))
    return getJson<{ ok: boolean; reason?: string; total?: number;
                     in_band?: number; returned?: number;
                     frame?: string; points?: number[][] }>(
      `/driver/lidar/points?${q.toString()}`)
  },
}
