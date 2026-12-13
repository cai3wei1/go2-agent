/**
 * api.ts -- everything this app asks the simulator for.
 *
 * All requests go to the same origin and are proxied to the simulator driver, so the
 * app needs no knowledge of ports. Errors are thrown with the server's detail where
 * there is one: "500 Internal Server Error" tells you nothing, while "没有场景
 * 'x'" tells you which click was wrong.
 */
import type { CatalogEntry, GodSnapshot, SimParams, World } from './types'

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  const text = await r.text()
  let body: unknown = null
  try {
    body = text ? JSON.parse(text) : null
  } catch {
    body = text
  }
  if (!r.ok) {
    const detail =
      body && typeof body === 'object' && 'detail' in body
        ? String((body as { detail: unknown }).detail)
        : typeof body === 'string' && body
          ? body
          : r.statusText
    throw new Error(`${r.status} ${detail}`)
  }
  return body as T
}

export const api = {
  // -- the room ---------------------------------------------------------
  world: () => json<World & { ok: boolean }>('/sim/world'),
  saveWorld: (w: World) =>
    json<{ ok: boolean; walls: number; objects: number }>('/sim/world', {
      method: 'PUT',
      body: JSON.stringify(w),
    }),
  reset: (pose?: { x: number; y: number; yaw_deg: number }) =>
    json<{ ok: boolean }>('/sim/reset', {
      method: 'POST',
      body: JSON.stringify(pose ?? {}),
    }),

  // -- palette and params ----------------------------------------------
  catalog: () => json<{ ok: boolean; catalog: CatalogEntry[] }>('/sim/catalog'),
  params: () => json<{ ok: boolean; params: SimParams }>('/sim/params'),
  saveParams: (p: SimParams) =>
    json<{ ok: boolean; params: SimParams; note?: string }>('/sim/params', {
      method: 'PUT',
      body: JSON.stringify(p),
    }),

  /** Back to a clean slate: map and counters cleared, parameters reset, pose kept. */
  refresh: () =>
    json<{ ok: boolean; params: SimParams;
           kept_pose: { x: number; y: number; yaw_deg: number } }>(
      '/sim/refresh', { method: 'POST', body: '{}' }),

  /** The factory values, so the panel never hard-codes them. */
  paramDefaults: () =>
    json<{ ok: boolean; params: SimParams }>('/sim/params/defaults'),

  // -- scenes -----------------------------------------------------------
  scenes: () => json<{ ok: boolean; scenes: string[] }>('/sim/scenes'),
  saveScene: (name: string) =>
    json<{ ok: boolean }>(`/sim/scenes/${encodeURIComponent(name)}`, {
      method: 'POST',
    }),
  loadScene: (name: string) =>
    json<World & { ok: boolean }>(
      `/sim/scenes/${encodeURIComponent(name)}/load`,
      { method: 'POST' },
    ),
  deleteScene: (name: string) =>
    json<{ ok: boolean }>(`/sim/scenes/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),

  // -- the view from above ---------------------------------------------
  god: (limit = 1500) => json<GodSnapshot & { ok: boolean }>(`/sim/god?limit=${limit}`),

  /** The rendered camera frame, as a blob URL the console also uses. */
  frameUrl: () => `/driver/camera/frame`,
}
