/**
 * auth.ts -- the token, and everything that needs to know when it changes.
 *
 * Two decisions worth recording:
 *
 *  * **The token is kept in localStorage.** That makes it readable by any script
 *    on the origin, so it is the wrong choice for a site that loads third-party
 *    JavaScript. This dashboard loads none, and the alternative (memory only)
 *    would log the user out on every refresh, which for a robot console is worse.
 *
 *  * **Anonymous is a first-class state.** Most of the UI works without a token,
 *    so nothing here throws or blocks when there is none -- it reports "not
 *    logged in" and the app carries on. The only things that change are whether
 *    data is persisted and whether dangerous actions are permitted.
 */

export interface Identity {
  authenticated: boolean
  username: string | null
  role: string
  workspace: string | null
  persistent: boolean
}

export interface WorkspaceInfo {
  owner: string | null
  persistent: boolean
  created?: boolean
  paths?: Record<string, string> | null
  notes?: string[]
}

export interface MeResponse {
  ok: boolean
  identity: Identity
  workspace: WorkspaceInfo
}

const TOKEN_KEY = 'go2.token'

type Listener = (token: string | null) => void
const listeners = new Set<Listener>()

export function getToken(): string | null {
  try {
    return window.localStorage.getItem(TOKEN_KEY)
  } catch {
    return null
  }
}

export function setToken(token: string | null): void {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token)
    else window.localStorage.removeItem(TOKEN_KEY)
  } catch {
    /* private mode, or storage disabled: the app still works anonymously */
  }
  listeners.forEach((fn) => fn(token))
}

export function onTokenChange(fn: Listener): () => void {
  listeners.add(fn)
  return () => listeners.delete(fn)
}

/** Headers for a request that may or may not be authenticated. */
export function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const h: Record<string, string> = { ...(extra ?? {}) }
  const t = getToken()
  if (t) h.Authorization = `Bearer ${t}`
  return h
}

export const ANONYMOUS_IDENTITY: Identity = {
  authenticated: false,
  username: null,
  role: 'anonymous',
  workspace: null,
  persistent: false,
}
