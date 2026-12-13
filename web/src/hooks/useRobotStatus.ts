/**
 * useRobotStatus.ts -- polls the robot's state for the telemetry panel.
 *
 * Polling rather than a socket on purpose: the status payload is small, the
 * panel only needs a couple of updates per second, and a poll is trivially
 * correct when the backend restarts -- a socket would need reconnection logic
 * and would still show a stale panel in the meantime. `staleAfterMs` marks the
 * data as untrustworthy if polls start failing, so the UI can grey out numbers
 * instead of showing old ones as if they were current.
 */

import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { RobotFullStatus } from '../types'

export interface StatusState {
  status: RobotFullStatus | null
  error: string | null
  lastOkAt: number | null
  stale: boolean
}

export function useRobotStatus(intervalMs = 1000) {
  const [state, setState] = useState<StatusState>({
    status: null,
    error: null,
    lastOkAt: null,
    stale: false,
  })
  const lastOk = useRef<number | null>(null)

  useEffect(() => {
    let disposed = false
    let timer: number | undefined

    const tick = async () => {
      try {
        const s = await api.status()
        if (disposed) return
        lastOk.current = Date.now()
        setState({ status: s, error: null, lastOkAt: lastOk.current, stale: false })
      } catch (e) {
        if (disposed) return
        const age = lastOk.current ? Date.now() - lastOk.current : Infinity
        setState((prev) => ({
          ...prev,
          error: e instanceof Error ? e.message : String(e),
          stale: age > 3000,
        }))
      } finally {
        if (!disposed) timer = window.setTimeout(tick, intervalMs)
      }
    }

    tick()
    return () => {
      disposed = true
      if (timer) window.clearTimeout(timer)
    }
  }, [intervalMs])

  return state
}
