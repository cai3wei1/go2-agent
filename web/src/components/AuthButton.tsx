/**
 * AuthButton.tsx -- who you are, and a way to change it.
 *
 * Sits in the video panel's header because that is the only always-visible strip
 * on the page, and because "am I logged in" has to be answerable at a glance: it
 * changes whether anything is saved and whether dangerous actions are allowed.
 *
 * Anonymous is presented as a normal state with a stated consequence ("不会保存")
 * rather than as a problem to fix. The user asked for anonymous operation to keep
 * working, so nagging about it would be wrong -- but silently not saving their
 * memory would be worse, so the consequence is always on screen.
 *
 * The panel is a popover rather than a route: there is one page, and navigating
 * away from a running robot to log in would be a poor trade.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { ANONYMOUS_IDENTITY, onTokenChange, type Identity } from '../auth'

interface Props {
  onError?: (msg: string) => void
  /** Called after a successful login or logout. May be given a message. */
  onChanged?: (msg?: string) => void
}

export function AuthButton({ onError, onChanged }: Props) {
  const [ident, setIdent] = useState<Identity | null>(null)
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const boxRef = useRef<HTMLDivElement>(null)

  const refresh = useCallback(async () => {
    try {
      const me = await api.me()
      setIdent(me.identity)
    } catch {
      // A backend that is down must not make the header lie about being logged
      // in; keep the last known value rather than inventing one.
    }
  }, [])

  useEffect(() => {
    void refresh()
    // Re-read whenever the token changes, from anywhere in the app.
    return onTokenChange(() => { void refresh() })
  }, [refresh])

  // Close on a click outside, or on Escape.
  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const submit = async () => {
    if (!username.trim() || !password) return
    setBusy(true)
    setError(null)
    try {
      await api.login(username.trim(), password)
      setPassword('')
      setOpen(false)
      setNote(`已登录为 ${username.trim()}`)
      await refresh()
      onChanged?.(`已登录为 ${username.trim()}`)
      window.setTimeout(() => setNote(null), 4000)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const doLogout = async () => {
    setBusy(true)
    try {
      await api.logout()
      setOpen(false)
      setNote('已退出，现在是不登录状态')
      await refresh()
      onChanged?.('已退出，现在是不登录状态（记忆和对话不再保存）')
      window.setTimeout(() => setNote(null), 4000)
    } catch (e) {
      onError?.(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const i = ident ?? ANONYMOUS_IDENTITY

  return (
    <div className="auth" ref={boxRef}>
      <button className="ghost auth-btn" onClick={() => setOpen((o) => !o)}
              title={i.authenticated
                ? `已登录：${i.username}（工作区 ${i.workspace}）`
                : '未登录：可以用狗，但不会保存'}>
        <span className={`dot ${i.authenticated ? 'ok' : ''}`} />
        {i.authenticated ? i.username : '未登录'}
        {i.authenticated && i.role === 'admin' ? <span className="role">管理员</span> : null}
      </button>

      {note ? <span className="auth-note">{note}</span> : null}

      {open ? (
        <div className="auth-pop">
          {i.authenticated ? (
            <>
              <div className="auth-row">
                <span className="k">账号</span>
                <span className="v">{i.username}</span>
              </div>
              <div className="auth-row">
                <span className="k">角色</span>
                <span className="v">{i.role === 'admin' ? '管理员' : '操作员'}</span>
              </div>
              <div className="auth-row">
                <span className="k">工作区</span>
                <span className="v">{i.workspace}</span>
              </div>
              <div className="auth-hint">
                记忆和对话会保存在你的工作区里。危险动作（翻跟头、跳跃）已解锁。
              </div>
              <button className="ghost" style={{ width: '100%' }} onClick={doLogout} disabled={busy}>
                退出登录
              </button>
            </>
          ) : (
            <>
              <div className="auth-hint">
                <strong>未登录也能用</strong>——可以看画面、用手柄、跟机器狗对话。
                <br />
                但<strong>记忆和对话不会保存</strong>，重启后不保留；翻跟头这类
                不可逆动作需要登录。
              </div>
              <label className="auth-field">
                <span>用户名</span>
                <input value={username} autoFocus
                       onChange={(e) => setUsername(e.target.value)}
                       onKeyDown={(e) => { if (e.key === 'Enter') void submit() }} />
              </label>
              <label className="auth-field">
                <span>密码</span>
                <input type="password" value={password}
                       onChange={(e) => setPassword(e.target.value)}
                       onKeyDown={(e) => { if (e.key === 'Enter') void submit() }} />
              </label>
              {error ? <div className="auth-error">{error}</div> : null}
              <button className="primary" style={{ width: '100%' }}
                      onClick={submit} disabled={busy || !username.trim() || !password}>
                {busy ? '登录中…' : '登录'}
              </button>
            </>
          )}
        </div>
      ) : null}
    </div>
  )
}
