/**
 * ChatPanel.tsx -- the conversation with the agent.
 *
 * ## The two views
 *
 * **Brief** shows only what was said: the user's message and every reply the
 * agent produced, joined. The user asked for all replies joined rather than only
 * the final one, because on a turn with three model calls the robot said three
 * things and the earlier two are part of the answer.
 *
 * **Detailed** shows the real timeline. Not "the final reply at the top and the
 * tool calls underneath" -- that was the previous behaviour and it read backwards,
 * because the model's text is what it says BEFORE it acts:
 *
 *     reasoning -> reply -> tool_call -> tool_result -> reasoning -> reply -> ...
 *
 * Every event is rendered where it happened, in order, with no collapsing and no
 * truncation. There is nothing hidden behind a click.
 *
 * ## Live streaming
 *
 * In detailed mode the events appear as the backend emits them, so a 25-second
 * `find_object` sweep shows its progress rather than a blank panel. Timings come
 * from the server (`t`, seconds since the turn began) rather than being stamped on
 * arrival, so they are the real durations.
 *
 * ## Dangerous actions
 *
 * The backend flags `needs_confirmation`; the user answers here and the request is
 * resent with `confirm_dangerous: true`. Consent is per request, never stored.
 */

import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { ChatMessage, ChatStreamEvent, ToolStep } from '../types'

interface Props {
  sessionId: string
  onError?: (msg: string) => void
}

let seq = 0
const nextId = () => `m${++seq}`

/** Step kinds that are part of the timeline. Everything in `steps` is shown. */
const TIMELINE_KINDS = new Set(['tool_call', 'tool_result', 'reasoning', 'reply'])

const timelineOf = (m: ChatMessage) =>
  (m.steps ?? []).filter((s) => TIMELINE_KINDS.has(s.kind))

/**
 * One timeline entry.
 *
 * No collapsing and no truncation: tool output is shown in full in a scrolling
 * box, reasoning is shown in full inline, and replies are shown where they
 * occurred. The only concession to length is that a long *tool result* has its
 * own scroll container so it does not push everything else off the page -- the
 * content is all there and reachable.
 */
function TimelineRow({ step }: { step: ToolStep }) {
  const t = step.t !== undefined ? <span className="step-t">+{step.t.toFixed(1)}s</span> : null

  switch (step.kind) {
    case 'reasoning':
      return (
        <div className="step reasoning">
          <div className="step-head">💭 思考过程（{step.text?.length ?? step.chars ?? 0} 字）{t}</div>
          <pre className="step-body reasoning-text">{step.text}</pre>
        </div>
      )
    case 'tool_call':
      return (
        <div className="step call">
          <div className="step-head">
            → {step.tool}
            <span className="dim"> {JSON.stringify(step.args ?? {})}</span>
            {t}
          </div>
        </div>
      )
    case 'tool_result':
      return (
        <div className="step result">
          <div className="step-head">← {step.tool}{t}</div>
          <pre className="step-body">{step.result}</pre>
        </div>
      )
    case 'reply':
      // Marked as the agent speaking, so it is distinguishable from a tool line.
      return (
        <div className="step reply">
          <div className="step-head">🐾 我说{t}</div>
          <div className="step-body reply-text">{step.text}</div>
        </div>
      )
    default:
      return null
  }
}

export function ChatPanel({ sessionId, onError }: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  /** The turn currently running, rendered live in detailed mode. */
  const [live, setLive] = useState<{ text: string; steps: ToolStep[] } | null>(null)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  // The steer path is async and reads `busy` after an await, so it needs the live
  // value rather than the one captured when the handler was created.
  const busyRef = useRef(false)
  busyRef.current = busy
  const [speak, setSpeak] = useState(false)
  /** Global brief/detailed switch. Brief is the default. */
  const [detail, setDetail] = useState(false)
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages, live, busy])

  // Refill from the stored transcript once, on mount. Without this the panel starts
  // empty after a refresh even though the server still has the conversation.
  //
  // Restored turns carry text only: the transcript stores what was said, not the
  // tool calls, because recording every step would grow the file without bound. In
  // the detailed view they therefore appear without a timeline -- which is honest,
  // and better than pretending the steps were never there.
  useEffect(() => {
    let cancelled = false
    api.history(sessionId)
      .then((h) => {
        if (cancelled || !h.messages?.length) return
        setMessages((prev) => {
          // Do not clobber anything the user has already typed into this session.
          if (prev.length > 0) return prev
          return h.messages.map((m) => ({
            id: nextId(),
            role: (m.role === 'assistant' ? 'assistant'
                   : m.role === 'user' ? 'user' : 'system') as ChatMessage['role'],
            text: m.content,
            at: Date.now(),
          }))
        })
      })
      .catch(() => { /* a backend that is down must not break the panel */ })
    return () => { cancelled = true }
  }, [sessionId])

  const say = (text: string) => {
    if (!speak || !text) return
    try {
      speechSynthesis.cancel()
      const u = new SpeechSynthesisUtterance(text)
      u.lang = 'zh-CN'
      speechSynthesis.speak(u)
    } catch {
      /* speech is optional; never let it break the UI */
    }
  }

  // Interrupting: while a turn is running the panel used to refuse to send at all,
  // so the only way to change the plan was to wait for it to finish. Now a message
  // sent during a turn goes to /chat/steer, which stops the robot, cancels the turn
  // and continues with the new instruction.
  const steer = async (text: string) => {
    if (!busyRef.current) return
    setInput('')
    setMessages((m) => [
      ...m,
      { id: nextId(), role: 'user', text, at: Date.now() },
    ])
    setMessages((m) => [
      ...m,
      { id: nextId(), role: 'system', text: '已插入新要求，正在中止上一条任务…', at: Date.now() },
    ])
    try {
      const r = await api.steer(text, sessionId)
      setMessages((m) => [
        ...m,
        {
          id: nextId(),
          role: 'assistant',
          text: r.reply || '(模型没有返回文本)',
          steps: r.steps,
          needsConfirmation: r.needs_confirmation,
          at: Date.now(),
        },
      ])
      say(r.reply || '')
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e)
      setMessages((m) => [
        ...m,
        { id: nextId(), role: 'system', text: `插入失败：${msg}`, at: Date.now() },
      ])
      onError?.(msg)
    }
  }

  const send = async (text: string, confirmDangerous = false) => {
    const trimmed = text.trim()
    if (!trimmed) return
    if (busyRef.current) {
      await steer(trimmed)
      return
    }
    setBusy(true)
    setInput('')
    setLive({ text: '', steps: [] })
    setMessages((m) => [...m, { id: nextId(), role: 'user', text: trimmed, at: Date.now() }])

    // Accumulated here as well as in state so the final message is built from
    // everything received, not from whatever renders last.
    const steps: ToolStep[] = []
    let allReplies = ''
    let gotDone = false

    const push = (s: ToolStep) => {
      steps.push(s)
      setLive((l) => ({ text: l?.text ?? '', steps: [...steps] }))
    }

    const handle = (ev: ChatStreamEvent) => {
      const d = ev.data
      if (ev.event === 'reasoning') {
        push({ kind: 'reasoning', text: d.text, chars: d.chars, t: d.t })
      } else if (ev.event === 'reply') {
        push({ kind: 'reply', text: d.text, t: d.t })
      } else if (ev.event === 'tool_call') {
        push({ kind: 'tool_call', tool: d.tool, args: d.args, t: d.t })
      } else if (ev.event === 'tool_result') {
        push({ kind: 'tool_result', tool: d.tool, result: d.result, t: d.t })
      } else if (ev.event === 'done') {
        gotDone = true
        if (d.steps?.length) {
          // The server's list is authoritative: it has every event even if a frame
          // was dropped, and it carries the same ordering.
          steps.length = 0
          steps.push(...d.steps)
        }
        allReplies = d.all_replies || d.reply || ''
        setMessages((m) => [
          ...m,
          {
            id: nextId(),
            role: 'assistant',
            text: allReplies || '(模型没有返回文本)',
            steps: [...steps],
            needsConfirmation: d.needs_confirmation,
            at: Date.now(),
          },
        ])
        setLive(null)
        say(allReplies)
      } else if (ev.event === 'error') {
        setMessages((m) => [
          ...m,
          { id: nextId(), role: 'system', text: `请求失败：${d.detail ?? '未知错误'}`, at: Date.now() },
        ])
        onError?.(d.detail ?? '请求失败')
        setLive(null)
      }
    }

    try {
      await api.chatStream(trimmed, sessionId, handle, confirmDangerous)
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e)
      setMessages((m) => [
        ...m,
        { id: nextId(), role: 'system', text: `请求失败：${msg}`, at: Date.now() },
      ])
      onError?.(msg)
      setLive(null)
    } finally {
      setBusy(false)
      // A stream that ended without `done` (dropped connection) still keeps what
      // arrived, rather than discarding it silently.
      if (gotDone === false && steps.length > 0) {
        const joined = steps.filter((s) => s.kind === 'reply')
          .map((s) => s.text ?? '').join('\n\n')
        setMessages((m) => [
          ...m,
          { id: nextId(), role: 'assistant', text: joined || '(回复中断)',
            steps: [...steps], at: Date.now() },
        ])
      }
      setLive(null)
    }
  }

  const resetSession = async () => {
    try {
      await api.reset(sessionId)
      setMessages([])
      setLive(null)
    } catch (e) {
      onError?.(`清空会话失败：${e instanceof Error ? e.message : String(e)}`)
    }
  }

  const renderMessage = (m: ChatMessage) => {
    const rows = timelineOf(m)
    const replies = rows.filter((s) => s.kind === 'reply').length

    return (
      <div key={m.id} className={`msg ${m.role}`}>
        {detail ? (
          // The whole timeline, in order. The message text is not repeated here
          // because each reply already appears at its own point in the sequence.
          rows.length === 0 ? (
            <div className="msg-text">{m.text}</div>
          ) : (
            <div className="steps">
              {rows.map((s, i) => <TimelineRow key={i} step={s} />)}
            </div>
          )
        ) : (
          <>
            <div className="msg-text">{m.text}</div>
            {replies > 1 ? (
              <div className="msg-meta">
                <span className="mini-info">{replies} 段回复（已拼接）</span>
              </div>
            ) : null}
          </>
        )}

        {m.needsConfirmation ? (
          <div className="confirm-bar">
            <span>这是危险动作，需要你确认。</span>
            <button className="estop" disabled={busy}
                    onClick={() => send(m.text ? `${m.text} （确认执行）` : '确认执行', true)}>
              确认执行
            </button>
          </div>
        ) : null}
      </div>
    )
  }

  return (
    <section className="panel area-chat">
      <div className="panel-head">
        <strong>对话</strong>
        <div className="chat-toolbar">
          <div className="seg" role="group" aria-label="显示详细程度">
            <button className={!detail ? 'on' : ''} onClick={() => setDetail(false)}>简略</button>
            <button className={detail ? 'on' : ''} onClick={() => setDetail(true)}>详细</button>
          </div>
          <label className="chat-opt">
            <input type="checkbox" checked={speak} onChange={(e) => setSpeak(e.target.checked)} />
            朗读
          </label>
          <button className="ghost" onClick={resetSession} disabled={busy}>清空</button>
        </div>
      </div>

      <div className="panel-body chat-body">
        <div className="chat-log" ref={logRef}>
          {messages.length === 0 && !live ? (
            <div className="hint">
              用自然语言指挥机器狗，例如：
              <br />· 站起来
              <br />· 往前走 0.5 米
              <br />· 前面有什么
              <br />· 找到门口然后坐下
              <br />· 现在什么状态
            </div>
          ) : null}

          {messages.map(renderMessage)}

          {/* The turn in progress: same rendering, so what you watch happen is
              what stays on screen afterwards. */}
          {live ? (
            <div className="msg assistant live">
              {detail ? (
                live.steps.length === 0 ? (
                  <div className="hint">机器狗正在处理…</div>
                ) : (
                  <div className="steps">
                    {live.steps.map((s, i) => <TimelineRow key={i} step={s} />)}
                    {busy ? <div className="step pending">…</div> : null}
                  </div>
                )
              ) : (
                <div className="hint">机器狗正在处理…</div>
              )}
            </div>
          ) : busy ? (
            <div className="msg system">机器狗正在处理…</div>
          ) : null}
        </div>

        <div className="chat-input">
          <textarea
            value={input}
            placeholder="说点什么…（Enter 发送，Shift+Enter 换行）"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void send(input)
              }
            }}
          />
          <button className="primary" onClick={() => void send(input)} disabled={!input.trim()}>
            {busy ? '插入' : '发送'}
          </button>
        </div>
      </div>
    </section>
  )
}
