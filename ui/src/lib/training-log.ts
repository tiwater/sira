import { useEffect, useState } from "react"
import type { Evolution } from "./api"

type Events = Evolution["event_log"]
interface SavedLog {
  started: number
  task: string
  saved: number
  events: Events
}

const key = "trax.training-logs.v1"
const maxSessions = 8
const maxEvents = 500

function readLogs(): SavedLog[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(key) ?? "[]")
    if (!Array.isArray(value)) return []
    return value.filter(log => log && typeof log.task === "string" && Number.isFinite(log.saved) && Number.isFinite(log.started)
      && Array.isArray(log.events) && log.events.length && log.events.every((event: Events[number]) =>
        event && typeof event.t === "string" && typeof event.tag === "string" && typeof event.msg === "string"))
      .slice(0, maxSessions)
  } catch { return [] }
}

function sameEvent(a: Events[number], b: Events[number]) {
  return a.t === b.t && a.tag === b.tag && a.msg === b.msg
}

export function useTrainingLogs(evo?: Evolution) {
  const [logs, setLogs] = useState(readLogs)
  useEffect(() => {
    if (!evo?.event_log.length) return
    const events = evo.event_log
    const task = evo.task_id
    const update = () => {
      const saved = readLogs()
      const current = saved[0]
      let overlap = current?.task === task ? Math.min(current.events.length, events.length) : 0
      while (overlap > 0) {
        const offset = current.events.length - overlap
        if (events.slice(0, overlap).every((event, i) => sameEvent(current.events[offset + i], event))) break
        overlap--
      }
      if (overlap === events.length) {
        setLogs(previous => previous[0]?.saved === current.saved ? previous : saved)
        return
      }
      const merged = overlap ? current.events.concat(events.slice(overlap)) : events
      const now = Date.now()
      const next = [{task, started: overlap ? current.started : now, saved: now, events: merged.slice(-maxEvents)},
        ...saved.slice(overlap ? 1 : 0, overlap ? maxSessions : maxSessions - 1)]
      try { localStorage.setItem(key, JSON.stringify(next)) } catch { /* Live events remain available. */ }
      setLogs(next)
    }
    // Serialize read/merge/write when several workspace tabs are polling.
    let active = true
    if (navigator.locks) void navigator.locks.request(key, () => { if (active) update() }).catch(() => { if (active) update() })
    else update()
    return () => { active = false }
  }, [evo])
  const latest = logs[0]
  if (!evo) return latest?.events ?? []
  const live = evo.event_log
  if (!live.length || latest?.task !== evo.task_id || latest.events.length < live.length) return live
  const offset = latest.events.length - live.length
  return live.every((event, i) => sameEvent(latest.events[offset + i], event)) ? latest.events : live
}
