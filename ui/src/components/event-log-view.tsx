import { useMemo, useState } from "react"
import { IconCheck, IconCopy } from "@tabler/icons-react"
import { Button } from "./ui/button"
import { Input } from "./ui/input"
import { EmptyState } from "./empty-state"

export interface TraceEvent {
  t: string
  tag: string
  msg: string
}

function tagTone(tag: string): string {
  const upper = tag.toUpperCase()
  if (upper.includes("ERR") || upper.includes("FAIL")) {
    return "bg-destructive/15 text-destructive ring-1 ring-destructive/30"
  }
  if (upper.includes("ABORT") || upper.includes("WARN") || upper === "AST" || upper.includes("RECONCILE")) {
    return "bg-warning/15 text-foreground ring-1 ring-warning/35"
  }
  if (upper === "GIT" || upper === "PARETO" || upper.includes("PROMOT") || upper.includes("PASS")) {
    return "bg-success/15 text-foreground ring-1 ring-success/30"
  }
  if (upper === "LLM" || upper === "EXEC" || upper === "LOOP") {
    return "bg-info/15 text-foreground ring-1 ring-info/30"
  }
  return "bg-secondary text-secondary-foreground"
}

export function EventLogView({
  events,
  compact = false,
  searchable = false,
  emptyMessage = "No events recorded.",
}: {
  events: TraceEvent[]
  compact?: boolean
  searchable?: boolean
  emptyMessage?: string
}) {
  const [selectedTag, setSelectedTag] = useState("ALL")
  const [query, setQuery] = useState("")
  const [copied, setCopied] = useState(false)

  const tagCounts = useMemo(() => {
    const map = new Map<string, number>()
    for (const ev of events) {
      const key = (ev.tag || "INFO").toUpperCase()
      map.set(key, (map.get(key) ?? 0) + 1)
    }
    return [...map.entries()].sort((a, b) => {
      const aErr = a[0].includes("ERR") || a[0].includes("ABORT") ? 0 : 1
      const bErr = b[0].includes("ERR") || b[0].includes("ABORT") ? 0 : 1
      if (aErr !== bErr) return aErr - bErr
      return b[1] - a[1]
    })
  }, [events])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    const list: TraceEvent[] = []
    for (let i = events.length - 1; i >= 0; i--) {
      const ev = events[i]
      if (selectedTag !== "ALL" && (ev.tag || "INFO").toUpperCase() !== selectedTag) continue
      if (needle && !`${ev.t} ${ev.tag} ${ev.msg}`.toLowerCase().includes(needle)) continue
      list.push(ev)
    }
    return list
  }, [events, selectedTag, query])

  async function copyLogs() {
    const lines = filtered
      .slice()
      .reverse()
      .map((ev) => `[${ev.t}] ${ev.tag}: ${ev.msg}`)
      .join("\n")
    try {
      await navigator.clipboard.writeText(lines)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {}
  }

  if (!events.length) {
    return <EmptyState compact={compact} message={emptyMessage} />
  }

  const showToolbar = searchable || tagCounts.length > 1

  return (
    <div className="space-y-1.5">
      {showToolbar && (
        <div className="flex flex-wrap items-center gap-1">
          <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter log tags">
            <button
              type="button"
              onClick={() => setSelectedTag("ALL")}
              aria-pressed={selectedTag === "ALL"}
              className={`rounded px-1.5 py-0.5 font-mono text-2xs transition-colors ${
                selectedTag === "ALL"
                  ? "bg-primary text-primary-foreground font-medium"
                  : "bg-muted text-muted-foreground hover:text-foreground"
              }`}
            >
              All ({events.length})
            </button>
            {tagCounts.map(([tag, count]) => {
              const active = selectedTag === tag
              return (
                <button
                  key={tag}
                  type="button"
                  onClick={() => setSelectedTag(active ? "ALL" : tag)}
                  aria-pressed={active}
                  className={`rounded px-1.5 py-0.5 font-mono text-2xs transition-colors ${
                    active ? "bg-primary text-primary-foreground font-medium" : tagTone(tag)
                  }`}
                >
                  {tag} {count}
                </button>
              )
            })}
          </div>
          <div className="ml-auto flex items-center gap-1">
            {searchable && (
              <Input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter messages…"
                aria-label="Filter event messages"
                className="h-6 w-40 text-xs"
              />
            )}
            <Button
              type="button"
              size="xs"
              variant="ghost"
              className="h-6 px-1.5 text-2xs text-muted-foreground"
              onClick={() => void copyLogs()}
              aria-label="Copy filtered event log"
            >
              {copied ? <IconCheck size={12} /> : <IconCopy size={12} />}
              {copied ? "Copied" : "Copy"}
            </Button>
          </div>
        </div>
      )}

      {filtered.length ? (
        <ol
          className={`${
            compact ? "max-h-56" : "max-h-[calc(100dvh-11.5rem)]"
          } divide-y overflow-auto rounded-lg border bg-card/50 px-2 font-mono text-2xs`}
        >
          {filtered.map((event, i) => {
            const isError = /err|fail/i.test(event.tag)
            return (
              <li
                key={`${event.t}-${event.tag}-${i}`}
                className={`flex items-baseline gap-2 py-1 ${isError ? "bg-destructive/5 -mx-2 px-2" : ""}`}
              >
                <time className="shrink-0 text-muted-foreground tabular-nums">{event.t}</time>
                <span className={`shrink-0 rounded px-1 py-0.25 font-mono text-2xs font-medium ${tagTone(event.tag)}`}>
                  {event.tag}
                </span>
                <span className="min-w-0 wrap-anywhere font-sans text-xs text-foreground">{event.msg}</span>
              </li>
            )
          })}
        </ol>
      ) : (
        <EmptyState compact message="No matching events.">
          <Button
            size="xs"
            variant="outline"
            onClick={() => {
              setSelectedTag("ALL")
              setQuery("")
            }}
          >
            Clear filter
          </Button>
        </EmptyState>
      )}
    </div>
  )
}
