import { Fragment, useState } from "react"
import { IconNotes, IconPlayerPlay } from "@tabler/icons-react"
import { EmptyState } from "../../components/empty-state"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../../components/ui/hover-card"
import { SimpleTooltip } from "../../components/ui/tooltip"
import type { LeaderboardAxis, LeaderboardSummaryCard } from "../../lib/v2-types"

function scopeBadgeTone(scope?: string) {
  if (scope === "full_frozen") return "border-success/35 bg-success/12 text-success"
  if (scope === "partial_unseen") return "border-info/35 bg-info/12 text-info"
  if (scope === "unrun") return "border-border bg-muted text-muted-foreground"
  return "border-warning/35 bg-warning/12 text-warning"
}

function shortScopeTag(scope?: string, scopeLabel?: string) {
  if (scope === "full_frozen") return "Frozen"
  if (scope === "partial_unseen") return "Partial"
  if (scope === "unrun") return /pause/i.test(scopeLabel || "") ? "Paused" : "Pending"
  return "Diag"
}

function priorityPillTone(pri?: string) {
  if (pri === "P0") return "bg-primary text-primary-foreground"
  if (pri === "P1") return "bg-info/20 text-foreground ring-1 ring-inset ring-info/45"
  return "bg-secondary text-secondary-foreground ring-1 ring-inset ring-border"
}

function formatMetricValue(val: number, metricLabel: string, markPartial = false) {
  return `${val.toFixed(1)}${metricLabel.includes("%") ? "%" : ""}${markPartial ? "*" : ""}`
}

function cleanMetricUnit(raw: string): string {
  return (raw || "").replace(/^(?:Official|Avg)\s+/i, "").trim()
}

function splitSampleText(raw: string): { primary: string; sub: string } {
  const trimmed = (raw || "").trim()
  const m = trimmed.match(/^(.+?)\s*\(([^)]+)\)\s*$/)
  return m ? { primary: m[1].trim(), sub: m[2].trim() } : { primary: trimmed || "—", sub: "" }
}

function cleanLeaderName(raw: string): string {
  const trimmed = (raw || "").trim()
  const m = trimmed.match(/^(.+?)\s*\(([^)]+)\)\s*$/)
  if (!m) return trimmed
  const base = m[1].trim()
  const qual = m[2]
    .replace(/\b(?:Full|Lite|Overall|FineManip|WBC|CrSemb|Dex|Sep)\s*#\d+\b/gi, "")
    .replace(/#\d+/g, "")
    .trim()
  return qual && !/^(?:Full|Lite)$/i.test(qual) ? `${base} · ${qual}` : base
}

function formatTrackTitle(axis: LeaderboardAxis): string {
  const top = (axis.label_top || "").trim()
  const sub = (axis.label_sub || "").trim().replace(/\s*\(PBW[×x]100\)\s*$/i, "")
  if (!top || top.toLowerCase() === (axis.group || "").trim().toLowerCase()) {
    return sub || top || axis.axis_id
  }
  return sub ? `${top} · ${sub}` : top
}

interface AxisGroupBucket {
  group: string
  priority?: string
  metricLabel: string
  axes: LeaderboardAxis[]
}

export function LeaderboardComparisonTable({
  visibleAxes,
  totalAxesCount,
  groups,
  boardFilter,
  onChangeFilter,
  cards,
  boardPriLabel,
  onOpenReplay,
}: {
  visibleAxes: LeaderboardAxis[]
  totalAxesCount: number
  groups: string[]
  boardFilter: string
  onChangeFilter: (group: string) => void
  cards: LeaderboardSummaryCard[]
  boardPriLabel: Record<string, string>
  onOpenReplay: (target: string) => void
}) {
  const [showAllNotes, setShowAllNotes] = useState(false)
  const [expandedRows, setExpandedRows] = useState<Record<string, boolean>>({})
  const hasAnyNotes = visibleAxes.some((a) => Boolean(a.notes?.trim()))

  const buckets: AxisGroupBucket[] = []
  for (const axis of visibleAxes) {
    let bucket = buckets.find((b) => b.group === axis.group)
    if (!bucket) {
      const card = cards.find(
        (c) => c.id.toLowerCase() === axis.group.toLowerCase() || c.name.toLowerCase().startsWith(axis.group.toLowerCase())
      )
      const priority = boardPriLabel[axis.group] || (card ? boardPriLabel[card.id] : undefined)
      bucket = { group: axis.group, priority, metricLabel: axis.metric_label, axes: [] }
      buckets.push(bucket)
    }
    bucket.axes.push(axis)
  }

  return (
    <section aria-label="Leaderboard suites" className="space-y-2">
      {(groups.length > 2 || hasAnyNotes) && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          {groups.length > 2 ? (
            <div className="flex flex-wrap gap-1" role="group" aria-label="Filter by leaderboard">
              {groups.map((g) => {
                const pri =
                  boardPriLabel[g] ||
                  cards.find((c) => c.id.toLowerCase() === g.toLowerCase())?.priority.match(/\b(P\d)\b/i)?.[1]?.toUpperCase()
                return (
                  <button
                    key={g}
                    type="button"
                    aria-pressed={boardFilter === g}
                    onClick={() => onChangeFilter(g)}
                    className={`rounded-md px-2 py-1 font-mono text-2xs transition-colors ${
                      boardFilter === g
                        ? "bg-primary font-semibold text-primary-foreground shadow-xs"
                        : "border bg-card text-muted-foreground hover:bg-muted hover:text-foreground"
                    }`}
                  >
                    {g === "ALL" ? `All (${totalAxesCount})` : `${pri ? `${pri} · ` : ""}${g}`}
                  </button>
                )
              })}
            </div>
          ) : (
            <div />
          )}

          {hasAnyNotes && (
            <button
              type="button"
              aria-pressed={showAllNotes}
              onClick={() => {
                const next = !showAllNotes
                setShowAllNotes(next)
                if (!next) setExpandedRows({})
              }}
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-2xs font-medium transition-colors ${
                showAllNotes
                  ? "border-primary/40 bg-primary/10 text-primary"
                  : "bg-card text-muted-foreground hover:bg-muted hover:text-foreground"
              }`}
            >
              <IconNotes size={12} />
              Notes
            </button>
          )}
        </div>
      )}

      {visibleAxes.length === 0 ? (
        <EmptyState compact message="No comparison tracks recorded." />
      ) : (
        <div className="overflow-x-auto rounded-lg border bg-card shadow-2xs">
          <table className="w-full min-w-[54rem] border-collapse text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b bg-muted/55 text-2xs font-semibold tracking-wide text-muted-foreground uppercase">
                <th scope="col" className="min-w-[17rem] py-2 pr-2.5 pl-3.5">Track</th>
                <th scope="col" className="px-2.5 py-2">Sample</th>
                <th scope="col" className="px-2.5 py-2 text-right">SIRA</th>
                <th scope="col" className="min-w-[14.5rem] px-3 py-2">
                  <div className="flex items-center justify-between gap-2">
                    <span>vs #1</span>
                    <span className="flex items-center gap-2 font-mono text-[10px] font-normal tracking-normal normal-case">
                      <span className="inline-flex items-center gap-1">
                        <span className="inline-block h-1.5 w-2.5 rounded-full bg-primary" />SIRA
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <span className="inline-block h-2.5 w-0.5 rounded-full bg-foreground" />#1
                      </span>
                    </span>
                  </div>
                </th>
                <th scope="col" className="px-2.5 py-2">#1</th>
                <th scope="col" className="px-2.5 py-2 text-right">Gap</th>
                <th scope="col" className="w-16 py-2 pr-3 pl-2 text-right">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>

            <tbody>
              {buckets.map((bucket) => (
                <Fragment key={bucket.group}>
                  <tr className="border-y bg-muted/35 first:border-t-0">
                    <td colSpan={7} className="px-3.5 py-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          {bucket.priority && (
                            <span className={`rounded px-1.5 py-0.5 font-mono text-2xs font-bold ${priorityPillTone(bucket.priority)}`}>
                              {bucket.priority}
                            </span>
                          )}
                          <span className="font-semibold text-foreground">{bucket.group}</span>
                        </div>
                        <span className="font-mono text-2xs text-muted-foreground">
                          {cleanMetricUnit(bucket.metricLabel)}
                        </span>
                      </div>
                    </td>
                  </tr>

                  {bucket.axes.map((axis, rowIdx) => {
                    const scale = axis.scale > 0 ? axis.scale : 100
                    const siraPct = Math.max(0, Math.min(100, (axis.sira_value / scale) * 100))
                    const leaderPct = Math.max(0, Math.min(100, (axis.leader_value / scale) * 100))
                    const secondaryPct =
                      axis.secondary_value != null ? Math.max(0, Math.min(100, (axis.secondary_value / scale) * 100)) : null
                    const gap = axis.sira_value - axis.leader_value
                    const isUnrun = axis.scope === "unrun"
                    const isLeading = !isUnrun && gap >= 0
                    const isFull = axis.scope === "full_frozen"
                    const sample = splitSampleText(axis.sample_text)
                    const hasNote = Boolean(axis.notes?.trim())
                    const noteOpen = hasNote && (showAllNotes || Boolean(expandedRows[axis.axis_id]))
                    const isLastInBucket = rowIdx === bucket.axes.length - 1
                    const title = formatTrackTitle(axis)

                    return (
                      <Fragment key={axis.axis_id}>
                        <tr
                          className={`align-middle transition-colors hover:bg-muted/25 ${
                            !noteOpen && !isLastInBucket ? "border-b border-border/70" : ""
                          }`}
                        >
                          <td className="py-2.5 pr-2.5 pl-3.5">
                            <div className="flex items-center gap-1.5">
                              <span className="font-semibold whitespace-nowrap text-foreground">{title}</span>
                              <SimpleTooltip content={axis.scope_label || axis.scope}>
                                <span
                                  className={`inline-flex cursor-default items-center rounded-full border px-1.5 py-0.5 font-mono text-[10px] leading-tight font-medium whitespace-nowrap ${scopeBadgeTone(
                                    axis.scope
                                  )}`}
                                >
                                  {shortScopeTag(axis.scope, axis.scope_label)}
                                </span>
                              </SimpleTooltip>
                            </div>
                            <div className="mt-0.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5 font-mono text-2xs text-muted-foreground">
                              <span className="whitespace-nowrap text-foreground/85">{axis.sira_version}</span>
                              <span aria-hidden>·</span>
                              <span className="whitespace-nowrap">{axis.hardware || "Simulator"}</span>
                            </div>
                          </td>

                          <td className="px-2.5 py-2.5 font-mono whitespace-nowrap">
                            <div className="text-xs font-medium text-foreground">{sample.primary}</div>
                            {sample.sub && <div className="text-2xs text-muted-foreground">{sample.sub}</div>}
                          </td>

                          <td className="px-2.5 py-2.5 text-right font-mono whitespace-nowrap">
                            <div
                              className={`text-sm font-bold ${
                                isUnrun ? "text-muted-foreground" : isLeading ? "text-success" : "text-primary"
                              }`}
                            >
                              {formatMetricValue(axis.sira_value, axis.metric_label, !isFull && !isUnrun)}
                            </div>
                            {axis.sira_ci && <div className="text-2xs text-muted-foreground">{axis.sira_ci}</div>}
                          </td>

                          <td className="px-3 py-2.5">
                            <div className="relative py-0.5">
                              <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-secondary/85 ring-1 ring-border ring-inset">
                                {!isLeading && (
                                  <div
                                    aria-hidden
                                    className="absolute inset-y-0 left-0 bg-foreground/[0.06]"
                                    style={{ width: `${leaderPct}%` }}
                                  />
                                )}
                                <div
                                  className={`relative h-full rounded-full transition-all ${isLeading ? "bg-success" : "bg-primary"}`}
                                  style={{ width: `${siraPct <= 0 ? 0 : Math.max(2, siraPct)}%` }}
                                />
                              </div>
                              {secondaryPct != null && (
                                <div
                                  title={`#2: ${axis.secondary_value?.toFixed(1)} (${axis.secondary_name})`}
                                  className="pointer-events-none absolute top-0.5 bottom-0.5 w-0.5 -translate-x-1/2 rounded-full bg-muted-foreground/55"
                                  style={{ left: `${secondaryPct}%` }}
                                />
                              )}
                              <div
                                title={`#1: ${formatMetricValue(axis.leader_value, axis.metric_label)} (${axis.leader_name})`}
                                className="pointer-events-none absolute top-0 bottom-0 w-1 -translate-x-1/2 rounded-full bg-foreground ring-2 ring-card"
                                style={{ left: `${leaderPct}%` }}
                              />
                            </div>
                            {axis.secondary_name && axis.secondary_value != null && (
                              <div
                                className="mt-1 max-w-[16rem] truncate font-mono text-2xs text-muted-foreground"
                                title={`#2 ${formatMetricValue(axis.secondary_value, axis.metric_label)} · ${axis.secondary_name}`}
                              >
                                #2 {formatMetricValue(axis.secondary_value, axis.metric_label)} · {cleanLeaderName(axis.secondary_name)}
                              </div>
                            )}
                          </td>

                          <td className="px-2.5 py-2.5 whitespace-nowrap">
                            <div className="font-mono text-xs font-semibold text-foreground">
                              {formatMetricValue(axis.leader_value, axis.metric_label)}
                            </div>
                            <div className="max-w-[10.5rem] truncate text-2xs text-muted-foreground" title={axis.leader_name}>
                              {cleanLeaderName(axis.leader_name)}
                            </div>
                          </td>

                          <td className="px-2.5 py-2.5 text-right font-mono whitespace-nowrap">
                            <span
                              className={`inline-flex min-w-[3.4rem] items-center justify-end rounded-md border px-1.5 py-0.5 text-xs font-bold ${
                                isLeading
                                  ? "border-success/30 bg-success/12 text-success"
                                  : "border-border bg-muted/65 text-muted-foreground"
                              }`}
                            >
                              {isLeading ? `+${gap.toFixed(1)}` : gap.toFixed(1)}
                            </span>
                          </td>

                          <td className="py-2.5 pr-3 pl-2 text-right whitespace-nowrap">
                            <div className="inline-flex items-center justify-end gap-1">
                              {hasNote && !showAllNotes && (
                                <HoverCard>
                                  <HoverCardTrigger asChild>
                                    <button
                                      type="button"
                                      aria-expanded={noteOpen}
                                      aria-label={`Toggle notes for ${title}`}
                                      onClick={() => setExpandedRows((prev) => ({ ...prev, [axis.axis_id]: !prev[axis.axis_id] }))}
                                      className={`inline-flex size-6 items-center justify-center rounded-md border transition-colors ${
                                        noteOpen
                                          ? "border-primary/40 bg-primary/10 text-primary"
                                          : "bg-card text-muted-foreground hover:bg-muted hover:text-foreground"
                                      }`}
                                    >
                                      <IconNotes size={12} />
                                    </button>
                                  </HoverCardTrigger>
                                  <HoverCardContent align="end" className="w-88 space-y-1.5">
                                    <div className="flex items-center justify-between gap-2">
                                      <span className="font-semibold text-foreground">{axis.group} · {title}</span>
                                      <span className="font-mono text-2xs text-muted-foreground">{axis.scope_label}</span>
                                    </div>
                                    <p className="text-2xs leading-relaxed text-muted-foreground">{axis.notes}</p>
                                  </HoverCardContent>
                                </HoverCard>
                              )}
                              {axis.receipt_path ? (
                                <SimpleTooltip content="Replay receipt">
                                  <button
                                    type="button"
                                    aria-label="Replay receipt"
                                    onClick={() => onOpenReplay(`receipt:${axis.receipt_path}`)}
                                    className="inline-flex size-6 items-center justify-center rounded-md border bg-secondary/70 text-foreground transition-colors hover:bg-secondary hover:text-primary"
                                  >
                                    <IconPlayerPlay size={12} />
                                  </button>
                                </SimpleTooltip>
                              ) : (
                                <span className="font-mono text-2xs text-muted-foreground">—</span>
                              )}
                            </div>
                          </td>
                        </tr>

                        {noteOpen && (
                          <tr className={`bg-muted/20 ${!isLastInBucket ? "border-b border-border/70" : ""}`}>
                            <td colSpan={7} className="px-3.5 pt-0 pb-2 text-2xs leading-relaxed text-muted-foreground">
                              <div className="rounded-md border border-dashed border-border/80 bg-muted/35 px-2.5 py-1.5">
                                {axis.notes}
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    )
                  })}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
