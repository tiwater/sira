import { useEffect, useRef } from "react"
import { IconAlertTriangle, IconCheck, IconClock } from "@tabler/icons-react"
import type { ActiveMcpRun, Evolution, EvolutionLlmCall, InFlightCall, LiveStepEntry, PipelineStage, ProbeAction } from "../lib/api"
import { CodeView } from "./code-view"
import { describeAction } from "./exploration"

function formatCompactArgs(args?: Record<string, unknown>): string {
  if (!args) return ""
  const parts: string[] = []
  for (const [key, val] of Object.entries(args)) {
    if (key === "command_id" || key === "assessment_id" || val === undefined || val === null) continue
    if (typeof val === "number") {
      parts.push(`${key}=${Number.isInteger(val) ? val : val.toFixed(3)}`)
    } else if (typeof val === "boolean") {
      parts.push(`${key}=${val}`)
    } else if (typeof val === "string" && val.length <= 28) {
      parts.push(`${key}="${val}"`)
    } else if (Array.isArray(val) && val.length <= 4 && val.every((v) => typeof v === "number")) {
      parts.push(`${key}=[${val.map((v) => (Number.isInteger(v) ? v : (v as number).toFixed(3))).join(", ")}]`)
    }
    if (parts.length >= 4) break
  }
  return parts.join(", ")
}

function formatDurationMs(ms?: number | null): string {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return ""
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)}s`
  return `${Math.max(1, Math.round(ms))} ms`
}

function humanOriginLabel(origin?: string): string {
  if (!origin) return "Model synthesis"
  if (origin.startsWith("explore_probe_r")) {
    const round = origin.replace("explore_probe_r", "")
    return `Draft diagnostic probe · Round ${round}`
  }
  if (origin.includes("ast_fix")) return "Fix AST sandbox preflight violation"
  if (origin === "llm_compile") return "Compile Python policy from exploration findings"
  if (origin === "llm_repair") return "Repair Python policy from failure attribution"
  if (origin === "speed_optimize") return "Optimize policy latency (Pareto refinement)"
  return origin.replaceAll("_", " ")
}

function extractDraftCode(text?: string): string {
  const trimmed = (text || "").trim()
  if (!trimmed) return ""
  const fenced = trimmed.match(/```(?:python)?\s*\n([\s\S]*?)(?:```|$)/i)
  if (fenced && fenced[1] !== undefined) return fenced[1].trimEnd()
  return trimmed
}

function PipelineStrip({ stages }: { stages: PipelineStage[] }) {
  if (!stages.length) return null
  return (
    <ol className="grid grid-cols-2 gap-1.5 sm:grid-cols-4" aria-label="Pipeline stage progress">
      {stages.map((stage) => {
        const active = stage.status === "active"
        const done = stage.status === "done"
        const failed = stage.status === "failed"
        return (
          <li
            key={stage.id}
            className={`min-w-0 rounded-md border px-2.5 py-1.5 text-xs transition-colors ${
              active
                ? "border-info/50 bg-info/10 text-foreground"
                : done
                  ? "border-success/35 bg-success/5 text-foreground"
                  : failed
                    ? "border-destructive/40 bg-destructive/10 text-foreground"
                    : "border-border/70 bg-muted/30 text-muted-foreground"
            }`}
          >
            <div className="flex items-center gap-1.5 font-medium">
              {active ? (
                <span className="status-dot shrink-0" data-busy="true" data-online="true" aria-hidden />
              ) : done ? (
                <IconCheck size={12} className="shrink-0 text-success" aria-hidden />
              ) : failed ? (
                <IconAlertTriangle size={12} className="shrink-0 text-destructive" aria-hidden />
              ) : (
                <span className="size-1.5 shrink-0 rounded-full bg-muted-foreground/40" aria-hidden />
              )}
              <span className="truncate">{stage.label}</span>
            </div>
            {stage.detail && (
              <p className="mt-0.5 truncate font-mono text-2xs text-muted-foreground" title={stage.detail}>
                {stage.detail}
              </p>
            )}
          </li>
        )
      })}
    </ol>
  )
}

export function InFlightActionBanner({ call }: { call: InFlightCall }) {
  const { title } = describeAction({
    step: call.step,
    action: call.action,
    arguments: call.arguments,
    state: "in_flight",
  })
  const argSummary = formatCompactArgs(call.arguments)
  const elapsedSec = typeof call.elapsed_ms === "number" ? (call.elapsed_ms / 1000).toFixed(1) : null
  return (
    <div
      role="status"
      className="flex flex-wrap items-start justify-between gap-2 rounded-md border border-info/45 bg-info/10 px-2.5 py-2 text-xs"
    >
      <div className="min-w-0 flex-1 space-y-0.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="status-dot shrink-0" data-busy="true" data-online="true" aria-hidden />
          <span className="font-mono text-2xs font-semibold uppercase tracking-wide text-foreground">
            Step #{call.step} in flight
          </span>
          {call.non_idempotent ? (
            <span className="rounded bg-warning/20 px-1.5 py-0.5 font-mono text-2xs font-medium text-foreground">
              WAL INTENT
            </span>
          ) : call.read_only ? (
            <span className="rounded bg-secondary px-1.5 py-0.5 font-mono text-2xs text-secondary-foreground">
              read-only
            </span>
          ) : null}
        </div>
        <p className="break-words font-medium text-foreground">{title}</p>
        <p className="break-all font-mono text-2xs text-muted-foreground">
          {call.action}({argSummary})
        </p>
      </div>
      {elapsedSec && (
        <span className="inline-flex shrink-0 items-center gap-1 font-mono text-2xs text-foreground tabular-nums">
          <IconClock size={12} aria-hidden />
          {elapsedSec}s
        </span>
      )}
    </div>
  )
}

function badgeTone(badge?: string, status?: string): string {
  if (status === "failed") return "bg-destructive/15 text-destructive ring-1 ring-destructive/30"
  if (status === "warning" || badge === "WAL") return "bg-warning/15 text-foreground ring-1 ring-warning/35"
  if (badge === "LLM" || status === "running") return "bg-info/15 text-foreground ring-1 ring-info/30"
  if (badge === "VERIFY" || badge === "GIT") return "bg-success/15 text-foreground ring-1 ring-success/30"
  return "bg-secondary text-secondary-foreground"
}

function LiveStepStream({
  steps,
  pendingLlm,
}: {
  steps: LiveStepEntry[]
  pendingLlm?: EvolutionLlmCall | null
}) {
  const containerRef = useRef<HTMLOListElement>(null)
  const stickToBottom = useRef(true)

  useEffect(() => {
    const el = containerRef.current
    if (el && stickToBottom.current) {
      el.scrollTop = el.scrollHeight
    }
  }, [steps.length, steps.at(-1)?.status, steps.at(-1)?.detail])

  const draftCode = extractDraftCode(pendingLlm?.draft_preview)
  const reasoning = (pendingLlm?.reasoning_preview || "").trim()

  return (
    <div className="space-y-2">
      <ol
        ref={containerRef}
        aria-label="Live step stream"
        onScroll={(e) => {
          const el = e.currentTarget
          stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 36
        }}
        className="max-h-72 divide-y overflow-y-auto rounded-md border bg-background/80 px-2.5"
      >
        {steps.map((step) => {
          const running = step.status === "running"
          const failed = step.status === "failed"
          const warn = step.status === "warning"
          const dur = running ? formatDurationMs(step.elapsed_ms) : formatDurationMs(step.duration_ms)
          const isActiveLlm = running && step.kind === "llm_call" && Boolean(pendingLlm)
          return (
            <li
              key={step.seq}
              className={`py-1.5 text-xs ${running ? "bg-info/5 -mx-2.5 px-2.5" : ""}`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex min-w-0 items-start gap-2">
                  <span className="mt-0.5 flex w-4 shrink-0 justify-center">
                    {running ? (
                      <span className="status-dot" data-busy="true" data-online="true" aria-hidden />
                    ) : failed || warn ? (
                      <IconAlertTriangle
                        size={13}
                        className={failed ? "text-destructive" : "text-warning"}
                        aria-hidden
                      />
                    ) : (
                      <IconCheck size={13} className="text-success" aria-hidden />
                    )}
                  </span>
                  <span
                    className={`mt-0.5 shrink-0 rounded px-1.5 py-0.2 font-mono text-2xs font-medium ${badgeTone(
                      step.badge,
                      step.status
                    )}`}
                  >
                    {step.badge || step.kind}
                  </span>
                  <div className="min-w-0 space-y-0.5 break-words">
                    <p className={running ? "font-medium text-foreground" : "text-foreground"}>
                      <span className="mr-1.5 font-mono text-2xs text-muted-foreground">#{step.seq}</span>
                      {step.title}
                    </p>
                    {step.detail && (
                      <p className="break-words font-mono text-2xs text-muted-foreground">{step.detail}</p>
                    )}
                    {isActiveLlm && (reasoning || draftCode) && (
                      <details className="pt-0.5 text-2xs text-muted-foreground">
                        <summary className="cursor-pointer hover:text-foreground">
                          Inspect live model draft{draftCode ? ` (${draftCode.split("\n").length} lines)` : ""}
                        </summary>
                        <div className="mt-1 space-y-1">
                          {reasoning && (
                            <p className="whitespace-pre-wrap wrap-anywhere rounded bg-muted/60 p-1.5 font-sans text-xs text-foreground">
                              {reasoning}
                            </p>
                          )}
                          {draftCode && <CodeView code={draftCode} lang="python" className="max-h-44 overflow-y-auto" />}
                        </div>
                      </details>
                    )}
                  </div>
                </div>
                {dur && (
                  <span className="shrink-0 font-mono text-2xs text-muted-foreground tabular-nums">{dur}</span>
                )}
              </div>
            </li>
          )
        })}
      </ol>
    </div>
  )
}

function FallbackLiveCards({
  pendingLlm,
  activeMcp,
}: {
  pendingLlm?: EvolutionLlmCall | null
  activeMcp?: ActiveMcpRun | null
}) {
  const draftCode = extractDraftCode(pendingLlm?.draft_preview)
  const reasoning = (pendingLlm?.reasoning_preview || "").trim()
  return (
    <div className="space-y-2">
      {pendingLlm && (
        <div className="space-y-1.5 rounded-md border border-info/35 bg-background/80 p-2.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-foreground">{humanOriginLabel(pendingLlm.origin)}</span>
            <span className="font-mono text-2xs text-muted-foreground tabular-nums">
              {pendingLlm.model || ""}
              {typeof pendingLlm.elapsed_s === "number" ? ` · ${pendingLlm.elapsed_s.toFixed(1)}s` : ""}
            </span>
          </div>
          {reasoning && <p className="text-2xs text-muted-foreground">{reasoning}</p>}
          {draftCode && (
            <details className="text-2xs text-muted-foreground">
              <summary className="cursor-pointer hover:text-foreground">Preview Python draft</summary>
              <CodeView code={draftCode} lang="python" className="mt-1 max-h-44 overflow-y-auto" />
            </details>
          )}
        </div>
      )}
      {activeMcp && (
        <div className="space-y-2 rounded-md border bg-background/80 p-2.5 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-foreground">{activeMcp.label}</span>
            <span className="font-mono text-2xs text-muted-foreground tabular-nums">{activeMcp.call_count} calls</span>
          </div>
          {activeMcp.in_flight && <InFlightActionBanner call={activeMcp.in_flight} />}
          {activeMcp.actions.map((act: ProbeAction, idx: number) => {
            const { title, outcome } = describeAction(act)
            return (
              <div key={`${act.step ?? idx}-${act.action}`} className="flex items-baseline justify-between gap-2 border-t pt-1.5">
                <span className="min-w-0 break-words">
                  <span className="font-mono text-2xs text-muted-foreground">#{act.step ?? idx + 1}</span> {title}
                  {outcome ? ` · ${outcome}` : ""}
                </span>
                <span className="shrink-0 font-mono text-2xs text-muted-foreground">{act.state}</span>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export function LiveRunMonitor({ evo, elapsedSec: elapsedProp }: { evo: Evolution; elapsedSec?: number }) {
  const elapsedSec = elapsedProp ?? Math.round(evo.active_mcp_run?.elapsed_s ?? evo.pending_llm_call?.elapsed_s ?? 0)
  const stages = evo.live_pipeline ?? []
  const steps = evo.live_steps ?? []
  const pendingLlm = evo.pending_llm_call ?? null
  const activeMcp = evo.active_mcp_run ?? null
  const hasHistory =
    steps.length > 0 ||
    (evo.exploration_findings?.length ?? 0) > 0 ||
    evo.iterations.length > 0 ||
    (evo.executed_runs?.length ?? 0) > 0

  if (!evo.busy && !hasHistory) return null

  const runningCount = steps.filter((s) => s.status === "running").length

  return (
    <section
      aria-label="Live step monitor"
      className={`shrink-0 space-y-2.5 rounded-lg border p-3 ${
        evo.busy ? "border-info/40 bg-card shadow-xs" : "bg-card"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <span
            className="status-dot shrink-0"
            data-busy={evo.busy}
            data-online={evo.busy || hasHistory}
            aria-hidden
          />
          <h2 className="truncate text-xs font-semibold text-foreground">
            {evo.busy ? "Live step-by-step execution" : "Completed step timeline"}
          </h2>
        </div>
        <span className="shrink-0 font-mono text-2xs text-muted-foreground tabular-nums">
          {evo.busy
            ? `${steps.length} step${steps.length === 1 ? "" : "s"}${runningCount ? " · 1 active" : ""} · ${elapsedSec}s`
            : `${steps.length || evo.executed_runs?.length || 0} steps recorded`}
        </span>
      </div>

      <PipelineStrip stages={stages} />

      {evo.busy && activeMcp?.in_flight && steps.length > 0 && <InFlightActionBanner call={activeMcp.in_flight} />}

      {steps.length > 0 ? (
        <LiveStepStream steps={steps} pendingLlm={pendingLlm} />
      ) : pendingLlm || activeMcp ? (
        <FallbackLiveCards pendingLlm={pendingLlm} activeMcp={activeMcp} />
      ) : evo.busy && evo.busy_detail ? (
        <p className="rounded bg-muted/50 px-2.5 py-1.5 font-mono text-2xs text-foreground">
          {evo.busy_detail}
        </p>
      ) : null}
    </section>
  )
}
