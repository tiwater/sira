import {
  IconAlertTriangle,
  IconCheck,
  IconClock,
  IconCompass,
  IconFlame,
  IconListCheck,
  IconVariable,
} from "@tabler/icons-react"
import { CodeView } from "../components/code-view"
import { EmptyState } from "../components/empty-state"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../components/ui/hover-card"
import { SimpleTooltip } from "../components/ui/tooltip"
import type {
  CompletionReadiness,
  EpisodeBlackboardData,
  OnlineEpisodeTurn,
} from "../lib/v2-types"

export interface BlackboardInspectorProps {
  blackboard?: EpisodeBlackboardData | null
  completionReadiness?: CompletionReadiness | null
  turns: OnlineEpisodeTurn[]
  selectedTurn: number | null
  onSelectTurn: (turnIndex: number | null) => void
  episodeId?: string | null
  mediaPrefix?: string
}

export function BlackboardInspector({
  blackboard,
  completionReadiness,
  turns,
  selectedTurn,
  onSelectTurn,
  episodeId,
  mediaPrefix = "/sira/api/ops/episode_media",
}: BlackboardInspectorProps) {
  const activeTurn =
    (selectedTurn !== null ? turns.find((t) => t.turn === selectedTurn) : undefined) ?? turns.at(-1) ?? null
  const subgoals = blackboard?.subgoals ?? []
  const visited = blackboard?.stations ?? []
  const hotspots = blackboard?.failed_hotspots ?? []
  const workingVars = Object.entries(blackboard?.vars ?? {})

  if ((!blackboard || (!subgoals.length && !visited.length && !hotspots.length && !workingVars.length)) && turns.length === 0) {
    return <EmptyState compact message="No episode turns recorded yet." />
  }

  return (
    <section aria-label="Episode blackboard inspector" className="space-y-2.5 text-xs">
      {/* 1. Turn Scrubber with HoverCard Preview */}
      {turns.length > 0 && (
        <div className="space-y-1.5 rounded-lg border bg-card p-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-foreground">Turns ({turns.length})</span>
            {selectedTurn !== null && (
              <button
                type="button"
                className="font-mono text-2xs text-primary hover:underline"
                onClick={() => onSelectTurn(null)}
              >
                Latest
              </button>
            )}
          </div>
          <div className="flex flex-wrap gap-1" role="listbox" aria-label="Episode turns">
            {turns.map((turn) => {
              const isSelected = activeTurn?.turn === turn.turn
              const failed = Boolean(turn.error) || Boolean(turn.pending_unknown)
              const resultObj =
                turn.result && typeof turn.result === "object" ? (turn.result as Record<string, unknown>) : null
              const done = Boolean(resultObj?.done)
              const previewLines = (turn.code || "").trim().split("\n").slice(0, 3).join("\n")

              return (
                <HoverCard key={turn.turn}>
                  <HoverCardTrigger asChild>
                    <button
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      onClick={() => onSelectTurn(turn.turn)}
                      className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 font-mono text-2xs tabular-nums transition-colors ${
                        isSelected
                          ? "border-primary bg-primary/15 font-semibold text-foreground ring-1 ring-primary/50"
                          : failed
                            ? "border-destructive/40 bg-destructive/10 text-destructive hover:bg-destructive/15"
                            : done
                              ? "border-success/45 bg-success/10 text-foreground hover:bg-success/15"
                              : "border-border bg-muted/40 text-muted-foreground hover:bg-muted hover:text-foreground"
                      }`}
                    >
                      <span>T{turn.turn}</span>
                      {done ? (
                        <IconCheck size={11} className="text-success" aria-hidden />
                      ) : failed ? (
                        <IconAlertTriangle size={11} className="text-destructive" aria-hidden />
                      ) : (
                        <IconClock size={11} aria-hidden />
                      )}
                    </button>
                  </HoverCardTrigger>
                  <HoverCardContent align="start" className="w-80 space-y-1.5">
                    <div className="flex items-center justify-between font-mono text-2xs">
                      <span className="font-semibold text-foreground">Turn {turn.turn}</span>
                      <span className="text-muted-foreground">
                        {done ? "Completed" : failed ? "Failed" : "Executed"} · {turn.trace?.length ?? 0} calls
                      </span>
                    </div>
                    {turn.error && <p className="rounded bg-destructive/10 px-1.5 py-1 font-mono text-2xs text-destructive">{turn.error}</p>}
                    {previewLines && (
                      <pre className="overflow-hidden rounded bg-muted/60 p-1.5 font-mono text-[10.5px] text-muted-foreground">
                        {previewLines}
                      </pre>
                    )}
                  </HoverCardContent>
                </HoverCard>
              )
            })}
          </div>
        </div>
      )}

      {/* 2. Subgoal Ledger & Spatial Working Memory */}
      <div className="grid gap-2.5 lg:grid-cols-2">
        <div className="space-y-1.5 rounded-lg border bg-card p-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold text-foreground">
              <IconListCheck size={14} className="text-primary" aria-hidden />
              Subgoals ({subgoals.length})
            </span>
            {completionReadiness && (
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${
                  completionReadiness.ready_to_finish
                    ? "bg-success/15 text-success"
                    : "bg-secondary text-secondary-foreground"
                }`}
              >
                {completionReadiness.verified_count}/{completionReadiness.declared_count}
              </span>
            )}
          </div>
          {subgoals.length === 0 ? (
            <p className="text-2xs text-muted-foreground">None declared.</p>
          ) : (
            <ul className="space-y-1">
              {subgoals.map((sg) => {
                const hasDetails = Boolean(sg.description || sg.proof_summary || sg.failure_reason)
                const row = (
                  <li key={sg.subgoal_id} className="flex flex-wrap items-center justify-between gap-1.5 rounded-md border bg-muted/30 px-2 py-1.5">
                    <span className="font-mono font-medium text-foreground">{sg.subgoal_id}</span>
                    <div className="flex items-center gap-1.5 font-mono text-2xs">
                      {sg.proof_cursor && (
                        <span className="text-muted-foreground">
                          proof ep {sg.proof_cursor.epoch ?? "—"}·rev {sg.proof_cursor.revision ?? "—"}
                        </span>
                      )}
                      <span
                        className={`rounded px-1.5 py-0.5 ${
                          sg.status === "verified" || sg.status === "completed"
                            ? "bg-success/15 text-success"
                            : sg.status === "failed"
                              ? "bg-destructive/15 text-destructive"
                              : "bg-secondary text-secondary-foreground"
                        }`}
                      >
                        {sg.status}
                      </span>
                    </div>
                  </li>
                )
                if (!hasDetails) return row
                return (
                  <HoverCard key={sg.subgoal_id}>
                    <HoverCardTrigger asChild>{row}</HoverCardTrigger>
                    <HoverCardContent align="start" className="w-72 space-y-1">
                      <div className="font-mono text-2xs font-semibold text-foreground">{sg.subgoal_id}</div>
                      {sg.description && <p className="text-2xs text-muted-foreground">{sg.description}</p>}
                      {(sg.proof_summary || sg.failure_reason) && (
                        <p className="rounded bg-muted/60 px-2 py-1 font-mono text-2xs text-foreground">
                          {sg.proof_summary || sg.failure_reason}
                        </p>
                      )}
                    </HoverCardContent>
                  </HoverCard>
                )
              })}
            </ul>
          )}
        </div>

        <div className="space-y-2 rounded-lg border bg-card p-2.5">
          <div className="space-y-1">
            <span className="inline-flex items-center gap-1.5 font-semibold text-foreground">
              <IconCompass size={14} className="text-info" aria-hidden />
              Stations ({visited.length})
            </span>
            {visited.length === 0 ? (
              <p className="text-2xs text-muted-foreground">None visited.</p>
            ) : (
              <div className="flex flex-wrap gap-1">
                {visited.map((st, idx) => (
                  <SimpleTooltip key={`${st.station_id}-${idx}`} content={`Visited ${st.visit_count}× · Last on T${st.last_turn}`}>
                    <span className="tag font-mono">
                      {st.station_id} · {st.visit_count}×
                    </span>
                  </SimpleTooltip>
                ))}
              </div>
            )}
          </div>

          <div className="space-y-1 border-t pt-1.5">
            <span className="inline-flex items-center gap-1.5 font-semibold text-foreground">
              <IconFlame size={14} className="text-warning" aria-hidden />
              Hotspots ({hotspots.length})
            </span>
            {hotspots.length === 0 ? (
              <p className="text-2xs text-muted-foreground">None recorded.</p>
            ) : (
              <div className="flex flex-wrap gap-1">
                {hotspots.map((hs, idx) => (
                  <HoverCard key={hs.hotspot_id || `hs-${idx}`}>
                    <HoverCardTrigger asChild>
                      <span className="cursor-default rounded bg-warning/15 px-2 py-0.5 font-mono text-2xs text-foreground">
                        {hs.action || "action"} · {hs.fail_count ?? 1}×
                      </span>
                    </HoverCardTrigger>
                    <HoverCardContent align="start" className="w-64 space-y-1 font-mono text-2xs">
                      <div className="font-semibold text-foreground">{hs.action || "hotspot"}</div>
                      <div className="text-muted-foreground">
                        xyz: [{(hs.center_xyz_m ?? []).map((v) => Number(v).toFixed(3)).join(", ")}] m
                      </div>
                      {hs.last_reason && <div className="text-warning">{hs.last_reason}</div>}
                    </HoverCardContent>
                  </HoverCard>
                ))}
              </div>
            )}
          </div>

          {workingVars.length > 0 && (
            <div className="space-y-1 border-t pt-1.5">
              <span className="inline-flex items-center gap-1.5 font-semibold text-foreground">
                <IconVariable size={14} className="text-muted-foreground" aria-hidden />
                Vars ({workingVars.length})
              </span>
              <div className="flex flex-wrap gap-1 font-mono text-2xs">
                {workingVars.slice(0, 12).map(([key, val]) => {
                  const fullJson = JSON.stringify(val, null, 2)
                  const compactVal = JSON.stringify(val)
                  return (
                    <HoverCard key={key}>
                      <HoverCardTrigger asChild>
                        <span className="tag cursor-default font-mono">
                          {key}={compactVal.length > 18 ? `${compactVal.slice(0, 18)}…` : compactVal}
                        </span>
                      </HoverCardTrigger>
                      <HoverCardContent align="start" className="w-72 space-y-1">
                        <div className="font-mono text-2xs font-semibold text-foreground">{key}</div>
                        <pre className="max-h-40 overflow-auto rounded bg-muted/60 p-1.5 font-mono text-[10.5px] text-foreground">
                          {fullJson}
                        </pre>
                      </HoverCardContent>
                    </HoverCard>
                  )
                })}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 3. Selected Turn Policy Draft & Camera Evidence */}
      {activeTurn && (
        <div className="space-y-2 rounded-lg border bg-card p-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-mono font-semibold text-foreground">T{activeTurn.turn}</span>
              <SimpleTooltip content="Model output is a syntax draft; physical safety is enforced by Plane 3 host capability contracts.">
                <span className="rounded border border-warning/40 bg-warning/15 px-1.5 py-0.5 font-mono text-2xs font-medium text-foreground">
                  Draft — Not Hardware Approval
                </span>
              </SimpleTooltip>
            </div>
            <span className="font-mono text-2xs text-muted-foreground tabular-nums">
              {activeTurn.trace?.length ?? 0} calls
            </span>
          </div>

          {activeTurn.error && (
            <p role="alert" className="rounded bg-destructive/10 px-2 py-1 font-mono text-2xs text-destructive">
              {activeTurn.error}
            </p>
          )}

          {episodeId && Boolean(activeTurn.cameras?.length) && (
            <div className="flex gap-2 overflow-x-auto pb-1">
              {activeTurn.cameras!.map((fname) => {
                const turnFolder = `turn_${String(activeTurn.turn).padStart(2, "0")}`
                return (
                  <img
                    key={fname}
                    src={`${mediaPrefix}/${encodeURIComponent(episodeId)}/${turnFolder}/${encodeURIComponent(fname)}`}
                    alt={`Turn ${activeTurn.turn} ${fname}`}
                    className="h-24 w-auto rounded border object-cover"
                    loading="lazy"
                  />
                )
              })}
            </div>
          )}

          {activeTurn.code ? (
            <CodeView code={activeTurn.code} lang="python" className="max-h-56" />
          ) : (
            <p className="text-2xs text-muted-foreground">No draft recorded.</p>
          )}
        </div>
      )}
    </section>
  )
}
