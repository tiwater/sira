import { useEffect, useState } from "react"
import { IconAlertTriangle, IconCheck, IconFileText } from "@tabler/icons-react"
import { BlackboardInspector } from "../../blackboard/BlackboardInspector"
import { CodeView } from "../../components/code-view"
import { EmptyState } from "../../components/empty-state"
import { EvidenceBadge } from "../../components/evidence-badge"
import { ItemSwitcher } from "../../components/item-switcher"
import { LoadingState } from "../../components/loading-state"
import { useRead } from "../../lib/api"
import type { BenchmarksOverview, OnlineEpisodeTurn, ReceiptReplayPayload } from "../../lib/v2-types"
import { PersistedJournalTable, type PersistedJournalRow } from "../audit/RecordHelpers"

function normalizeBundleTurns(rawTurns: ReceiptReplayPayload["turns"]): OnlineEpisodeTurn[] {
  return (rawTurns ?? []).map((t, idx) => {
    const numMatch = t.turn_dir.match(/(\d+)/)
    const turnNum = numMatch ? Number(numMatch[1]) : idx
    return {
      turn: turnNum,
      code: t.code,
      is_draft: t.is_draft,
      hardware_approval: t.hardware_approval,
      error: typeof t.meta?.error === "string" ? t.meta.error : null,
      result: t.meta,
      cameras: t.cameras,
    }
  })
}

function isTrialPassed(ep: Record<string, unknown>): boolean {
  if (typeof ep.passed === "boolean") return ep.passed
  if (typeof ep.passed_final === "boolean") return ep.passed_final
  if (typeof ep.official_success === "boolean") return ep.official_success
  if (typeof ep.success === "boolean") return ep.success
  if (typeof ep.task_passed === "boolean") return ep.task_passed
  if (typeof ep.score_100 === "number") return ep.score_100 >= 50
  if (typeof ep.pbw === "number") return ep.pbw > 0
  return false
}

function trialLabel(ep: Record<string, unknown>, idx: number): string {
  const baseName = ep.task_id ?? ep.task ?? ep.case_id ?? ep.episode_id ?? `#${idx + 1}`
  const sub = ep.episode != null ? `#${ep.episode}` : ep.trial != null ? `t${ep.trial}` : ""
  return sub ? `${String(baseName)} (${sub})` : String(baseName)
}

export function EpisodeReplayViewer({
  overview,
  selectedTarget,
  onSelectTarget,
}: {
  overview?: BenchmarksOverview
  selectedTarget: string
  onSelectTarget: (target: string) => void
}) {
  const [selectedTurn, setSelectedTurn] = useState<number | null>(null)
  const [selectedEpisodeIdx, setSelectedEpisodeIdx] = useState(0)
  const [statusFilter, setStatusFilter] = useState<"all" | "pass" | "fail">("all")

  const normalizedSelected = selectedTarget.replace(/^receipt:benchmarks\/receipts\//, "receipt:")
  const options = (overview?.replay_bundles ?? []).map((b) => ({
    value: b.kind === "workspace_episode" ? `episode:${b.path}` : `receipt:${b.path}`,
    label: b.label,
    description: [b.group, b.scope_label, b.evidence_source].filter(Boolean).join(" · "),
  }))

  const effectiveTarget = normalizedSelected || options[0]?.value || ""

  useEffect(() => {
    setSelectedTurn(null)
    setSelectedEpisodeIdx(0)
  }, [effectiveTarget])

  const replayRead = useRead<ReceiptReplayPayload>(
    effectiveTarget ? "benchmarks/replay?" + new URLSearchParams({ target: effectiveTarget }) : null,
    0,
    0,
    undefined,
    { keepPrevious: true }
  )
  const bundle = replayRead?.data

  if (!options.length && !effectiveTarget) {
    return (
      <EmptyState
        message="No offline episodes or benchmark receipt bundles found."
        hint="Run an Online Episode in Operations or place evaluation receipts under benchmarks/receipts/ to replay without a simulator."
      />
    )
  }

  const rawEpisodes = bundle?.episodes ?? []
  const filteredEpisodes = rawEpisodes.filter((ep) => {
    const passed = isTrialPassed(ep)
    if (statusFilter === "pass") return passed
    if (statusFilter === "fail") return !passed
    return true
  })
  const activeReceiptEp = filteredEpisodes[selectedEpisodeIdx] ?? filteredEpisodes[0] ?? null

  return (
    <section aria-label="Offline receipt and episode replay" className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-card p-2.5">
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
          <span className="font-medium text-foreground">Offline Replay Target ({options.length}):</span>
          <ItemSwitcher
            label="Replay bundle"
            value={effectiveTarget}
            onValueChange={onSelectTarget}
            className="h-7 min-w-64 flex-1 font-mono text-xs"
            options={
              options.some((o) => o.value === effectiveTarget) || !effectiveTarget
                ? options
                : [{ value: effectiveTarget, label: effectiveTarget }, ...options]
            }
          />
        </div>
        <div className="flex items-center gap-1.5">
          <span className="rounded border bg-muted/60 px-1.5 py-0.5 font-mono text-2xs text-muted-foreground">
            0-Simulator Offline Replay
          </span>
          {bundle?.evidence_source && <EvidenceBadge source={bundle.evidence_source} compact />}
        </div>
      </div>

      {replayRead?.error && (
        <p role="alert" className="notice notice-error">
          {replayRead.error}
        </p>
      )}
      {!bundle && !replayRead?.error && <LoadingState label="Loading receipt replay bundle" />}

      {bundle?.kind === "episode_bundle" && (
        <div className="space-y-3">
          <BlackboardInspector
            blackboard={bundle.blackboard ?? null}
            turns={normalizeBundleTurns(bundle.turns)}
            selectedTurn={selectedTurn}
            onSelectTurn={setSelectedTurn}
            episodeId={bundle.bundle_id ?? null}
          />
          {Boolean(bundle.journal_entries?.length) && (
            <details className="rounded-lg border bg-card px-3 py-2" open>
              <summary className="cursor-pointer font-medium text-foreground">
                Episode SQLite WAL Intent Journal ({bundle.journal_entries?.length ?? 0})
              </summary>
              <div className="mt-2">
                <PersistedJournalTable rows={(bundle.journal_entries ?? []) as unknown as PersistedJournalRow[]} />
              </div>
            </details>
          )}
          {bundle.summary && (
            <details className="rounded-lg border bg-card px-3 py-2">
              <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
                Episode Summary Receipt JSON
              </summary>
              <CodeView code={JSON.stringify(bundle.summary, null, 2)} lang="json" className="mt-2 max-h-72" />
            </details>
          )}
        </div>
      )}

      {bundle?.kind === "leaderboard_receipt" && (
        <div className="space-y-3">
          {rawEpisodes.length > 0 && (
            <div className="space-y-2 rounded-lg border bg-card p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-foreground">
                  Per-Task / Per-Trial Breakdown ({filteredEpisodes.length} / {rawEpisodes.length})
                </span>
                <div className="flex gap-1" role="group" aria-label="Trial outcome filter">
                  {(["all", "pass", "fail"] as const).map((f) => (
                    <button
                      key={f}
                      type="button"
                      aria-pressed={statusFilter === f}
                      onClick={() => {
                        setStatusFilter(f)
                        setSelectedEpisodeIdx(0)
                      }}
                      className={`rounded px-2 py-0.5 font-mono text-2xs capitalize ${
                        statusFilter === f
                          ? "bg-primary font-medium text-primary-foreground"
                          : "bg-muted text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      {f}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex max-h-32 flex-wrap gap-1 overflow-y-auto">
                {filteredEpisodes.map((ep, idx) => {
                  const passed = isTrialPassed(ep)
                  const label = trialLabel(ep, idx)
                  const active = idx === selectedEpisodeIdx
                  return (
                    <button
                      key={`${label}-${idx}`}
                      type="button"
                      onClick={() => setSelectedEpisodeIdx(idx)}
                      className={`inline-flex items-center gap-1 rounded border px-2 py-1 font-mono text-2xs ${
                        active
                          ? "border-primary bg-primary/15 font-semibold text-foreground"
                          : passed
                            ? "border-success/35 bg-success/10 text-foreground"
                            : "border-destructive/35 bg-destructive/10 text-destructive"
                      }`}
                    >
                      {passed ? <IconCheck size={11} className="text-success" /> : <IconAlertTriangle size={11} />}
                      <span className="max-w-52 truncate">{label}</span>
                    </button>
                  )
                })}
              </div>

              {activeReceiptEp && (
                <CodeView code={JSON.stringify(activeReceiptEp, null, 2)} lang="json" className="max-h-72" />
              )}
            </div>
          )}

          {bundle.notes_markdown && (
            <details className="rounded-lg border bg-card px-3 py-2" open>
              <summary className="flex cursor-pointer items-center gap-1.5 font-medium text-foreground">
                <IconFileText size={13} className="text-muted-foreground" />
                <span>Forensic Evaluation Notes</span>
              </summary>
              <pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap rounded bg-muted/50 p-2.5 font-mono text-2xs text-foreground">
                {bundle.notes_markdown}
              </pre>
            </details>
          )}

          {bundle.summary && (
            <details className="rounded-lg border bg-card px-3 py-2" open={rawEpisodes.length === 0 && !bundle.notes_markdown}>
              <summary className="cursor-pointer font-semibold text-foreground">
                Raw Suite Summary Receipt JSON ({bundle.path || effectiveTarget})
              </summary>
              <CodeView code={JSON.stringify(bundle.summary, null, 2)} lang="json" className="mt-2 max-h-80" />
            </details>
          )}
        </div>
      )}
    </section>
  )
}
