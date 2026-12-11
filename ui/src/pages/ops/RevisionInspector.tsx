import { useEffect, useRef, useState } from "react"
import { Link, useLocation, useSearchParams } from "react-router"
import { IconCheck, IconCopy, IconSparkles } from "@tabler/icons-react"
import { CodeView } from "../../components/code-view"
import { EmptyState } from "../../components/empty-state"
import { ItemSwitcher } from "../../components/item-switcher"
import { Button } from "../../components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../../components/ui/tabs"
import {
  invalidateReadCache,
  request,
  useRead,
  type Evolution,
  type ExecutionHitlState,
  type HitlCorrectionRecord,
} from "../../lib/api"
import { useWorkspace } from "../../workspace"
import { PolicyEditor, StructuredVerification, verdict } from "./RevisionVerificationPanel"

export function RevisionEvidence({ evo, hostReserved }: { evo: Evolution; hostReserved: boolean }) {
  const { pending, command, trainingLogs } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const [copiedTrace, setCopiedTrace] = useState(false)
  const selected =
    evo.iterations.find((item) => String(item.iter_index) === params.get("revision")) ??
    evo.iterations[evo.active_iter_index] ??
    evo.iterations.at(-1)
  const { hash } = useLocation()
  const section = useRef<HTMLDivElement>(null)
  const hasRevision = Boolean(selected)
  useEffect(() => {
    if (hash === "#policy-revisions" && hasRevision) {
      section.current?.scrollIntoView({ block: "start" })
      section.current?.focus({ preventScroll: true })
    }
  }, [hash, hasRevision])
  if (!selected) return null
  const baseline = selected.revision_baseline
  const baselineRevision =
    baseline &&
    evo.iterations.find((item) => item.iter_index === baseline.iter_index && item.source_sha256 === baseline.source_sha256)
  const active = evo.iterations[evo.active_iter_index]?.iter_index === selected.iter_index
  const disabled = pending || evo.busy
  const attr = selected.attribution as { layer?: string; code?: string } | undefined
  const matchedCallId =
    selected.llm_meta?.call_id ?? evo.llm_calls?.find((c) => c.iter_index === selected.iter_index)?.call_id
  const matchedRun = evo.executed_runs
    ?.filter((r) => r.iter_index === selected.iter_index && (!r.source_sha256 || r.source_sha256 === selected.source_sha256))
    .at(-1)

  const execution = selected.execution
  const gate = [selected.seed_verification, evo.step_value_summary.last_multiseed].find(
    (report) =>
      report &&
      report.task_id === evo.task_id &&
      report.iter_index === selected.iter_index &&
      selected.source_sha256 &&
      report.source_sha256 === selected.source_sha256
  )
  const promotion = gate?.promotion ?? selected.promotion
  const skillDecision =
    promotion?.stage === "verified_main"
      ? "Adopted into the skill library"
      : promotion?.stage === "candidate"
        ? "Candidate in the skill library"
        : promotion?.stage?.replaceAll("_", " ") || "No decision recorded"
  const cause = baseline?.attribution
  const next = !active
    ? "Set this revision active to run checks."
    : !execution
      ? "Open Python and choose Execute policy to collect task evidence."
      : !execution.task_passed
        ? "Inspect the verifier and failure detail before revising."
        : !gate
          ? "Choose Verify 3 seeds to check this revision across layouts."
          : gate.passed_seeds.length < gate.seeds.length
            ? "Inspect the failing seeds before refining."
            : "Review the skill decision before starting another revision."

  async function copyDebugBundle() {
    const bundle = {
      task_id: evo.task_id,
      evidence_source: selected!.execution?.evidence_source ?? null,
      kb_branch: evo.kb_branch ?? null,
      iter_index: selected!.iter_index,
      origin: selected!.origin,
      source_sha256: selected!.source_sha256 ?? null,
      llm_call_id: matchedCallId ?? null,
      ast_check: selected!.ast_check ?? null,
      attribution: selected!.attribution ?? null,
      execution: selected!.execution ?? null,
      journal_entries: selected!.journal_entries ?? [],
      recent_session_events: trainingLogs.slice(-25),
    }
    try {
      await navigator.clipboard.writeText(JSON.stringify(bundle, null, 2))
      setCopiedTrace(true)
      setTimeout(() => setCopiedTrace(false), 1500)
    } catch {}
  }

  return (
    <div ref={section} id="policy-revisions" tabIndex={-1} className="space-y-2">
      <Tabs defaultValue="comparison" className="space-y-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <ItemSwitcher
            value={String(selected.iter_index)}
            onValueChange={(value) => setParams({ revision: value })}
            label="Revision"
            className="h-7 w-fit min-w-36 font-mono text-xs"
            options={evo.iterations.map((item) => ({
              value: String(item.iter_index),
              label: `Rev ${item.iter_index} · ${item.origin}`,
            }))}
          />
          {attr?.layer && attr.layer !== "none" && (
            <span className="tag font-mono">
              {attr.layer}
              {attr.code ? ` · ${attr.code}` : ""}
            </span>
          )}

          <div className="ml-auto flex flex-wrap items-center gap-1">
            {active ? (
              <>
                <Button
                  size="xs"
                  variant={execution?.task_passed && !gate ? "default" : "outline"}
                  disabled={disabled || hostReserved}
                  onClick={() =>
                    command("evolve/verify_seeds", {
                      task_id: evo.task_id,
                      seeds: [0, 1, 2],
                      iter_index: selected.iter_index,
                      source_sha256: selected.source_sha256,
                    })
                  }
                >
                  Verify 3 seeds
                </Button>
                <Button
                  size="xs"
                  variant="outline"
                  disabled={disabled || hostReserved || !selected.execution?.task_passed}
                  onClick={() => command("evolve/optimize_speed", {})}
                >
                  Optimize
                </Button>
              </>
            ) : (
              <Button
                size="xs"
                variant="outline"
                disabled={disabled}
                onClick={() => command("evolve/select", { iter_index: selected.iter_index })}
              >
                Set active
              </Button>
            )}
          </div>
        </div>

        <TabsList className="h-auto flex-wrap">
          <TabsTrigger value="comparison" className="text-xs">
            Overview
          </TabsTrigger>
          <TabsTrigger value="policy" className="text-xs">
            Python
          </TabsTrigger>
          <TabsTrigger value="diff" className="text-xs">
            Diff
          </TabsTrigger>
          <TabsTrigger value="subroutines" className="text-xs">
            Subroutines
          </TabsTrigger>
          <TabsTrigger value="verification" className="text-xs">
            Verify
          </TabsTrigger>
        </TabsList>

        <TabsContent value="comparison" className="space-y-3 text-sm">
          {!evo.busy && !hostReserved && <p className="font-medium">{next}</p>}
          <table className="w-full text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b text-muted-foreground">
                <th scope="col" className="py-2 font-medium">
                  Run evidence
                </th>
                {baseline && <th scope="col">Baseline · Rev {baseline.iter_index}</th>}
                <th scope="col">Selected · Rev {selected.iter_index}</th>
              </tr>
            </thead>
            <tbody>
              {[
                [
                  "Development run",
                  verdict(baseline?.task_passed, baseline?.verify_result?.status),
                  verdict(execution?.task_passed, execution?.verify_result?.status),
                ],
                ["Evidence source", baseline?.evidence_source, execution?.evidence_source],
                [
                  "Wall time",
                  baseline?.wall_s != null && baseline.wall_s + " s",
                  execution?.wall_s != null && execution.wall_s + " s",
                ],
                ["Host calls", baseline?.call_count, execution?.methods?.length],
              ].map(([label, before, after]) => (
                <tr key={String(label)} className="border-b">
                  <th scope="row" className="py-1.5 font-normal text-muted-foreground">
                    {label}
                  </th>
                  {baseline && <td>{before === false ? "—" : (before ?? "—")}</td>}
                  <td>{after === false ? "—" : (after ?? "—")}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!baseline && <p className="muted">No recorded baseline for comparison.</p>}
          {baselineRevision && (
            <button className="text-xs underline" onClick={() => setParams({ revision: String(baselineRevision.iter_index) })}>
              Inspect baseline revision
            </button>
          )}
          {cause?.layer && cause.layer !== "none" && (
            <p>Baseline failure · {cause.summary || cause.code || cause.layer}</p>
          )}
          {execution?.verify_result?.detail && <p>{execution.verify_result.detail}</p>}
          <div className="space-y-1 border-l-2 border-primary/50 pl-3">
            <p>
              <strong>Multi-seed verification</strong> ·{" "}
              {gate
                ? `${gate.passed_seeds.length}/${gate.seeds.length} passed · ${gate.evidence_source || "source unrecorded"}`
                : "No check recorded for this revision"}
            </p>
            {gate && (
              <details className="text-xs">
                <summary className="cursor-pointer">Seed results</summary>
                {gate.results.map((row) => (
                  <p key={row.seed}>
                    Seed {row.seed} · {row.passed ? "Passed" : "Failed"} · {row.detail}
                  </p>
                ))}
              </details>
            )}
            <p>Skill decision · {skillDecision}</p>
            {selected.pareto_decision && (
              <p>
                Refinement {selected.pareto_decision.accepted ? "accepted" : "declined"} ·{" "}
                {selected.pareto_decision.detail || selected.pareto_decision.reason_code}
              </p>
            )}
          </div>
        </TabsContent>

        <TabsContent value="policy" forceMount className="mt-1 data-[state=inactive]:hidden">
          {active ? (
            <PolicyEditor
              key={`${evo.task_id}:${selected.iter_index}:${selected.source}`}
              hostReserved={hostReserved}
              source={selected.source}
              taskId={evo.task_id}
              disabled={disabled}
            />
          ) : (
            <CodeView code={selected.source} lang="python" className="max-h-[28rem]" />
          )}
        </TabsContent>
        <TabsContent value="diff" className="mt-1">
          {selected.unified_diff ? (
            <CodeView code={selected.unified_diff} lang="diff" className="max-h-[28rem]" />
          ) : (
            <EmptyState compact message="No diff recorded." />
          )}
        </TabsContent>
        <TabsContent value="subroutines" className="mt-1">
          {selected.subroutines == null ? (
            <EmptyState compact message="No subroutines recorded." />
          ) : (
            <CodeView code={JSON.stringify(selected.subroutines, null, 2)} lang="json" className="max-h-[28rem]" />
          )}
        </TabsContent>
        <TabsContent value="verification" className="mt-1">
          <StructuredVerification selected={selected} evo={evo} />
          <div className="flex flex-wrap gap-2">
            {matchedCallId != null && (
              <Button asChild size="xs" variant="ghost" className="font-mono text-2xs">
                <Link to={`/audit?model=${matchedCallId}`}>Model #{matchedCallId}</Link>
              </Button>
            )}
            {matchedRun && (
              <Button asChild size="xs" variant="ghost" className="font-mono text-2xs">
                <Link to={`/audit?run=${matchedRun.run_index}`}>Run #{matchedRun.run_index}</Link>
              </Button>
            )}
            <Button
              type="button"
              size="xs"
              variant="ghost"
              className="text-2xs text-muted-foreground"
              onClick={() => void copyDebugBundle()}
            >
              {copiedTrace ? <IconCheck size={12} /> : <IconCopy size={12} />}
              {copiedTrace ? "Copied" : "Trace"}
            </Button>
          </div>
        </TabsContent>
      </Tabs>
    </div>
  )
}

const CORRECTION_DISPOSITIONS: { value: HitlCorrectionRecord["disposition"]; label: string }[] = [
  { value: "skill_defect", label: "Skill defect → regression test" },
  { value: "robot_recovery_defect", label: "Physical disturbance → self-correction" },
  { value: "order_override", label: "Order override → ignore" },
  { value: "clarification_needed", label: "Ambiguous scene → learn to ask" },
]

export function OperatorInterventionsInbox({ evoBusy }: { evoBusy: boolean }) {
  const { hostEpoch, refreshWorkspace } = useWorkspace()
  const { hash } = useLocation()
  const [rev, setRev] = useState(0)
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState<string | null>(null)
  const execRead = useRead<ExecutionHitlState>("execution/state", rev, 4000, hostEpoch, { keepPrevious: true })
  const exec = execRead?.data
  const corrections = exec?.corrections ?? []
  const unresolved = exec?.unresolved_skill_defects ?? 0

  if (corrections.length === 0 && !feedback) return null

  async function postExec(subpath: string, payload: object) {
    setBusy(true)
    setFeedback(null)
    try {
      const res = await request<{ ok?: boolean; status?: string; detail?: string; error?: string }>(
        "execution/" + subpath,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      )
      if (res && (res.ok === false || res.status === "busy" || res.status === "unavailable" || Boolean(res.error))) {
        setFeedback(res.detail || res.error || `Request declined (${res.status || "rejected"}).`)
      }
      invalidateReadCache("execution/state")
      invalidateReadCache("evolve/state")
      invalidateReadCache("kb/")
      setRev((v) => v + 1)
      refreshWorkspace()
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <details
      id="interventions"
      className="rounded-lg border bg-card px-3 py-2"
      open={unresolved > 0 || Boolean(feedback) || hash === "#interventions" || undefined}
    >
      <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-2 text-xs font-semibold text-foreground">
        <span>
          Operator interventions ({corrections.length})
          {unresolved > 0 ? <span className="ml-1.5 font-normal text-warning">· {unresolved} open</span> : null}
        </span>
        <Button
          type="button"
          size="xs"
          disabled={unresolved === 0 || evoBusy || Boolean(exec?.compiler_busy) || busy}
          onClick={(e) => {
            e.preventDefault()
            e.stopPropagation()
            void postExec("compile_correction", { verify_seeds: [0, 1], control_tasks: ["pick_and_place_zone"] })
          }}
        >
          <IconSparkles size={12} />
          {exec?.compiler_busy ? "Compiling…" : "Compile & verify skill"}
        </Button>
      </summary>

      <div className="mt-2 space-y-2 text-xs">
        {feedback && (
          <div role="alert" className="notice notice-warning flex items-center justify-between gap-2">
            <span>{feedback}</span>
            <Button type="button" size="xs" variant="ghost" onClick={() => setFeedback(null)}>
              Dismiss
            </Button>
          </div>
        )}
        {exec?.last_hitl_compile_report && (
          <div className="rounded-md border bg-muted/40 p-2 space-y-1">
            <p className="font-medium">
              Unaided replay:{" "}
              {exec.last_hitl_compile_report.resolved
                ? "PASS — 0 human interventions & 0 online LLM calls"
                : exec.last_hitl_compile_report.detail || "Unresolved — candidate failed one or more unaided checks"}
            </p>
            <ul className="space-y-0.5 font-mono text-2xs text-muted-foreground">
              {(exec.last_hitl_compile_report.trials ?? []).map((t, idx) => (
                <li key={idx}>
                  [{t.passed_unaided ? "PASS" : "FAIL"}] {t.role} · {t.task_id} (seed {t.seed})
                </li>
              ))}
            </ul>
          </div>
        )}

        {corrections.slice(0, 6).map((rec) => {
          const prop =
            rec.pre_intervention?.proposed_call?.inferred_zone_id ||
            rec.pre_intervention?.proposed_call?.inferred_target_id ||
            rec.pre_intervention?.proposed_call?.tool ||
            "none"
          const chosen =
            rec.intervention?.selected_zone_id ||
            rec.intervention?.selected_target_id ||
            rec.intervention?.grasped_object_id ||
            "manual"
          return (
            <div key={rec.correction_id} className="flex flex-wrap items-center justify-between gap-2 rounded-md border p-2">
              <div className="min-w-0 space-y-0.5">
                <p className="truncate font-mono font-medium">
                  {rec.task_id} · `{prop}` → `{chosen}`
                </p>
                <p className="text-2xs text-muted-foreground">
                  {rec.resolved ? "Resolved (0-intervention verified)" : "Open"}
                  {rec.pre_intervention?.interference_events?.length
                    ? ` · disturbances: ${rec.pre_intervention.interference_events.map((e) => e.kind).join(", ")}`
                    : ""}
                </p>
              </div>
              <ItemSwitcher
                value={rec.disposition}
                onValueChange={(nextDisp) =>
                  void postExec("classify_correction", { correction_id: rec.correction_id, disposition: nextDisp })
                }
                label="Disposition"
                disabled={busy || evoBusy}
                className="h-6 text-2xs"
                options={CORRECTION_DISPOSITIONS}
              />
            </div>
          )
        })}
      </div>
    </details>
  )
}
