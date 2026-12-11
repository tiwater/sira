import { useId, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { IconAlertTriangle, IconCheck, IconLock } from "@tabler/icons-react"
import { CodeView } from "../../components/code-view"
import { EvidenceBadge } from "../../components/evidence-badge"
import { IntentJournal } from "../../components/intent-journal"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "../../components/ui/alert-dialog"
import { Button } from "../../components/ui/button"
import { Textarea } from "../../components/ui/textarea"
import type { Evolution, SkillPromotion } from "../../lib/api"
import { useWorkspace } from "../../workspace"

export function verdict(passed?: boolean, status?: string) {
  if (status === "unverified" || passed == null) return "Unverified"
  return passed ? "Passed" : "Failed"
}

export function PolicyEditor({
  source,
  taskId,
  disabled,
  hostReserved,
}: {
  source: string
  taskId: string
  disabled: boolean
  hostReserved: boolean
}) {
  const { command, host } = useWorkspace()
  const policyId = useId()
  const [draft, setDraft] = useState<string>()
  const [editing, setEditing] = useState(false)
  const policy = draft ?? source
  const dirty = draft !== undefined && draft !== source
  return (
    <div className="work-stack gap-1.5">
      <div className="flex items-center justify-between text-2xs">
        <span className="rounded border border-warning/40 bg-warning/15 px-1.5 py-0.5 font-mono font-medium text-foreground">
          Draft — Not Hardware Approval
        </span>
      </div>
      {editing ? (
        <>
          <label htmlFor={policyId} className="sr-only">
            Python policy
          </label>
          <Textarea
            id={policyId}
            value={policy}
            onChange={(event) => setDraft(event.target.value)}
            disabled={disabled}
            className="work-editor min-h-48 border-0 bg-muted font-mono text-xs leading-relaxed"
            spellCheck={false}
            autoCapitalize="off"
            autoCorrect="off"
          />
        </>
      ) : (
        <CodeView code={policy} lang="python" className="max-h-[28rem]" />
      )}
      <div className="flex flex-wrap gap-1.5">
        <AlertDialog>
          <AlertDialogTrigger asChild>
            <Button size="xs" disabled={disabled || hostReserved || !policy.trim()}>
              Execute policy
            </Button>
          </AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle className="flex flex-wrap items-center gap-2">
                <span>Execute policy?</span>
                <EvidenceBadge source={host?.evidence_source} />
              </AlertDialogTitle>
              <AlertDialogDescription>
                Runs AST check and dispatches to the active host ({host?.evidence_source || "unavailable"}).
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction
                disabled={disabled || hostReserved}
                onClick={() => command("evolve/execute", { task_id: taskId, source: policy })}
              >
                Execute
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
        <Button size="xs" variant="outline" disabled={disabled} onClick={() => setEditing((v) => !v)}>
          {editing ? "Highlight view" : "Edit Python"}
        </Button>
        {dirty && (
          <Button size="xs" variant="outline" disabled={disabled} onClick={() => setDraft(undefined)}>
            Discard
          </Button>
        )}
      </div>
    </div>
  )
}

export function PromotionEvidence({ promotion, evo }: { promotion?: SkillPromotion | null; evo: Evolution }) {
  if (!promotion) return null
  const skill = promotion.skill_path && evo.available_skills.find((item) => item.skill_md_path === promotion.skill_path)
  return (
    <div className="flex flex-wrap items-center gap-2 py-1.5 text-xs">
      <span className="tag">{promotion.stage?.replaceAll("_", " ") || "Promoted"}</span>
      {promotion.tag && <code className="break-all text-xs">{promotion.tag}</code>}
      {promotion.commit && <span className="muted font-mono">{promotion.commit}</span>}
      {skill && (
        <Button asChild size="xs" variant="outline" className="ml-auto">
          <Link to={"/skills/" + encodeURIComponent(skill.skill_py_path)}>Open {skill.skill_name}</Link>
        </Button>
      )}
    </div>
  )
}

export function HardeningResults({ evo }: { evo: Evolution }) {
  const summary = evo.step_value_summary
  const verification = summary.last_multiseed
  const refinement = evo.iterations.filter((item) => item.origin === "speed_optimize" && item.pareto_decision).at(-1)
  const decision = refinement?.pareto_decision
  const [params, setParams] = useSearchParams()
  if (!verification && summary.first_pass_wall_s == null && summary.optimized_iter == null && !(refinement && decision)) {
    return null
  }
  return (
    <div className="border-t py-2 text-xs space-y-1.5 tabular-nums">
      {verification && (
        <div className="space-y-1.5">
          <p className="font-medium">
            {verification.source_sha256
              ? `Rev ${verification.iter_index} · ${verification.source_sha256.slice(0, 10)}`
              : "Historical check · revision not recorded"}{" "}
            · {verification.passed_seeds.length}/{verification.seeds.length} seeds passed · {verification.task_id} · p50{" "}
            {verification.p50_s}s · p95 {verification.p95_s}s
          </p>
          <PromotionEvidence promotion={verification.promotion} evo={evo} />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="text-muted-foreground">
                  {["Seed", "Verdict", "Time", "Calls", "Detail"].map((label) => (
                    <th scope="col" key={label} className="px-1.5 py-1 font-medium">
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {verification.results.map((row) => (
                  <tr key={row.seed} className="border-t">
                    <th scope="row" className="px-1.5 py-1 font-mono">
                      {row.seed}
                    </th>
                    <td className="px-1.5 py-1">{row.passed ? "Pass" : "Fail"}</td>
                    <td className="px-1.5 py-1 font-mono">{row.wall_s}s</td>
                    <td className="px-1.5 py-1 font-mono">{row.calls}</td>
                    <td className="px-1.5 py-1 text-muted-foreground">{row.detail || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      {(summary.first_pass_wall_s != null || summary.optimized_iter != null) && (
        <p className="muted font-mono">
          {summary.first_pass_wall_s != null &&
            `First pass: rev ${summary.first_pass_iter} (${summary.first_pass_wall_s}s, ${summary.first_pass_calls} calls)`}
          {summary.first_pass_wall_s != null && summary.optimized_iter != null && " · "}
          {summary.optimized_iter != null &&
            `Optimized: ${summary.optimized_wall_s}s${
              summary.optimized_speedup_pct != null
                ? ` (${Math.abs(summary.optimized_speedup_pct)}% ${summary.optimized_speedup_pct >= 0 ? "faster" : "slower"})`
                : ""
            }`}
        </p>
      )}
      {refinement && decision && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium">Speed refinement: {decision.accepted ? "Accepted" : "Declined"}</span>
          <span className="muted">{decision.detail || decision.reason_code || ""}</span>
          <Button
            size="xs"
            variant="outline"
            className="ml-auto"
            aria-pressed={params.get("revision") === String(refinement.iter_index)}
            onClick={() => setParams({ revision: String(refinement.iter_index) })}
          >
            Rev {refinement.iter_index}
          </Button>
        </div>
      )}
    </div>
  )
}

export function StructuredVerification({
  selected,
  evo,
}: {
  selected: Evolution["iterations"][number]
  evo: Evolution
}) {
  const ast = selected.ast_check
  const exec = selected.execution
  const verify = exec?.verify_result
  const metrics = verify?.metrics && typeof verify.metrics === "object" ? Object.entries(verify.metrics) : []
  const profile = exec?.profile
  const topTools = profile?.by_tool?.slice(0, 5) ?? []
  const totalMcpMs = profile?.total_mcp_ms ?? 0
  const refusals = exec?.limit_refusals ?? []
  const attr = selected.attribution
  const journalCount = selected.journal_entries?.length ?? 0

  return (
    <div className="space-y-2.5 text-xs">
      <PromotionEvidence promotion={selected.promotion} evo={evo} />

      <div className="grid gap-2 sm:grid-cols-3 tabular-nums">
        <div className="rounded-lg border bg-card px-2.5 py-2">
          <div className="text-2xs text-muted-foreground">AST sandbox gate</div>
          <div className="mt-0.5 flex items-center gap-1 font-medium text-foreground">
            {ast?.compliant === false ? (
              <IconAlertTriangle size={13} className="text-destructive" aria-hidden />
            ) : (
              <IconCheck size={13} className="text-primary" aria-hidden />
            )}
            {ast ? (ast.compliant ? "Compliant" : "Blocked") : "Not checked"}
          </div>
          {Boolean(ast?.violations?.length) && (
            <p className="mt-0.5 text-2xs text-destructive">{ast?.violations?.join("; ")}</p>
          )}
        </div>

        <div className="rounded-lg border bg-card px-2.5 py-2">
          <div className="text-2xs text-muted-foreground">Independent verifier</div>
          <div className="mt-0.5 font-medium text-foreground">{verdict(verify?.passed, verify?.status)}</div>
          {verify?.detail && <p className="mt-0.5 line-clamp-2 text-2xs text-muted-foreground">{verify.detail}</p>}
        </div>

        <div className="rounded-lg border bg-card px-2.5 py-2">
          <div className="text-2xs text-muted-foreground">4-layer attribution</div>
          <div className="mt-0.5 font-mono font-medium text-foreground">
            {attr?.layer ? `${attr.layer}${attr.code ? ` · ${attr.code}` : ""}` : "None"}
          </div>
          {attr?.summary && <p className="mt-0.5 line-clamp-2 text-2xs text-muted-foreground">{attr.summary}</p>}
        </div>
      </div>

      {metrics.length > 0 && (
        <div className="flex flex-wrap gap-1.5 rounded-lg border bg-card px-2.5 py-2 font-mono text-2xs tabular-nums">
          {metrics.map(([key, val]) => (
            <span key={key} className="tag font-mono">
              <span className="text-muted-foreground">{key.replaceAll("_", " ")}:</span>{" "}
              <strong className="font-medium text-foreground">{String(val)}</strong>
            </span>
          ))}
        </div>
      )}

      {(topTools.length > 0 || refusals.length > 0) && (
        <div className="space-y-2 rounded-lg border bg-card px-2.5 py-2 text-xs tabular-nums">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-foreground">MCP execution profile</span>
            <span className="font-mono text-2xs text-muted-foreground">
              {profile?.total_calls ?? exec?.methods?.length ?? 0} calls · {totalMcpMs.toFixed(0)} ms
              {typeof profile?.p95_call_ms === "number" ? ` · p95 ${profile.p95_call_ms.toFixed(0)} ms` : ""}
              {refusals.length > 0 ? ` · ${refusals.length} limit refusal(s)` : ""}
            </span>
          </div>
          {topTools.length > 0 && (
            <div className="space-y-1">
              {topTools.map((row) => {
                const share = totalMcpMs > 0 ? Math.min(100, Math.round((row.total_ms / totalMcpMs) * 100)) : 0
                const isBottleneck = profile?.bottleneck_tool === row.tool && share >= 45
                return (
                  <div key={row.tool} className="space-y-0.5">
                    <div className="flex items-center justify-between gap-2 font-mono text-2xs">
                      <span className={isBottleneck ? "font-medium text-warning" : "text-foreground"}>{row.tool}</span>
                      <span className="text-muted-foreground">
                        {row.calls}× · {row.total_ms.toFixed(0)} ms ({share}%)
                      </span>
                    </div>
                    <div className="h-1 w-full overflow-hidden rounded-full bg-secondary">
                      <div
                        className={`h-full rounded-full ${isBottleneck ? "bg-warning" : "bg-primary"}`}
                        style={{ width: `${Math.max(4, share)}%` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          )}
          {Boolean(profile?.optimization_hints?.length) && (
            <ul className="list-disc space-y-0.5 pl-4 text-2xs text-muted-foreground">
              {profile!.optimization_hints!.map((hint, idx) => (
                <li key={idx}>{hint}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {exec && (
        <div className="space-y-1.5">
          {journalCount > 0 && (
            <div className="flex items-center gap-1.5 text-2xs font-medium text-foreground">
              <IconLock size={12} className="text-warning" aria-hidden />
              <span>{journalCount} journaled non-idempotent command(s)</span>
            </div>
          )}
          <IntentJournal entries={selected.journal_entries} />
        </div>
      )}

      <details className="rounded-lg border bg-card px-2.5 py-1.5">
        <summary className="cursor-pointer text-2xs text-muted-foreground hover:text-foreground">
          Raw verification &amp; method trace JSON ({exec?.methods?.length ?? 0} calls)
        </summary>
        <CodeView
          lang="json"
          className="mt-1.5 max-h-72"
          code={JSON.stringify(
            {
              syntax: selected.ast_check,
              verifier: exec?.verify_result,
              attribution: selected.attribution,
              profile: exec?.profile,
              limit_refusals: exec?.limit_refusals,
              methods: exec?.methods,
            },
            null,
            2
          )}
        />
      </details>
    </div>
  )
}
