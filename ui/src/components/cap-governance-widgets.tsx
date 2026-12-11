import { IconAlertTriangle, IconCheck, IconCode, IconTag } from "@tabler/icons-react"
import { EmptyState } from "./empty-state"
import { EvidenceBadge } from "./evidence-badge"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "./ui/hover-card"
import { SimpleTooltip } from "./ui/tooltip"
import type {
  BenchmarkLogEntry,
  FactsCalibrationEntry,
  SkillRegressionSummary,
} from "../lib/api"

export function SplitKindBadge({ split }: { split: string }) {
  const norm = (split || "").trim().toLowerCase()
  const style =
    norm === "full_official_frozen" || norm === "full_frozen"
      ? "bg-primary/15 text-primary ring-1 ring-primary/35"
      : norm === "unseen_blind" || norm === "partial_unseen"
        ? "bg-info/15 text-foreground ring-1 ring-info/35"
        : "bg-warning/15 text-foreground ring-1 ring-warning/40"
  const tip =
    norm === "seen_dev"
      ? "Stage-1 seen development split (never compare against official full-benchmark #1)"
      : norm === "unseen_blind"
        ? "Held-out unseen blind evaluation split (0 online code generation)"
        : norm === "full_official_frozen"
          ? "Official full-suite frozen SHA-256 policy evaluation (0 online code generation)"
          : `Evaluation split: ${split}`
  return (
    <SimpleTooltip content={tip}>
      <span className={`inline-flex cursor-default items-center rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${style}`}>
        {split}
      </span>
    </SimpleTooltip>
  )
}

export function PolicySemverBadge({ version }: { version?: string | null }) {
  if (!version) return null
  return (
    <SimpleTooltip content="Monotonic Git policy SemVer tag frozen on EKB main">
      <span className="inline-flex cursor-default items-center gap-1 rounded bg-primary/15 px-1.5 py-0.5 font-mono text-2xs font-semibold text-primary ring-1 ring-primary/30">
        <IconTag size={11} aria-hidden />
        {version}
      </span>
    </SimpleTooltip>
  )
}

export function SandboxMountedBadge({
  skillName,
  mounted,
}: {
  skillName: string
  mounted?: boolean
}) {
  if (!mounted) return null
  const syntax = `skills.invoke('${skillName}', params)`
  return (
    <SimpleTooltip content={`Mounted in AST sandbox: ${syntax}`}>
      <span className="inline-flex cursor-default items-center gap-1 rounded border bg-card px-1.5 py-0.5 font-mono text-2xs font-medium text-foreground">
        <IconCode size={11} className="text-primary" aria-hidden />
        skills.invoke
      </span>
    </SimpleTooltip>
  )
}

export function Gate2StatusBadge({
  stage,
  regression,
  regressedTasks,
}: {
  stage?: string
  regression?: SkillRegressionSummary | null
  regressedTasks?: string[]
}) {
  const norm = (stage || "").trim()
  const failed = regressedTasks?.length ? regressedTasks : regression?.failed_tasks || []
  if (norm === "blocked_regression") {
    return (
      <HoverCard>
        <HoverCardTrigger asChild>
          <span className="inline-flex cursor-default items-center gap-1 rounded bg-destructive/15 px-1.5 py-0.5 font-mono text-2xs font-medium text-destructive ring-1 ring-destructive/35">
            <IconAlertTriangle size={11} aria-hidden />
            Gate-2 blocked
            {regression ? ` (${regression.passed}/${regression.total})` : ""}
          </span>
        </HoverCardTrigger>
        <HoverCardContent align="start" className="w-72 space-y-1.5 text-2xs">
          <div className="font-semibold text-destructive">Blocked by Gate-2 Regression</div>
          {regression && (
            <div className="font-mono text-muted-foreground">
              Passed {regression.passed} / {regression.total} regression tasks
            </div>
          )}
          {failed.length > 0 && (
            <div className="space-y-1 pt-0.5">
              <div className="text-muted-foreground">Regressed tasks:</div>
              <div className="flex flex-wrap gap-1 font-mono">
                {failed.map((t) => (
                  <span key={t} className="rounded bg-destructive/15 px-1.5 py-0.5 text-destructive">
                    {t}
                  </span>
                ))}
              </div>
            </div>
          )}
        </HoverCardContent>
      </HoverCard>
    )
  }
  if (norm === "verified_main") {
    const label = regression ? `Gate-2 pass (${regression.passed}/${regression.total})` : "Gate-2 verified"
    return (
      <SimpleTooltip content="Merged --no-ff to EKB main after multi-seed & regression verification">
        <span className="inline-flex cursor-default items-center gap-1 rounded bg-secondary px-1.5 py-0.5 font-mono text-2xs font-medium text-secondary-foreground">
          <IconCheck size={11} className="text-primary" aria-hidden />
          {label}
        </span>
      </SimpleTooltip>
    )
  }
  if (norm === "candidate") {
    return (
      <SimpleTooltip content="Candidate staged on session branch; awaiting multi-seed verification gate">
        <span className="inline-flex cursor-default items-center rounded bg-warning/15 px-1.5 py-0.5 font-mono text-2xs font-medium text-foreground ring-1 ring-warning/35">
          candidate
        </span>
      </SimpleTooltip>
    )
  }
  return null
}

export function RuntimeCalibrationStrip({ items }: { items: FactsCalibrationEntry[] }) {
  const calibrated = items.filter(
    (c) =>
      Object.keys(c.empirical_step_calibration || {}).length > 0 ||
      Boolean(c.observed_gripper_width_range_m) ||
      c.max_jaw_width_m != null
  )
  if (!calibrated.length) return null
  return (
    <div className="grid gap-2 sm:grid-cols-2" aria-label="Runtime empirical calibration">
      {calibrated.map((cal) => {
        const stepEntries = Object.entries(cal.empirical_step_calibration || {})
        return (
          <div key={cal.embodiment_id} className="rounded-lg border bg-card p-2.5 text-xs tabular-nums space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <HoverCard>
                <HoverCardTrigger asChild>
                  <span className="cursor-default font-mono font-semibold text-foreground">
                    {cal.embodiment_id}
                  </span>
                </HoverCardTrigger>
                <HoverCardContent align="start" className="w-72 space-y-1 font-mono text-2xs">
                  <div className="font-sans font-semibold text-foreground">Runtime FACTS Calibration</div>
                  {cal.mcp_tools_sha256 && (
                    <div className="break-all text-muted-foreground">
                      contract: {cal.mcp_tools_sha256} ({cal.tools_count} tools)
                    </div>
                  )}
                  {Object.keys(cal.workspace_bounds_m || {}).length > 0 && (
                    <div className="break-all text-muted-foreground">
                      bounds: {JSON.stringify(cal.workspace_bounds_m)}
                    </div>
                  )}
                </HoverCardContent>
              </HoverCard>
              <EvidenceBadge source={cal.evidence_source} compact />
            </div>

            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-2xs text-muted-foreground">
              {cal.observed_gripper_width_range_m && (
                <span>
                  Gripper range:{" "}
                  <strong className="font-mono text-foreground">
                    [{cal.observed_gripper_width_range_m[0].toFixed(4)}, {cal.observed_gripper_width_range_m[1].toFixed(4)}] m
                  </strong>
                </span>
              )}
              {cal.max_jaw_width_m != null && (
                <span>
                  Max jaw: <strong className="font-mono text-foreground">{cal.max_jaw_width_m} m</strong>
                </span>
              )}
            </div>

            {stepEntries.length > 0 && (
              <div className="flex flex-wrap gap-1 pt-0.5">
                {stepEntries.map(([tool, stat]) => (
                  <SimpleTooltip
                    key={tool}
                    content={`Empirical physical steps for ${tool}: avg ${stat.avg}, max ${stat.max}`}
                  >
                    <span className="cursor-default rounded border bg-muted/45 px-1.5 py-0.5 font-mono text-2xs text-foreground">
                      {tool}: {stat.avg}/{stat.max} steps
                    </span>
                  </SimpleTooltip>
                ))}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

export function BenchmarkEvalLogTable({ entries }: { entries: BenchmarkLogEntry[] }) {
  if (!entries.length) {
    return <EmptyState compact message="No Stage-2 frozen evaluation receipts in BENCHMARK_LOG.md yet." />
  }
  return (
    <div className="overflow-x-auto rounded-lg border bg-card">
      <table className="w-full text-left text-xs tabular-nums">
        <thead className="border-b bg-muted/60 text-2xs font-semibold tracking-wide text-muted-foreground uppercase">
          <tr>
            {["Policy Tag", "Split", "Pass", "Rate", "Online LLM", "UTC", "Notes"].map((label) => (
              <th key={label} scope="col" className="px-3 py-2">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y">
          {[...entries].reverse().map((row, idx) => (
            <tr key={`${row.recorded_utc}-${row.policy_version}-${idx}`} className="align-middle hover:bg-muted/25">
              <td className="px-3 py-2 whitespace-nowrap">
                <HoverCard>
                  <HoverCardTrigger asChild>
                    <span className="inline-block cursor-default">
                      <PolicySemverBadge version={row.policy_version} />
                    </span>
                  </HoverCardTrigger>
                  <HoverCardContent align="start" className="w-72 space-y-1 font-mono text-2xs">
                    <div className="font-semibold text-foreground">{row.policy_version}</div>
                    <div className="text-muted-foreground">policy sha: {row.policy_sha || "—"}</div>
                    <div className="text-muted-foreground">contract sha: {row.contract_sha || "—"}</div>
                  </HoverCardContent>
                </HoverCard>
              </td>
              <td className="px-3 py-2 whitespace-nowrap">
                <SplitKindBadge split={row.split_kind} />
              </td>
              <td className="px-3 py-2 font-mono font-medium whitespace-nowrap text-foreground">
                {row.pass_text}
              </td>
              <td className="px-3 py-2 font-mono font-semibold whitespace-nowrap text-foreground">
                {row.rate_text}
              </td>
              <td className="px-3 py-2 whitespace-nowrap">
                <SimpleTooltip
                  content={
                    row.zero_online_code_gen
                      ? "Stage-2 deterministic execution with 0 online LLM calls"
                      : `${row.online_llm_calls} online LLM call(s) recorded`
                  }
                >
                  <span
                    className={`inline-flex cursor-default items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${
                      row.zero_online_code_gen
                        ? "bg-secondary text-secondary-foreground"
                        : "bg-warning/15 text-foreground ring-1 ring-warning/40"
                    }`}
                  >
                    {row.zero_online_code_gen ? "0 LLM" : `${row.online_llm_calls} LLM`}
                  </span>
                </SimpleTooltip>
              </td>
              <td className="px-3 py-2 font-mono text-2xs whitespace-nowrap text-muted-foreground">
                {row.recorded_utc}
              </td>
              <td className="max-w-xs truncate px-3 py-2 text-xs text-muted-foreground" title={row.notes}>
                {row.notes || "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
