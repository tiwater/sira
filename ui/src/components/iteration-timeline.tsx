import { Link } from "react-router"
import {
  IconAlertTriangle,
  IconArrowRight,
  IconCheck,
  IconLock,
  IconShieldCheck,
  IconX,
} from "@tabler/icons-react"
import type { Evolution, Skill } from "../lib/api"

export interface PrimaryMetric {
  label: string
  value: number
  unit: string
  limit?: number
  direction: "lower" | "higher"
  withinSpec: boolean
  marginText: string
  fillPct: number
}

/** Extract a quantitative engineering goal metric directly from host verify_metrics (never fabricated). */
export function extractPrimaryMetric(
  metrics?: Record<string, unknown> | null,
  passedFallback?: boolean
): PrimaryMetric | null {
  if (!metrics || typeof metrics !== "object") return null
  const num = (k: string): number | undefined => {
    const v = metrics[k]
    return typeof v === "number" && Number.isFinite(v) ? v : undefined
  }

  // 1. Upper-bounded error metric (e.g., zone_error_mm / pad_error_mm vs target_max_mm)
  const errorKey = Object.keys(metrics).find((k) => /error.*_mm$/i.test(k) && typeof metrics[k] === "number")
  if (errorKey) {
    const value = num(errorKey)!
    const limit = num("target_max_mm")
    const withinSpec = limit !== undefined ? value <= limit : Boolean(passedFallback)
    const label = errorKey.replace(/_mm$/i, "").replaceAll("_", " ")
    let marginText = withinSpec ? "within spec" : "out of spec"
    let fillPct = 50
    if (limit !== undefined && limit > 0) {
      if (value <= limit) {
        const marginPct = Math.max(0, Math.round(((limit - value) / limit) * 100))
        marginText = `≤ ${limit} mm · ${marginPct}% margin`
      } else {
        marginText = `> ${limit} mm (+${(value - limit).toFixed(1)} mm)`
      }
      fillPct = Math.min(100, Math.max(4, Math.round((value / limit) * 100)))
    }
    return { label, value, unit: "mm", limit, direction: "lower", withinSpec, marginText, fillPct }
  }

  // 2. Lower-bounded goal metric (e.g., lift_height_mm vs target_min_mm)
  const targetMin = num("target_min_mm")
  const heightKey = Object.keys(metrics).find((k) => /(lift|height).*_mm$/i.test(k) && typeof metrics[k] === "number")
  if (heightKey && targetMin !== undefined) {
    const value = num(heightKey)!
    const withinSpec = value >= targetMin
    const label = heightKey.replace(/_mm$/i, "").replaceAll("_", " ")
    const delta = value - targetMin
    const marginText = withinSpec
      ? `≥ ${targetMin} mm (+${delta.toFixed(1)} mm)`
      : `< ${targetMin} mm (${delta.toFixed(1)} mm)`
    const fillPct = targetMin > 0 ? Math.min(100, Math.max(4, Math.round((value / targetMin) * 100))) : 50
    return { label, value, unit: "mm", limit: targetMin, direction: "higher", withinSpec, marginText, fillPct }
  }

  // 3. Generic fallback if host reports pass_rate or another numeric metric
  const passRate = num("pass_rate")
  if (passRate !== undefined) {
    const pct = Math.round(passRate * 100)
    return {
      label: "pass rate",
      value: pct,
      unit: "%",
      direction: "higher",
      withinSpec: Boolean(passedFallback ?? passRate >= 0.8),
      marginText: passedFallback ? "passing" : "below target",
      fillPct: Math.min(100, Math.max(0, pct)),
    }
  }

  return null
}

function diffCounts(diff?: string): { added: number; removed: number } | null {
  if (!diff) return null
  let added = 0
  let removed = 0
  for (const line of diff.split("\n")) {
    if (line.startsWith("+") && !line.startsWith("+++")) added++
    else if (line.startsWith("-") && !line.startsWith("---")) removed++
  }
  return added > 0 || removed > 0 ? { added, removed } : null
}

function originLabel(origin: string): string {
  if (origin === "speed_optimize") return "optimize"
  if (origin === "manual_edit") return "manual edit"
  return origin.replaceAll("_", " ")
}

function pctDelta(prev?: number, cur?: number): string | null {
  if (typeof prev !== "number" || typeof cur !== "number" || prev <= 0) return null
  const pct = Math.round(((cur - prev) / prev) * 100)
  if (pct === 0) return null
  return `${pct > 0 ? "+" : ""}${pct}%`
}

export function PerformanceScorecard({
  evo,
  promotedSkill,
  elapsedSec,
}: {
  evo: Evolution
  promotedSkill?: Skill
  elapsedSec: number
}) {
  const iters = evo.iterations ?? []
  const executedIters = iters.filter((it) => it.execution)
  const passingIters = executedIters.filter((it) => it.execution?.task_passed)
  const bestIter =
    [...passingIters].sort((a, b) => (a.execution?.wall_s ?? Infinity) - (b.execution?.wall_s ?? Infinity))[0] ??
    executedIters.at(-1)
  const firstExecuted = executedIters[0]
  const multiseed = evo.step_value_summary.last_multiseed

  // 1. Primary engineering metric (active run takes precedence; falls back to existing promoted skill metrics)
  const activeMetric = bestIter
    ? extractPrimaryMetric(bestIter.execution?.verify_result?.metrics, bestIter.execution?.task_passed)
    : null
  const skillMetric = !bestIter && promotedSkill
    ? extractPrimaryMetric(promotedSkill.verify_metrics, true)
    : null
  const metric = activeMetric ?? skillMetric
  const fromExistingSkill = !bestIter && Boolean(promotedSkill)

  // 2. Reliability (multi-seed gate -> executed revisions -> existing promoted skill verified seeds)
  let reliabilityHeadline = "—"
  let reliabilitySub = "No runs yet"
  let reliabilityTone: "good" | "bad" | "neutral" = "neutral"
  if (multiseed && multiseed.seeds.length > 0) {
    const pct = Math.round((multiseed.passed_seeds.length / multiseed.seeds.length) * 100)
    reliabilityHeadline = `${multiseed.passed_seeds.length}/${multiseed.seeds.length}`
    reliabilitySub = `${pct}% seeds · p95 ${multiseed.p95_s}s`
    reliabilityTone = multiseed.passed_seeds.length === multiseed.seeds.length ? "good" : "bad"
  } else if (executedIters.length > 0) {
    const pct = Math.round((passingIters.length / executedIters.length) * 100)
    reliabilityHeadline = `${passingIters.length}/${executedIters.length}`
    reliabilitySub = passingIters.length > 0 ? `${pct}% rev pass · run 3-seed gate` : `0% passing`
    reliabilityTone = passingIters.length > 0 ? "good" : "bad"
  } else if (promotedSkill) {
    const seeds = promotedSkill.verified_seeds?.length ?? 0
    reliabilityHeadline = seeds > 0 ? `${seeds}/${seeds}` : "Verified"
    reliabilitySub = seeds > 0 ? `verified seed${seeds === 1 ? "" : "s"} · 0 eval LLM` : "promoted skill"
    reliabilityTone = "good"
  }

  // 3. Cycle time & speedup
  const bestWall = bestIter?.execution?.wall_s
  const baseWall = firstExecuted?.execution?.wall_s
  const speedup = bestIter && firstExecuted && bestIter.iter_index !== firstExecuted.iter_index
    ? pctDelta(baseWall, bestWall)
    : evo.step_value_summary.optimized_speedup_pct != null
      ? `${evo.step_value_summary.optimized_speedup_pct >= 0 ? "-" : "+"}${Math.abs(evo.step_value_summary.optimized_speedup_pct)}%`
      : null
  const bestCalls = bestIter?.execution?.methods?.length
  const totalMcpMs = bestIter?.execution?.profile?.total_mcp_ms

  // 4. Safety & deployment readiness
  const anyDup = executedIters.some((it) => it.execution?.duplicate_non_idempotent)
  const latestRefusals = bestIter?.execution?.limit_refusals?.length ?? 0
  const reconciledCount = executedIters.filter(
    (it) => it.execution?.unknown_events_observed && it.execution?.queried_after_unknown
  ).length
  const safetyTone: "good" | "warn" | "bad" | "neutral" = anyDup
    ? "bad"
    : latestRefusals > 0
      ? "warn"
      : executedIters.length > 0 || promotedSkill
        ? "good"
        : "neutral"

  const safetyHeadline = anyDup
    ? "Dup actuation"
    : executedIters.length > 0
      ? `0 dup · ${latestRefusals} ref`
      : promotedSkill
        ? "0-LLM ready"
        : "No runs yet"

  const safetySub = anyDup
    ? "Duplicate non-idempotent call"
    : reconciledCount > 0
      ? `${reconciledCount} unknown receipt reconciled`
      : promotedSkill
        ? "Deterministic Python · open skill"
        : bestIter?.promotion
          ? "Promoted to verified_main"
          : "AST + SQLite WAL guarded"

  const skillLink = promotedSkill ? "/skills/" + encodeURIComponent(promotedSkill.skill_py_path) : undefined

  return (
    <div aria-label="Performance scorecard" className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 tabular-nums">
      {/* 1. Goal Precision / Spec Margin */}
      <div
        className={`min-w-0 rounded-md border px-2.5 py-1.5 ${
          metric
            ? metric.withinSpec
              ? "border-success/30 bg-success/5"
              : "border-destructive/30 bg-destructive/5"
            : bestIter?.execution
              ? bestIter.execution.task_passed
                ? "border-success/30 bg-success/5"
                : "border-destructive/30 bg-destructive/5"
              : "border-border bg-card/60"
        }`}
      >
        <div className="flex items-center justify-between gap-1 text-2xs text-muted-foreground">
          <span className="truncate capitalize">{metric ? metric.label : "Goal accuracy"}</span>
          {fromExistingSkill && <span className="shrink-0 font-mono text-2xs opacity-80">saved</span>}
        </div>
        <div className="mt-0.5 flex items-baseline gap-1 font-mono">
          <span className="text-sm font-semibold text-foreground">
            {metric
              ? `${metric.value} ${metric.unit}`
              : bestIter?.execution
                ? bestIter.execution.task_passed
                  ? "Pass"
                  : "Fail"
                : "—"}
          </span>
        </div>
        {metric && metric.limit !== undefined ? (
          <div className="mt-1 space-y-0.5">
            <div className="h-1 w-full overflow-hidden rounded-full bg-secondary">
              <div
                className={`h-full rounded-full ${metric.withinSpec ? "bg-success" : "bg-destructive"}`}
                style={{ width: `${metric.fillPct}%` }}
              />
            </div>
            <p className="truncate font-mono text-2xs text-muted-foreground" title={metric.marginText}>
              {metric.marginText}
            </p>
          </div>
        ) : (
          <p className="mt-0.5 truncate font-mono text-2xs text-muted-foreground">
            {bestIter?.execution?.verify_result?.detail || (evo.busy ? `Evaluating · ${elapsedSec}s` : "Unmeasured")}
          </p>
        )}
      </div>

      {/* 2. Reliability */}
      <div
        className={`min-w-0 rounded-md border px-2.5 py-1.5 ${
          reliabilityTone === "good"
            ? "border-success/30 bg-success/5"
            : reliabilityTone === "bad"
              ? "border-destructive/30 bg-destructive/5"
              : "border-border bg-card/60"
        }`}
      >
        <div className="flex items-center justify-between gap-1 text-2xs text-muted-foreground">
          <span className="truncate">Reliability</span>
          {evo.busy && <span className="status-dot shrink-0" data-busy={true} title={`Active · ${elapsedSec}s`} aria-hidden />}
        </div>
        <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">{reliabilityHeadline}</div>
        <p className="mt-0.5 truncate font-mono text-2xs text-muted-foreground" title={reliabilitySub}>
          {reliabilitySub}
        </p>
      </div>

      {/* 3. Cycle Time */}
      <div className="min-w-0 rounded-md border border-border bg-card/60 px-2.5 py-1.5">
        <div className="flex items-center justify-between gap-1 text-2xs text-muted-foreground">
          <span className="truncate">Cycle time</span>
          {speedup && (
            <span
              className={`shrink-0 font-mono text-2xs font-medium ${
                speedup.startsWith("-") ? "text-success" : "text-warning"
              }`}
            >
              {speedup}
            </span>
          )}
        </div>
        <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">
          {typeof bestWall === "number"
            ? `${bestWall.toFixed(1)}s`
            : multiseed
              ? `${multiseed.p50_s}s`
              : evo.busy
                ? `${elapsedSec}s`
                : "—"}
        </div>
        <p className="mt-0.5 truncate font-mono text-2xs text-muted-foreground">
          {bestCalls != null
            ? `${bestCalls} MCP calls${totalMcpMs ? ` · ${Math.round(totalMcpMs)}ms` : ""}`
            : promotedSkill
              ? "0 eval LLM calls"
              : evo.busy
                ? "Running live…"
                : "Not measured"}
        </p>
      </div>

      {/* 4. Safety & Deployment */}
      {(() => {
        const card = (
          <div
            className={`min-w-0 rounded-md border px-2.5 py-1.5 transition-colors ${
              safetyTone === "bad"
                ? "border-destructive/30 bg-destructive/5"
                : safetyTone === "warn"
                  ? "border-warning/35 bg-warning/5"
                  : safetyTone === "good"
                    ? "border-success/30 bg-success/5"
                    : "border-border bg-card/60"
            } ${skillLink ? "hover:bg-accent/60" : ""}`}
          >
            <div className="flex items-center justify-between gap-1 text-2xs text-muted-foreground">
              <span className="truncate">Safety &amp; skill</span>
              {skillLink && <IconArrowRight size={11} className="shrink-0 text-primary" aria-hidden />}
            </div>
            <div className="mt-0.5 truncate font-mono text-sm font-semibold text-foreground">
              {safetyHeadline}
            </div>
            <p className="mt-0.5 truncate font-mono text-2xs text-muted-foreground" title={safetySub}>
              {safetySub}
            </p>
          </div>
        )
        return skillLink ? (
          <Link to={skillLink} className="block min-w-0" title="Open and replay promoted 0-LLM skill">
            {card}
          </Link>
        ) : (
          card
        )
      })()}
    </div>
  )
}

interface MetricPoint {
  iterIndex: number
  value: number
  passed: boolean
  label: string
}

function MetricSparkline({
  title,
  unit,
  points,
  limit,
  direction = "lower",
  selectedIterIndex,
  onSelect,
}: {
  title: string
  unit: string
  points: MetricPoint[]
  limit?: number
  direction?: "lower" | "higher"
  selectedIterIndex?: number
  onSelect: (iterIndex: number) => void
}) {
  if (!points.length) return null
  const W = 220
  const H = 64
  const padX = 16
  const padY = 10
  const allValues = limit !== undefined ? [...points.map((p) => p.value), limit] : points.map((p) => p.value)
  const rawMax = Math.max(...allValues, 0.1)
  const rawMin = Math.min(...allValues, 0)
  const span = Math.max(0.1, rawMax - rawMin)
  const yFor = (v: number) => H - padY - ((v - rawMin) / span) * (H - padY * 2)
  const xFor = (i: number) =>
    points.length === 1 ? W / 2 : padX + (i / (points.length - 1)) * (W - padX * 2)

  const polyline = points.map((p, i) => `${xFor(i).toFixed(1)},${yFor(p.value).toFixed(1)}`).join(" ")
  const latest = points[points.length - 1]
  const first = points[0]
  const delta = points.length > 1 ? pctDelta(first.value, latest.value) : null
  const deltaIsGood = delta ? (direction === "lower" ? delta.startsWith("-") : delta.startsWith("+")) : false

  return (
    <div className="rounded-md border bg-muted/30 px-2.5 py-1.5">
      <div className="flex items-center justify-between gap-2 text-2xs tabular-nums">
        <span className="font-medium capitalize text-foreground">{title}</span>
        <span className="font-mono text-muted-foreground">
          <strong className="font-medium text-foreground">
            {latest.value}
            {unit}
          </strong>
          {limit !== undefined ? ` / ${limit}${unit}` : ""}
          {delta && (
            <span className={deltaIsGood ? " text-success" : " text-warning"}> ({delta})</span>
          )}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="mt-1 h-16 w-full overflow-visible"
        role="img"
        aria-label={`${title} across revisions`}
      >
        {limit !== undefined && (
          <g>
            <line
              x1={padX - 4}
              x2={W - padX + 4}
              y1={yFor(limit)}
              y2={yFor(limit)}
              stroke="var(--warning)"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.75"
            />
            <text
              x={W - padX + 4}
              y={Math.max(9, yFor(limit) - 3)}
              textAnchor="end"
              fill="var(--warning)"
              fontSize="8.5"
              fontFamily="var(--font-mono)"
            >
              spec {limit}
              {unit}
            </text>
          </g>
        )}
        {points.length > 1 && (
          <polyline
            fill="none"
            stroke="var(--primary)"
            strokeWidth="1.75"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={polyline}
          />
        )}
        {points.map((p, i) => {
          const cx = xFor(i)
          const cy = yFor(p.value)
          const selected = p.iterIndex === selectedIterIndex
          const fill = p.passed ? "var(--success)" : "var(--destructive)"
          return (
            <g
              key={p.iterIndex}
              className="cursor-pointer"
              onClick={() => onSelect(p.iterIndex)}
            >
              <title>{`Rev ${p.iterIndex}: ${p.value}${unit} (${p.passed ? "Pass" : "Fail"})`}</title>
              {selected && <circle cx={cx} cy={cy} r="6.5" fill={fill} opacity="0.22" />}
              <circle cx={cx} cy={cy} r="3.5" fill={fill} stroke="var(--card)" strokeWidth="1.25" />
              <text
                x={cx}
                y={H - 1}
                textAnchor="middle"
                fill="var(--muted-foreground)"
                fontSize="8"
                fontFamily="var(--font-mono)"
              >
                R{p.iterIndex}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export function PerformanceConvergence({
  evo,
  selectedIterIndex,
  onSelectIter,
  elapsedSec,
}: {
  evo: Evolution
  selectedIterIndex?: number
  onSelectIter: (iterIndex: number) => void
  elapsedSec: number
}) {
  const iters = evo.iterations ?? []
  const multiseed = evo.step_value_summary.last_multiseed
  const pendingLlm = evo.pending_llm_call ?? null

  if (!iters.length && !evo.busy) return null

  const goalPoints: MetricPoint[] = []
  let goalTitle = ""
  let goalUnit = ""
  let goalLimit: number | undefined
  let goalDirection: "lower" | "higher" = "lower"
  const wallPoints: MetricPoint[] = []

  for (const item of iters) {
    const exec = item.execution
    if (!exec) continue
    const m = extractPrimaryMetric(exec.verify_result?.metrics, exec.task_passed)
    if (m) {
      if (!goalTitle) {
        goalTitle = m.label
        goalUnit = m.unit
        goalLimit = m.limit
        goalDirection = m.direction
      }
      if (m.label === goalTitle) {
        goalPoints.push({
          iterIndex: item.iter_index,
          value: m.value,
          passed: exec.task_passed,
          label: `Rev ${item.iter_index}`,
        })
      }
    }
    if (typeof exec.wall_s === "number") {
      wallPoints.push({
        iterIndex: item.iter_index,
        value: Number(exec.wall_s.toFixed(1)),
        passed: exec.task_passed,
        label: `Rev ${item.iter_index}`,
      })
    }
  }

  let prevWallS: number | undefined
  const showCharts = goalPoints.length > 0 || wallPoints.length > 0

  return (
    <section
      aria-label="Iteration performance progression"
      className="rounded-lg border bg-card px-3 py-2 space-y-2"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-xs font-semibold text-foreground">
          Performance across iterations
        </h2>
        <span className="font-mono text-2xs text-muted-foreground tabular-nums">
          {iters.length
            ? `${iters.filter((i) => i.execution?.task_passed).length}/${iters.length} passing`
            : `Running · ${elapsedSec}s`}
        </span>
      </div>

      {showCharts && (
        <div className={`grid gap-2 ${goalPoints.length > 0 && wallPoints.length > 0 ? "sm:grid-cols-2" : "grid-cols-1"}`}>
          {goalPoints.length > 0 && (
            <MetricSparkline
              title={goalTitle}
              unit={goalUnit}
              points={goalPoints}
              limit={goalLimit}
              direction={goalDirection}
              selectedIterIndex={selectedIterIndex}
              onSelect={onSelectIter}
            />
          )}
          {wallPoints.length > 0 && (
            <MetricSparkline
              title="Cycle time"
              unit="s"
              points={wallPoints}
              selectedIterIndex={selectedIterIndex}
              onSelect={onSelectIter}
            />
          )}
        </div>
      )}

      <ol className="divide-y rounded-md border bg-card/50">
        {iters.map((item) => {
          const exec = item.execution
          const astBlocked = item.ast_check?.compliant === false
          const passed = Boolean(exec?.task_passed)
          const failed = Boolean(exec && !exec.task_passed) || astBlocked
          const isSelected = item.iter_index === selectedIterIndex
          const counts = diffCounts(item.unified_diff)
          const wallS = typeof exec?.wall_s === "number" ? exec.wall_s : undefined
          const wallDelta = pctDelta(prevWallS, wallS)
          if (wallS != null) prevWallS = wallS
          const calls = exec?.methods?.length
          const refusals = exec?.limit_refusals?.length ?? 0
          const reconciled = Boolean(exec?.unknown_events_observed && exec?.queried_after_unknown)
          const m = exec ? extractPrimaryMetric(exec.verify_result?.metrics, exec.task_passed) : null
          const attr = item.attribution
          const verifyDetail = exec?.verify_result?.detail

          const diagnosis = astBlocked
            ? `AST blocked: ${item.ast_check?.violations?.[0] || "sandbox policy violation"}`
            : failed
              ? [
                  attr?.layer && attr.layer !== "none" ? `${attr.layer}/${attr.code || "error"}` : null,
                  attr?.summary || verifyDetail || exec?.runtime_error,
                ]
                  .filter(Boolean)
                  .join(" — ")
              : passed
                ? verifyDetail || item.pareto_decision?.detail || "Meets task verifier"
                : "Compiled draft · awaiting execution"

          return (
            <li key={item.iter_index}>
              <button
                type="button"
                aria-current={isSelected ? "step" : undefined}
                onClick={() => onSelectIter(item.iter_index)}
                className={`w-full px-2.5 py-1.5 text-left transition-colors ${
                  isSelected ? "bg-accent/70" : "hover:bg-muted/60"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-xs tabular-nums">
                  {/* Lead with PERFORMANCE outcome */}
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span
                      className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.25 font-mono text-2xs font-semibold ${
                        passed
                          ? "bg-success/15 text-foreground ring-1 ring-success/35"
                          : astBlocked
                            ? "bg-warning/15 text-foreground ring-1 ring-warning/40"
                            : failed
                              ? "bg-destructive/15 text-destructive ring-1 ring-destructive/30"
                              : "bg-secondary text-secondary-foreground"
                      }`}
                    >
                      {passed ? (
                        <IconCheck size={10} aria-hidden />
                      ) : astBlocked ? (
                        <IconAlertTriangle size={10} aria-hidden />
                      ) : failed ? (
                        <IconX size={10} aria-hidden />
                      ) : null}
                      {passed ? "Pass" : astBlocked ? "AST blocked" : failed ? "Fail" : "Draft"}
                    </span>

                    {m && (
                      <span className="font-mono font-semibold text-foreground">
                        {m.value} {m.unit}
                        {m.limit !== undefined && (
                          <span className="font-normal text-2xs text-muted-foreground">
                            {" "}
                            / {m.direction === "lower" ? "≤" : "≥"}
                            {m.limit}
                          </span>
                        )}
                      </span>
                    )}

                    {wallS != null && (
                      <span className="font-mono text-2xs text-foreground">
                        {wallS.toFixed(1)}s
                        {wallDelta && (
                          <span className={wallDelta.startsWith("-") ? " font-medium text-success" : " text-warning"}>
                            {" "}
                            ({wallDelta})
                          </span>
                        )}
                      </span>
                    )}

                    {calls != null && (
                      <span className="font-mono text-2xs text-muted-foreground">{calls} calls</span>
                    )}

                    {refusals > 0 && (
                      <span className="rounded bg-warning/15 px-1 py-0.25 font-mono text-2xs text-foreground">
                        {refusals} ref
                      </span>
                    )}
                    {exec?.duplicate_non_idempotent && (
                      <span className="rounded bg-destructive/15 px-1 py-0.25 font-mono text-2xs font-medium text-destructive">
                        dup
                      </span>
                    )}
                    {reconciled && (
                      <span className="inline-flex items-center gap-0.5 rounded bg-warning/15 px-1 py-0.25 font-mono text-2xs text-foreground">
                        <IconLock size={10} aria-hidden />
                        reconciled
                      </span>
                    )}
                    {item.pareto_decision && (
                      <span className="tag">{item.pareto_decision.accepted ? "Accepted" : "Declined"}</span>
                    )}
                    {item.promotion && (
                      <span className="inline-flex items-center gap-0.5 rounded bg-primary/15 px-1.5 py-0.25 font-mono text-2xs font-medium text-foreground">
                        <IconShieldCheck size={10} aria-hidden />
                        Promoted
                      </span>
                    )}
                  </div>

                  {/* Secondary process metadata on the right */}
                  <div className="flex items-center gap-1.5 font-mono text-2xs text-muted-foreground">
                    <span>
                      Rev {item.iter_index} · {originLabel(item.origin)}
                    </span>
                    {counts && (
                      <span>
                        <span className="text-success">+{counts.added}</span>{" "}
                        <span className="text-destructive">-{counts.removed}</span>
                      </span>
                    )}
                  </div>
                </div>
                {diagnosis && (
                  <p className="mt-0.5 line-clamp-1 text-2xs text-muted-foreground" title={diagnosis}>
                    {diagnosis}
                  </p>
                )}
              </button>
            </li>
          )
        })}

        {multiseed && (
          <li className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 text-xs tabular-nums">
            <div className="flex items-center gap-1.5">
              <span
                className={`rounded px-1.5 py-0.25 font-mono text-2xs font-semibold ${
                  multiseed.passed_seeds.length === multiseed.seeds.length
                    ? "bg-success/15 text-foreground ring-1 ring-success/35"
                    : "bg-warning/15 text-foreground ring-1 ring-warning/40"
                }`}
              >
                {multiseed.passed_seeds.length}/{multiseed.seeds.length} seeds (
                {Math.round((multiseed.passed_seeds.length / Math.max(1, multiseed.seeds.length)) * 100)}%)
              </span>
              <span className="font-mono text-2xs text-foreground">
                p50 {multiseed.p50_s}s · p95 {multiseed.p95_s}s
              </span>
            </div>
            <span className="font-mono text-2xs text-muted-foreground">Multi-seed validation</span>
          </li>
        )}

        {evo.busy && (
          <li className="flex flex-wrap items-center justify-between gap-2 bg-primary/5 px-2.5 py-1.5 text-xs tabular-nums">
            <div className="inline-flex min-w-0 items-center gap-1.5">
              <span className="status-dot shrink-0" data-busy={true} aria-hidden />
              <span className="truncate font-medium text-foreground">
                {pendingLlm
                  ? `Evaluating next revision · ${originLabel(pendingLlm.origin || "synthesis")} (Call #${pendingLlm.call_id})`
                  : evo.busy_detail || evo.phase || "Evaluating…"}
              </span>
              <span className="shrink-0 font-mono text-2xs text-muted-foreground">{elapsedSec}s</span>
            </div>
            {pendingLlm && (
              <Link
                to={`/diagnostics?model=${pendingLlm.call_id}`}
                className="shrink-0 font-mono text-2xs text-primary hover:underline"
              >
                Prompt →
              </Link>
            )}
          </li>
        )}
      </ol>
    </section>
  )
}
