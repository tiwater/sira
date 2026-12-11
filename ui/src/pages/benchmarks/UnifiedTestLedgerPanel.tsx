import { useState } from "react"
import { IconCheck, IconCopy, IconPlayerPlay, IconTerminal2 } from "@tabler/icons-react"
import { EmptyState } from "../../components/empty-state"
import { EvidenceBadge } from "../../components/evidence-badge"
import { Button } from "../../components/ui/button"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../../components/ui/hover-card"
import { Input } from "../../components/ui/input"
import { SimpleTooltip } from "../../components/ui/tooltip"
import type { BenchmarkTestRunRow } from "../../lib/v2-types"

const CLI_EXAMPLE = `python3 tools/record_benchmark_run.py \\
  --suite LADDER \\
  --track "SimplerEnv Lite" \\
  --scope full_frozen \\
  --version "v2.7" \\
  --es-version "4.10.1" \\
  --metric-name "Official SR (%)" \\
  --score 91.7 --passed 44 --total 48 \\
  --receipt benchmarks/receipts/ladder-simpler-long/<summary>.json \\
  --notes "0 online LLM, 0 SFC"`

function scopeLabel(scope: string) {
  if (scope === "full_frozen") return "Frozen"
  if (scope === "partial_unseen") return "Partial"
  if (scope === "diagnostic") return "Diag"
  return scope
}

function scopeTone(scope: string) {
  if (scope === "full_frozen") return "border-success/35 bg-success/12 text-success"
  if (scope === "partial_unseen") return "border-info/35 bg-info/12 text-info"
  return "border-warning/35 bg-warning/12 text-warning"
}

export function UnifiedTestLedgerPanel({
  runs,
  initialSuite = "ALL",
  onInspectReceipt,
}: {
  runs: BenchmarkTestRunRow[]
  initialSuite?: string
  onInspectReceipt: (target: string) => void
}) {
  const [suiteFilter, setSuiteFilter] = useState(initialSuite || "ALL")
  const [scopeFilter, setScopeFilter] = useState("ALL")
  const [search, setSearch] = useState("")
  const [copied, setCopied] = useState(false)

  const suites = ["ALL", ...new Set(runs.map((r) => r.suite))]
  const q = search.trim().toLowerCase()
  const filtered = runs.filter((r) => {
    if (suiteFilter !== "ALL" && r.suite !== suiteFilter) return false
    if (scopeFilter !== "ALL" && r.scope !== scopeFilter) return false
    if (!q) return true
    return `${r.suite} ${r.track} ${r.sira_version} ${r.evidencescene_version || ""} ${r.notes || ""} ${r.receipt_path}`
      .toLowerCase()
      .includes(q)
  })

  const fullCount = runs.filter((r) => r.scope === "full_frozen").length
  const partialCount = runs.filter((r) => r.scope === "partial_unseen").length
  const diagCount = runs.filter((r) => r.scope === "diagnostic").length
  const latestUtc = runs[0]?.recorded_utc?.slice(0, 16).replace("T", " ") || "—"

  return (
    <section aria-label="Unified benchmark test ledger" className="space-y-2.5 text-xs">
      {/* 1. Compact KPI Summary Strip */}
      <div className="grid gap-2 tabular-nums sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border bg-card px-3 py-2">
          <div className="text-2xs text-muted-foreground">Recorded Runs</div>
          <div className="mt-0.5 flex items-baseline justify-between gap-2">
            <span className="font-mono text-base font-bold text-foreground">{runs.length}</span>
            <span className="truncate font-mono text-2xs text-muted-foreground">benchmarks/receipts/test-runs.jsonl</span>
          </div>
        </div>
        <SimpleTooltip content="Full-suite frozen local evaluation sweeps">
          <div className="cursor-default rounded-lg border bg-card px-3 py-2">
            <div className="text-2xs text-muted-foreground">Full Frozen</div>
            <div className="mt-0.5 font-mono text-base font-bold text-success">{fullCount}</div>
          </div>
        </SimpleTooltip>
        <SimpleTooltip content="Lite/unseen splits and diagnostic gates (non-full-suite)">
          <div className="cursor-default rounded-lg border bg-card px-3 py-2">
            <div className="text-2xs text-muted-foreground">Partial / Diag</div>
            <div className="mt-0.5 font-mono text-base font-bold text-foreground">
              {partialCount} <span className="text-2xs font-normal text-muted-foreground">partial ·</span> {diagCount}{" "}
              <span className="text-2xs font-normal text-muted-foreground">diag</span>
            </div>
          </div>
        </SimpleTooltip>
        <div className="rounded-lg border bg-card px-3 py-2">
          <div className="text-2xs text-muted-foreground">Latest (UTC)</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">{latestUtc}</div>
        </div>
      </div>

      {/* 2. Recording CLI Protocol */}
      <details className="rounded-lg border bg-card px-3 py-2">
        <summary className="flex cursor-pointer items-center justify-between gap-2 font-medium text-foreground">
          <span className="inline-flex items-center gap-1.5">
            <IconTerminal2 size={14} className="text-primary" aria-hidden />
            <span>Record Run CLI</span>
          </span>
          <span className="font-mono text-2xs text-muted-foreground">tools/record_benchmark_run.py</span>
        </summary>
        <div className="relative mt-2">
          <pre className="overflow-x-auto rounded-md bg-muted/60 p-2.5 font-mono text-2xs text-foreground">
            {CLI_EXAMPLE}
          </pre>
          <Button
            type="button"
            size="xs"
            variant="outline"
            className="absolute top-1.5 right-1.5 h-6 px-2 text-2xs"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(CLI_EXAMPLE)
                setCopied(true)
                setTimeout(() => setCopied(false), 1500)
              } catch {}
            }}
          >
            {copied ? <IconCheck size={11} /> : <IconCopy size={11} />}
            {copied ? "Copied" : "Copy"}
          </Button>
        </div>
      </details>

      {/* 3. Filter & Search Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-card p-2">
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter ledger by suite">
          {suites.map((s) => (
            <button
              key={s}
              type="button"
              aria-pressed={suiteFilter === s}
              onClick={() => setSuiteFilter(s)}
              className={`rounded-md px-2 py-1 font-mono text-2xs transition-colors ${
                suiteFilter === s
                  ? "bg-primary font-semibold text-primary-foreground"
                  : "bg-muted text-muted-foreground hover:text-foreground"
              }`}
            >
              {s === "ALL" ? `All (${runs.length})` : s}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="flex gap-1" role="group" aria-label="Filter ledger by scope">
            {[
              { id: "ALL", label: "All" },
              { id: "full_frozen", label: "Frozen" },
              { id: "partial_unseen", label: "Partial" },
              { id: "diagnostic", label: "Diag" },
            ].map((sc) => (
              <button
                key={sc.id}
                type="button"
                aria-pressed={scopeFilter === sc.id}
                onClick={() => setScopeFilter(sc.id)}
                className={`rounded px-2 py-1 text-2xs ${
                  scopeFilter === sc.id ? "bg-secondary font-semibold text-foreground" : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {sc.label}
              </button>
            ))}
          </div>
          <Input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter runs…"
            aria-label="Search test runs"
            className="h-7 w-44 text-xs"
          />
        </div>
      </div>

      {/* 4. Clean Single-Row Chronological Test Runs Table */}
      {filtered.length === 0 ? (
        <EmptyState compact message="No test runs match the active filters." />
      ) : (
        <div className="overflow-x-auto rounded-lg border bg-card">
          <table className="w-full min-w-[52rem] text-left text-xs tabular-nums">
            <thead className="border-b bg-muted/55 text-2xs font-semibold tracking-wide text-muted-foreground uppercase">
              <tr>
                <th scope="col" className="px-2.5 py-2">UTC</th>
                <th scope="col" className="px-2.5 py-2">Suite &amp; Track</th>
                <th scope="col" className="px-2.5 py-2">Version</th>
                <th scope="col" className="px-2.5 py-2">Scope</th>
                <th scope="col" className="px-2.5 py-2 text-right">Sample</th>
                <th scope="col" className="px-2.5 py-2 text-right">Score</th>
                <th scope="col" className="px-2.5 py-2">Notes</th>
                <th scope="col" className="px-2.5 py-2 text-right">
                  <span className="sr-only">Inspect</span>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {filtered.map((row) => {
                const rel = row.receipt_path.replace(/^benchmarks\/receipts\//, "")
                const isPct = row.metric_name.includes("%")
                const sampleStr =
                  row.passed != null && row.total && row.total > 0
                    ? `${row.passed} / ${row.total}`
                    : row.passed != null
                      ? String(row.passed)
                      : row.total && row.total > 0
                        ? `n=${row.total}`
                        : "—"

                return (
                  <tr key={row.run_id} className="align-middle hover:bg-muted/25">
                    <td className="px-2.5 py-2 font-mono text-2xs whitespace-nowrap text-muted-foreground">
                      {row.recorded_utc.slice(0, 16).replace("T", " ")}
                    </td>
                    <td className="px-2.5 py-2 whitespace-nowrap">
                      <span className="font-semibold text-foreground">{row.suite}</span>
                      <span className="text-muted-foreground"> · {row.track}</span>
                    </td>
                    <td className="px-2.5 py-2 font-mono text-2xs">
                      <SimpleTooltip
                        content={`${row.sira_version}${row.evidencescene_version ? ` · ES ${row.evidencescene_version}` : ""}`}
                      >
                        <span className="inline-block max-w-44 cursor-default truncate text-foreground">
                          {row.sira_version}
                          {row.evidencescene_version ? ` · ES ${row.evidencescene_version}` : ""}
                        </span>
                      </SimpleTooltip>
                    </td>
                    <td className="px-2.5 py-2 whitespace-nowrap">
                      <div className="inline-flex items-center gap-1">
                        <span className={`inline-block rounded-full border px-1.5 py-0.5 font-mono text-[10px] ${scopeTone(row.scope)}`}>
                          {scopeLabel(row.scope)}
                        </span>
                        {row.evidence_source !== "simulator" && (
                          <EvidenceBadge source={row.evidence_source} compact />
                        )}
                      </div>
                    </td>
                    <td className="px-2.5 py-2 text-right font-mono text-2xs whitespace-nowrap text-muted-foreground">
                      {sampleStr}
                    </td>
                    <td className="px-2.5 py-2 text-right font-mono font-bold whitespace-nowrap text-primary">
                      <SimpleTooltip content={`${row.metric_name} · ${row.evidence_source}`}>
                        <span className="cursor-default">
                          {row.score.toFixed(1)}
                          {isPct ? "%" : ""}
                        </span>
                      </SimpleTooltip>
                    </td>
                    <td className="max-w-xs px-2.5 py-2 text-2xs text-muted-foreground">
                      {row.notes ? (
                        <HoverCard>
                          <HoverCardTrigger asChild>
                            <span className="block max-w-64 cursor-default truncate">{row.notes}</span>
                          </HoverCardTrigger>
                          <HoverCardContent align="end" className="w-88 space-y-1.5">
                            <div className="font-semibold text-foreground">
                              {row.suite} · {row.track}
                            </div>
                            <p className="text-2xs leading-relaxed text-muted-foreground">{row.notes}</p>
                            <div className="border-t pt-1 font-mono text-[10.5px] break-all text-muted-foreground">
                              {row.receipt_path}
                            </div>
                          </HoverCardContent>
                        </HoverCard>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td className="px-2.5 py-2 text-right whitespace-nowrap">
                      <SimpleTooltip content="Inspect receipt">
                        <Button
                          size="xs"
                          variant="ghost"
                          aria-label="Inspect"
                          className="h-6 px-2 text-2xs"
                          onClick={() => onInspectReceipt(`receipt:${rel}`)}
                        >
                          <IconPlayerPlay size={11} />
                        </Button>
                      </SimpleTooltip>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
