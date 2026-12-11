import { lazy, Suspense, useEffect, useState } from "react"
import { Navigate, useNavigate, useSearchParams } from "react-router"
import { LoadingState } from "../../components/loading-state"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../../components/ui/tabs"
import { prefetchRead, useRead } from "../../lib/api"
import type { BenchmarksOverview } from "../../lib/v2-types"
import { useWorkspace } from "../../workspace"
import {
  ArchiveSummaries,
  BenchmarkComparator,
  CoverageTable,
  pickDefaultTask,
  type CoverageRow,
  type Suite,
} from "./ArchivedSuitesPanel"
import { EpisodeReplayViewer } from "./EpisodeReplayViewer"
import { LeaderboardsOverviewPanel } from "./LeaderboardsOverviewPanel"
import { UnifiedTestLedgerPanel } from "./UnifiedTestLedgerPanel"

const ReviewRounds = lazy(() => import("../../components/review-rounds"))

const ARCHIVE_SUBVIEWS = [
  { id: "summaries", label: "M1 Suite Summaries" },
  { id: "archive", label: "Policy Source Diff" },
  { id: "coverage", label: "Embodiment Coverage" },
  { id: "reviews", label: "Review Rounds" },
] as const

type ArchiveSubviewId = (typeof ARCHIVE_SUBVIEWS)[number]["id"]

export function BenchmarksPage() {
  const { revision, command, wsRoute } = useWorkspace()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const rawView = params.get("view") || "leaderboards"
  const replayTarget = params.get("target") || ""
  const ledgerSuite = params.get("suite") || "ALL"
  const [selection, select] = useState<CoverageRow>()

  const isArchiveGroup = (ARCHIVE_SUBVIEWS as readonly { id: string }[]).some((s) => s.id === rawView)
  const primaryTab = isArchiveGroup
    ? "archives"
    : rawView === "ledger" || rawView === "replay"
      ? rawView
      : "leaderboards"
  const archiveSubview: ArchiveSubviewId = isArchiveGroup ? (rawView as ArchiveSubviewId) : "summaries"

  const overviewRead = useRead<BenchmarksOverview>("benchmarks/overview", revision, 0, undefined, {
    staleTime: 15_000,
  })
  const result = useRead<{
    rax_matrix: CoverageRow[]
    experiment_catalog: Record<string, Suite>
    active_id: string
  }>("embodiments", revision, 0, undefined, { staleTime: 30_000 })

  const experimentCatalog = result?.data?.experiment_catalog
  useEffect(() => {
    if (!experimentCatalog) return
    const suiteKey = experimentCatalog.libero_spatial ? "libero_spatial" : Object.keys(experimentCatalog)[0] || ""
    const suite = experimentCatalog[suiteKey]
    if (!suite) return
    const left = (suite.methods.includes(suite.default_left) ? suite.default_left : suite.methods[0]) || ""
    const right = (suite.methods.includes(suite.default_right) ? suite.default_right : suite.methods[1] ?? suite.methods[0]) || ""
    const task = pickDefaultTask(suite, left, right)
    if (suiteKey && task && left && right) {
      prefetchRead("compare/policy?" + new URLSearchParams({ suite: suiteKey, task, left, right }), undefined, 300_000)
    }
  }, [experimentCatalog])

  const runsCount = overviewRead?.data?.test_runs?.length ?? 0
  const bundlesCount = overviewRead?.data?.replay_bundles?.length ?? 0

  if (rawView === "hosts") return <Navigate replace to={wsRoute("/settings/hosts")} />

  return (
    <>
      <h1 className="sr-only">Benchmarks</h1>
      <section className="min-w-0 space-y-2.5">
        {result?.error && (
          <p role="alert" className="notice notice-error">
            {result.error}
          </p>
        )}
        <Tabs
          value={primaryTab}
          onValueChange={(nextTab) => {
            if (nextTab === "archives") setParams({ view: "summaries" })
            else if (nextTab === "replay" && replayTarget) setParams({ view: "replay", target: replayTarget })
            else setParams({ view: nextTab })
          }}
        >
          <div className="flex flex-wrap items-center gap-1.5">
            <TabsList aria-label="Benchmark views" className="h-auto max-w-full flex-wrap justify-start">
              <TabsTrigger value="leaderboards" className="text-xs">
                Standing
              </TabsTrigger>
              <TabsTrigger value="ledger" className="text-xs">
                Unified Test Ledger{runsCount ? ` (${runsCount})` : ""}
              </TabsTrigger>
              <TabsTrigger value="replay" className="text-xs">
                Receipt Replay{bundlesCount ? ` (${bundlesCount})` : ""}
              </TabsTrigger>
              <TabsTrigger value="archives" className="text-xs">
                History
              </TabsTrigger>
            </TabsList>
          </div>

          <TabsContent value="leaderboards" className="mt-2.5">
            <LeaderboardsOverviewPanel
              overview={overviewRead?.data}
              loading={!overviewRead}
              onOpenReplay={(target) =>
                setParams({ view: "replay", target: target.replace(/^receipt:benchmarks\/receipts\//, "receipt:") })
              }
              onOpenLedger={(suite) => setParams({ view: "ledger", ...(suite && suite !== "ALL" ? { suite } : {}) })}
            />
          </TabsContent>

          <TabsContent value="ledger" className="mt-2.5">
            <UnifiedTestLedgerPanel
              key={ledgerSuite}
              runs={overviewRead?.data?.test_runs ?? []}
              initialSuite={ledgerSuite}
              onInspectReceipt={(target) => setParams({ view: "replay", target })}
            />
          </TabsContent>

          <TabsContent value="replay" className="mt-2.5">
            <EpisodeReplayViewer
              overview={overviewRead?.data}
              selectedTarget={replayTarget}
              onSelectTarget={(target) => setParams({ view: "replay", target })}
            />
          </TabsContent>

          <TabsContent value="archives" className="mt-2.5 space-y-2.5">
            <div className="flex flex-wrap items-center gap-1 rounded-lg border bg-muted/45 p-1 text-xs" role="group" aria-label="Archive subviews">
              {ARCHIVE_SUBVIEWS.map((sv) => (
                <button
                  key={sv.id}
                  type="button"
                  aria-pressed={archiveSubview === sv.id}
                  onClick={() => setParams({ view: sv.id })}
                  className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                    archiveSubview === sv.id
                      ? "bg-card text-foreground shadow-xs ring-1 ring-border"
                      : "text-muted-foreground hover:bg-muted hover:text-foreground"
                  }`}
                >
                  {sv.label}
                </button>
              ))}
            </div>

            {archiveSubview === "summaries" && <ArchiveSummaries />}
            {archiveSubview === "archive" &&
              (result?.data ? (
                <BenchmarkComparator
                  key={selection?.action_target}
                  catalog={result.data.experiment_catalog}
                  initialSuite={selection?.action_type === "compare" ? selection.action_target : undefined}
                />
              ) : (
                !result && <LoadingState label="Loading benchmarks" />
              ))}
            {archiveSubview === "coverage" &&
              (result?.data ? (
                <CoverageTable
                  rows={result.data.rax_matrix}
                  active={result.data.active_id}
                  onSelect={(row) => {
                    if (row.action_type === "switch") {
                      void command("embodiment/switch", { target_id: row.action_target }).then(() => navigate("/skills"))
                      return
                    }
                    select(row)
                    if (row.action_type === "compare") setParams({ view: "archive" })
                    else navigate(wsRoute("/settings/hosts"))
                  }}
                />
              ) : (
                !result && <LoadingState label="Loading benchmarks" />
              ))}
            {archiveSubview === "reviews" && (
              <Suspense fallback={<LoadingState label="Loading review rounds" />}>
                <ReviewRounds />
              </Suspense>
            )}
          </TabsContent>
        </Tabs>
      </section>
    </>
  )
}
