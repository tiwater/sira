import { useState } from "react"
import { IconExternalLink, IconEye, IconLayersLinked } from "@tabler/icons-react"
import { EvidenceBadge } from "../../components/evidence-badge"
import { LoadingState } from "../../components/loading-state"
import { HoverCard, HoverCardContent, HoverCardTrigger, InfoHoverCard } from "../../components/ui/hover-card"
import { SimpleTooltip } from "../../components/ui/tooltip"
import type { BenchmarksOverview, LeaderboardSummaryCard } from "../../lib/v2-types"
import { LeaderboardComparisonTable } from "./LeaderboardComparisonTable"
import { LeaderboardRadarSvg } from "./LeaderboardRadarSvg"

const FALLBACK_PLANES = [
  {
    plane: "Plane 1 · Robot driver",
    modules: ["RobotDriver", "URDF FK/IK", "limit_refusal", "command receipts"],
  },
  {
    plane: "Plane 2 · EvidenceScene",
    modules: ["Calibrated RGB-D", "cursor RobotState", "swept clearance", "unknown on occlusion"],
  },
  {
    plane: "Plane 3 · Canonical MCP",
    modules: ["SiraCanonicalMcpHost", "closed schemas", "0 manipulation macros"],
  },
  {
    plane: "Plane 4 · Governance",
    modules: ["Objective", "EvolutionEngine", "SQLite WAL", "0-LLM frozen execution"],
  },
] as const

const PAUSED_BOARDS = new Set(["robodojo", "robocasa365"])

function boardKey(value: string): string {
  return value.toLowerCase().replace(/[\s_-]/g, "")
}

function boardIsPaused(value: string): boolean {
  return PAUSED_BOARDS.has(boardKey(value))
}

const COMPARISON_EVIDENCE = [
  ["LIBERO-Spatial and Robosuite v4", "Development episodes on the same tasks, followed by held-out initial states.", "Task-specific development"],
  ["Blind LIBERO-Object", "Framework frozen before the suite. SIRA used 33 development model calls and 171 simulator resets on its ten tasks.", "Task-specific development"],
  ["CafeBench and Sim2Sim", "Known workflows used for repair, regression testing or target calibration.", "Known workflows"],
  ["RoboDojo Sweep vs ESI", "The SIRA pilot used a Sweep-trained ACT checkpoint on published layouts.", "Task-trained checkpoint"],
  ["Published RAX results vs SIRA", "Different observation interfaces and evaluation budgets. No shared sealed task set.", "Not tested (unmatched conditions)"],
] as const

const DEFAULT_PRIORITY_ORDER: Record<string, number> = {
  LADDER: 0,
  RoboColiseum: 1,
  RoboDojo: 2,
  RoboCasa365: 3,
}

function priorityRank(priority: string, boardId?: string): number {
  const m = priority.match(/\bP(\d)\b/i)
  if (m) return Number(m[1])
  return boardId && boardId in DEFAULT_PRIORITY_ORDER ? DEFAULT_PRIORITY_ORDER[boardId] : 9
}

function priorityTag(priority: string): string {
  const m = priority.match(/\b(P\d)\b/i)
  return m ? m[1].toUpperCase() : (priority.split("·")[0]?.trim() || "P-")
}

function BoardExecutiveCard({
  card,
  selected,
  onSelectBoard,
}: {
  card: LeaderboardSummaryCard
  selected: boolean
  onSelectBoard: () => void
}) {
  const priTag = priorityTag(card.priority)
  const priRest = card.priority.includes("·") ? card.priority.split("·").slice(1).join("·").trim() : ""
  const bullets = card.sira_stage
    .split(";")
    .map((s) => s.trim())
    .filter(Boolean)
  const cleanLeader = card.official_leader.replace(/^(?:Official\s*)?#1\s*/i, "").trim()

  return (
    <div
      onClick={onSelectBoard}
      className={`flex cursor-pointer flex-col justify-between gap-2 rounded-lg border bg-card p-3 text-xs transition-colors ${
        selected ? "border-primary ring-1 ring-primary/40" : "hover:border-primary/45"
      }`}
    >
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-1.5">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-2xs font-bold ${
                priTag === "P0"
                  ? "bg-primary text-primary-foreground"
                  : priTag === "P1"
                    ? "bg-info/25 text-foreground ring-1 ring-info/45"
                    : "bg-secondary text-secondary-foreground"
              }`}
            >
              {priTag}
            </span>
            <h3 className="truncate font-semibold text-foreground">{card.name}</h3>
            {boardIsPaused(card.id) && (
              <span className="shrink-0 rounded bg-secondary px-1.5 py-0.5 font-mono text-2xs text-secondary-foreground">
                Paused
              </span>
            )}
          </div>

          <div className="flex shrink-0 items-center gap-0.5">
            <InfoHoverCard ariaLabel={`${card.name} full stage details`} align="end" className="w-96 space-y-2">
              <div>
                <div className="font-semibold text-foreground">{card.name}</div>
                <div className="text-2xs text-muted-foreground">{card.official_metric}</div>
              </div>
              <div className="rounded bg-muted/55 px-2 py-1 text-2xs text-muted-foreground">
                <span className="font-mono font-semibold text-foreground">#1</span> {cleanLeader}
              </div>
              {bullets.length > 0 && (
                <ul className="space-y-1 text-2xs leading-relaxed text-foreground">
                  {bullets.map((b, idx) => (
                    <li key={idx} className="flex items-baseline gap-1.5">
                      <span aria-hidden className="text-primary">•</span>
                      <span className="min-w-0 flex-1">{b}</span>
                    </li>
                  ))}
                </ul>
              )}
            </InfoHoverCard>

            {card.official_url && (
              <SimpleTooltip content="Open external leaderboard">
                <a
                  href={card.official_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  aria-label={`${card.name} external link`}
                  onClick={(e) => e.stopPropagation()}
                  className="inline-flex size-5 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-primary"
                >
                  <IconExternalLink size={13} />
                </a>
              </SimpleTooltip>
            )}
          </div>
        </div>

        {priRest && <p className="truncate font-mono text-2xs text-primary">{priRest}</p>}

        <div className="truncate text-2xs text-muted-foreground">
          <span className="font-mono font-medium text-foreground/85">#1</span> {cleanLeader}
        </div>

        {bullets[0] && (
          <HoverCard>
            <HoverCardTrigger asChild>
              <p className="line-clamp-2 rounded-md bg-muted/45 px-2 py-1.5 text-2xs leading-relaxed text-foreground">
                {bullets[0]}
              </p>
            </HoverCardTrigger>
            {bullets.length > 1 && (
              <HoverCardContent align="start" className="w-96 space-y-1.5">
                <div className="font-semibold text-foreground">{card.id} Progress</div>
                <ul className="space-y-1 text-2xs leading-relaxed text-muted-foreground">
                  {bullets.map((b, idx) => (
                    <li key={idx} className="flex items-baseline gap-1.5">
                      <span aria-hidden className="text-primary">•</span>
                      <span className="min-w-0 flex-1">{b}</span>
                    </li>
                  ))}
                </ul>
              </HoverCardContent>
            )}
          </HoverCard>
        )}
      </div>

      <div className="flex items-center justify-between gap-2 border-t pt-1.5 font-mono text-2xs text-muted-foreground">
        <span className="truncate">{card.frozen_version}</span>
        <span className="shrink-0">{card.hardware.split("(")[0].trim()}</span>
      </div>
    </div>
  )
}

export function LeaderboardsOverviewPanel({
  overview,
  loading,
  onOpenReplay,
}: {
  overview?: BenchmarksOverview
  loading: boolean
  onOpenReplay: (target: string) => void
  onOpenLedger?: (suite: string) => void
}) {
  const [boardFilter, setBoardFilter] = useState<string>("ALL")
  const [showPaused, setShowPaused] = useState(false)
  const progress = overview?.leaderboard_progress
  const cards = [...(progress?.leaderboards_summary ?? [])].sort(
    (a, b) => priorityRank(a.priority, a.id) - priorityRank(b.priority, b.id)
  )
  const boardRankMap: Record<string, number> = {}
  const boardPriLabel: Record<string, string> = {}
  cards.forEach((c, idx) => {
    boardRankMap[c.id] = idx
    boardRankMap[c.id.toLowerCase()] = idx
    const tag = priorityTag(c.priority)
    boardPriLabel[c.id] = tag
    boardPriLabel[c.id.toLowerCase()] = tag
  })

  const rawAxes = progress?.axes ?? []
  const sortedAxes = [...rawAxes].sort((a, b) => {
    const ra = boardRankMap[a.group] ?? boardRankMap[a.group.toLowerCase()] ?? DEFAULT_PRIORITY_ORDER[a.group] ?? 9
    const rb = boardRankMap[b.group] ?? boardRankMap[b.group.toLowerCase()] ?? DEFAULT_PRIORITY_ORDER[b.group] ?? 9
    return ra - rb
  })
  const scopeAxes = showPaused ? sortedAxes : sortedAxes.filter((axis) => !boardIsPaused(axis.group))
  const visibleAxes =
    boardFilter === "ALL"
      ? scopeAxes
      : scopeAxes.filter((a) => a.group.toLowerCase() === boardFilter.toLowerCase())
  const visibleCards = showPaused ? cards : cards.filter((card) => !boardIsPaused(card.id) && !boardIsPaused(card.name))

  const overallRadar = overview?.radar_views?.overall_radar
  const rawOverallAxes = overallRadar?.axes?.length ? overallRadar.axes : sortedAxes
  const overallAxes = showPaused ? rawOverallAxes : rawOverallAxes.filter((axis) => !boardIsPaused(axis.group))
  const boardRadars = [...(overview?.radar_views?.board_radars ?? [])]
    .filter((board) => showPaused || !boardIsPaused(board.board_id))
    .sort(
    (a, b) =>
      (boardRankMap[a.board_id] ?? priorityRank(a.priority, a.board_id)) -
      (boardRankMap[b.board_id] ?? priorityRank(b.priority, b.board_id))
  )

  const planes = progress?.shared_core?.planes ?? FALLBACK_PLANES
  const orderedGroups = [...new Set(scopeAxes.map((a) => a.group))]
  const groups = ["ALL", ...orderedGroups]
  const stamp = (progress?.updated_at_local || progress?.as_of || "").replace("T", " ").replace(/\+08:00$/, "")

  return (
    <div className="space-y-3.5">
      {/* 1. Compact Single-Line Evidence Bar with HoverCard Disclosure */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-card px-3 py-2 text-2xs text-muted-foreground">
        <div className="flex flex-wrap items-center gap-2">
          <EvidenceBadge source="simulator" compact />
          <span>Local evaluation · 0 task skills · 0 privileged state</span>
          {progress?.evidence_notice && (
            <InfoHoverCard ariaLabel="Evaluation evidence boundary" align="start" className="w-88">
              <p className="leading-relaxed text-muted-foreground">{progress.evidence_notice}</p>
            </InfoHoverCard>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2 font-mono">
          {progress?.shared_core?.sira_version && (
            <span className="text-foreground/85">
              sira v{progress.shared_core.sira_version} · ES v{progress.shared_core.evidencescene_version}
              {progress.shared_core.evidencescene_commit ? ` (${progress.shared_core.evidencescene_commit})` : ""}
            </span>
          )}
          {stamp && <span>· {stamp}</span>}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <p className="text-muted-foreground">
          Active verification is LADDER and RoboColiseum. RoboDojo and RoboCasa365 stay paused.
        </p>
        <button
          type="button"
          aria-pressed={showPaused}
          onClick={() => setShowPaused((value) => !value)}
          className="rounded-md border px-2 py-1 text-2xs font-medium text-foreground hover:bg-muted"
        >
          {showPaused ? "Hide paused suites" : "Show paused suites"}
        </button>
      </div>

      {/* 2. Overall Radar + executive cards */}
      {loading && !overview ? (
        <LoadingState label="Loading leaderboard progress" />
      ) : (
        <>
          {(overallAxes.length >= 2 || visibleCards.length > 0) && (
            <div className="grid gap-3 xl:grid-cols-[minmax(320px,530px)_minmax(0,1fr)]">
              <LeaderboardRadarSvg
                axes={overallAxes}
                title={showPaused ? overallRadar?.title || "Overall Standing" : "Active boards"}
                subtitle={overallRadar?.subtitle || "0–100 normalized · * partial / diagnostic"}
                ariaLabel="Overall four-leaderboard total score radar"
                showSubItemStrip={Boolean(overallRadar?.axes?.length)}
                onSelectReceipt={(rel) => onOpenReplay(`receipt:${rel}`)}
              />

              <div className="grid content-start gap-2.5 sm:grid-cols-2" aria-label="Leaderboard suite summary">
                {visibleCards.map((card) => (
                  <BoardExecutiveCard
                    key={card.id}
                    card={card}
                    selected={boardFilter === card.id}
                    onSelectBoard={() => setBoardFilter((cur) => (cur === card.id ? "ALL" : card.id))}
                  />
                ))}
              </div>
            </div>
          )}

          {/* 3. Per-Leaderboard Sub-Dimension Radars */}
          {boardRadars.length > 0 && (
            <section aria-label="Per-leaderboard sub-dimension radars" className="grid gap-3 md:grid-cols-2">
              {boardRadars.map((br) => (
                <LeaderboardRadarSvg
                  key={br.board_id}
                  axes={br.axes}
                  priority={br.priority}
                  title={br.title}
                  subtitle={br.subtitle}
                  compact
                  showSubItemStrip
                  selected={boardFilter === br.board_id}
                  ariaLabel={`${br.board_id} sub-dimension radar`}
                  onSelectBoard={() => setBoardFilter((cur) => (cur === br.board_id ? "ALL" : br.board_id))}
                  onSelectReceipt={(rel) => onOpenReplay(`receipt:${rel}`)}
                />
              ))}
            </section>
          )}
        </>
      )}

      {/* 4. Grouped Comparison Table */}
      <LeaderboardComparisonTable
        visibleAxes={visibleAxes}
        totalAxesCount={sortedAxes.length}
        groups={groups}
        boardFilter={boardFilter}
        onChangeFilter={setBoardFilter}
        cards={cards}
        boardPriLabel={boardPriLabel}
        onOpenReplay={onOpenReplay}
      />

      {/* 5. Three-Plane Shared Core Architecture (Compact + HoverCard for overflow modules) */}
      <section aria-label="Four-plane ownership" className="grid gap-2.5 sm:grid-cols-2 xl:grid-cols-4">
        {planes.map((p) => {
          const visibleMods = p.modules.slice(0, 3)
          const extraCount = p.modules.length - visibleMods.length
          return (
            <div key={p.plane} className="space-y-1.5 rounded-lg border bg-card p-2.5 text-xs">
              <div className="flex items-center gap-1.5 font-mono text-2xs font-semibold text-primary">
                <IconLayersLinked size={13} aria-hidden />
                <span>{p.plane}</span>
              </div>
              <div className="flex flex-wrap gap-1">
                {visibleMods.map((mod) => (
                  <span key={mod} className="rounded border bg-muted/50 px-1.5 py-0.5 font-mono text-2xs text-foreground">
                    {mod}
                  </span>
                ))}
                {extraCount > 0 && (
                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <span className="cursor-default rounded border bg-secondary/70 px-1.5 py-0.5 font-mono text-2xs text-muted-foreground hover:text-foreground">
                        +{extraCount}
                      </span>
                    </HoverCardTrigger>
                    <HoverCardContent align="start" className="w-72 space-y-1.5">
                      <div className="font-mono text-2xs font-semibold text-primary">{p.plane}</div>
                      <div className="flex flex-wrap gap-1">
                        {p.modules.map((mod) => (
                          <span key={mod} className="rounded border bg-muted/55 px-1.5 py-0.5 font-mono text-2xs text-foreground">
                            {mod}
                          </span>
                        ))}
                      </div>
                    </HoverCardContent>
                  </HoverCard>
                )}
              </div>
            </div>
          )
        })}
      </section>

      {/* 6. Unseen-Task Eligibility Disclosure */}
      <details className="rounded-lg border bg-card px-3 py-2 text-xs">
        <summary className="flex cursor-pointer items-center gap-1.5 font-medium text-foreground">
          <IconEye size={14} className="text-muted-foreground" aria-hidden />
          <span>Unseen-task protocol &amp; eligibility (SIRA vs RAX)</span>
        </summary>
        <div className="mt-2.5 space-y-2.5">
          <p className="text-muted-foreground">
            Qualifying head-to-head unseen-task evaluation requires frozen models, prompts, skills, recovery policy, and
            matched observation/interaction budgets on sealed task families. Physical trials are always reported separately
            from simulation.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-muted-foreground">
                <tr className="border-b">
                  <th scope="col" className="py-1.5 pr-3 font-medium">Suite</th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">Conditions</th>
                  <th scope="col" className="py-1.5 font-medium">Classification</th>
                </tr>
              </thead>
              <tbody>
                {COMPARISON_EVIDENCE.map(([suite, conditions, reason]) => (
                  <tr key={suite} className="border-b last:border-0 align-top">
                    <th scope="row" className="py-1.5 pr-3 font-medium text-foreground">{suite}</th>
                    <td className="py-1.5 pr-3 text-muted-foreground">{conditions}</td>
                    <td className="py-1.5 font-mono text-2xs text-muted-foreground">{reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </div>
  )
}
