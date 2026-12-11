import { useRef, useState, type ReactNode } from "react"
import { Link } from "react-router"
import { IconHistory, IconPlayerPlay, IconPlayerStop, IconRefresh } from "@tabler/icons-react"
import { BlackboardInspector } from "../../blackboard/BlackboardInspector"
import { EvidenceBadge } from "../../components/evidence-badge"
import { ItemSwitcher } from "../../components/item-switcher"
import { ProviderLogo } from "../../components/provider-logo"
import { Button } from "../../components/ui/button"
import { InfoHoverCard } from "../../components/ui/hover-card"
import { SimpleTooltip } from "../../components/ui/tooltip"
import {
  agentLabel,
  invalidateReadCache,
  modelLabel,
  request,
  useRead,
  type ModelCatalog,
  type OnlineEpisodeState,
  type OnlineEpisodeSummaryItem,
  type OnlineEpisodeTurn,
  type ReceiptReplayPayload,
} from "../../lib/api"
import { useStoredState } from "../../lib/storage"
import { useWorkspace } from "../../workspace"

function normalizeReplayTurns(rawTurns: ReceiptReplayPayload["turns"]): OnlineEpisodeTurn[] {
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

export function OnlineEpisodePanel({
  hostReserved,
  modeTabs,
}: {
  hostReserved: boolean
  modeTabs?: ReactNode
}) {
  const { evo, host, episode, runProfile, setRunProfile, refreshWorkspace } = useWorkspace()
  const [instruction, setInstruction] = useStoredState(
    "sira.ops.episodeInstruction",
    evo?.task_instruction || "Inspect the workcell, acquire the target object safely, and verify final placement.",
    (v) => (typeof v === "string" ? v : undefined)
  )
  const [maxTurns, setMaxTurns] = useStoredState("sira.ops.maxTurns", 12, (v) =>
    typeof v === "number" && v >= 1 && v <= 64 ? v : undefined
  )
  const [persistentSession, setPersistentSession] = useStoredState("sira.ops.persistentSession", true, (v) =>
    typeof v === "boolean" ? v : undefined
  )
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const [maxTurnsDraft, setMaxTurnsDraft] = useState<string | null>(null)
  const [selectedTurn, setSelectedTurn] = useState<number | null>(null)
  const [selectedArchiveId, setSelectedArchiveId] = useState<string>("live")
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [histRev, setHistRev] = useState(0)

  const liveRead = useRead<OnlineEpisodeState>("ops/episode", histRev, episode ? 0 : 1800, undefined, {
    keepPrevious: true,
  })
  const episodesRead = useRead<{ episodes: OnlineEpisodeSummaryItem[] }>("ops/episodes", histRev, 0, undefined, {
    staleTime: 15_000,
  })
  const replayRead = useRead<ReceiptReplayPayload>(
    selectedArchiveId !== "live" ? "benchmarks/replay?" + new URLSearchParams({ target: `episode:${selectedArchiveId}` }) : null,
    histRev,
    0,
    undefined,
    { keepPrevious: true }
  )

  const catalog = useRead<ModelCatalog>("settings/models", 0, 0, undefined, { staleTime: 30_000 })
  const models = (catalog?.data?.providers ?? []).flatMap((agent) =>
    agent.models
      .filter((m) => m.enabled)
      .map((m) => ({ ...m, provider: agent.provider, providerName: agentLabel(agent.provider, agent.label) }))
  )
  const profiles = models.flatMap((m) => m.profiles)
  const profile =
    profiles.find((p) => p.id === runProfile) ??
    profiles.find((p) => p.id === catalog?.data?.preferred) ??
    profiles.find((p) => p.reasoning_effort === "medium") ??
    profiles[0]
  const activeModel = models.find((m) => m.profiles.some((p) => p.id === profile?.id))

  const liveEp = episode ?? liveRead?.data ?? null
  const isBusy = Boolean(liveEp?.running || evo?.busy)
  const showingLive = selectedArchiveId === "live"
  const activeBlackboard = showingLive ? liveEp?.blackboard ?? null : replayRead?.data?.blackboard ?? null
  const activeTurns = showingLive ? liveEp?.turns ?? [] : normalizeReplayTurns(replayRead?.data?.turns)
  const activeEpId = showingLive ? liveEp?.episode_id ?? null : selectedArchiveId

  async function startEpisode() {
    if (!instruction.trim() || isBusy || hostReserved || submitting) return
    setSubmitting(true)
    setError(null)
    setSelectedArchiveId("live")
    setSelectedTurn(null)
    try {
      const res = await request<{ ok?: boolean; status?: string; detail?: string; error?: string }>("ops/episode/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          instruction: instruction.trim(),
          max_turns: maxTurns,
          persistent_session: persistentSession,
          ...(profile ? { model_profile: profile.id } : {}),
        }),
      })
      if (res.ok === false || res.error || res.status === "declined" || res.status === "busy") {
        setError(res.detail || res.error || "Episode launch declined.")
      }
      invalidateReadCache("ops/episode")
      invalidateReadCache("ops/episodes")
      setHistRev((v) => v + 1)
      refreshWorkspace()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSubmitting(false)
    }
  }

  async function abortEpisode() {
    setSubmitting(true)
    try {
      await request("ops/episode/abort", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason: "Operator aborted online episode" }),
      })
      invalidateReadCache("ops/episode")
      setHistRev((v) => v + 1)
      refreshWorkspace()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSubmitting(false)
    }
  }

  const savedEpisodes = episodesRead?.data?.episodes ?? liveEp?.recent_episodes ?? []
  const maxTurnsValue = maxTurnsDraft ?? String(maxTurns)
  const evidenceSource = liveEp?.evidence_source ?? host?.evidence_source
  const robotLabel = host?.active_embodiment?.label || ""
  const hasBlackboardData = Boolean(
    activeBlackboard &&
      ((activeBlackboard.subgoals?.length ?? 0) > 0 ||
        (activeBlackboard.stations?.length ?? 0) > 0 ||
        (activeBlackboard.failed_hotspots?.length ?? 0) > 0 ||
        Object.keys(activeBlackboard.vars ?? {}).length > 0)
  )
  const isNewSession =
    !liveEp?.running && activeTurns.length === 0 && !hasBlackboardData && selectedArchiveId === "live"

  const sessionOptions = [
    {
      value: "live",
      label: liveEp?.episode_id ? `Live · ${liveEp.episode_id} (${liveEp.status})` : "Live session",
      icon: <IconHistory size={13} className="shrink-0 opacity-70" aria-hidden />,
    },
    ...savedEpisodes.map((ep) => ({
      value: ep.episode_id,
      label: `${ep.episode_id} · ${ep.done ? "DONE" : ep.status} · ${ep.turns_executed}T`,
      description: ep.instruction.slice(0, 72),
      icon: <IconHistory size={13} className="shrink-0 opacity-70" aria-hidden />,
    })),
  ]

  const composer = (
    <div
      onClick={(e) => {
        if (e.target === e.currentTarget) textareaRef.current?.focus()
      }}
      className="overflow-hidden rounded-xl border border-input/75 bg-card shadow-xs transition-[border-color,box-shadow] hover:border-input focus-within:border-ring/65 focus-within:ring-[3px] focus-within:ring-ring/15"
    >
      {modeTabs && (
        <div className="flex flex-wrap items-center justify-between gap-1 border-b border-border/55 px-2">
          {modeTabs}
          <div className="flex items-center gap-0.5 py-1">
            <InfoHoverCard ariaLabel="Online episode details" align="end">
              <p className="font-medium text-foreground">Closed-Loop Episode Controller</p>
              <p className="mt-1 leading-relaxed text-muted-foreground">
                Multi-turn execution backed by persistent <code>EpisodeBlackboard</code> working memory, spatial proof cursors, and governed MCP dispatch.
              </p>
            </InfoHoverCard>
            <SimpleTooltip content="Refresh episodes">
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                aria-label="Refresh episodes"
                onClick={() => {
                  invalidateReadCache("ops/episode")
                  invalidateReadCache("ops/episodes")
                  setHistRev((v) => v + 1)
                }}
              >
                <IconRefresh size={13} />
              </Button>
            </SimpleTooltip>
          </div>
        </div>
      )}

      <textarea
        ref={textareaRef}
        id="online-ep-instruction"
        aria-label="Episode instruction"
        placeholder="Enter task-neutral episode instruction…"
        rows={isNewSession ? 3 : 2}
        disabled={isBusy || submitting}
        value={instruction}
        onChange={(e) => setInstruction(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
            e.preventDefault()
            void startEpisode()
          }
        }}
        className={`block field-sizing-content max-h-52 w-full resize-none border-0 bg-transparent px-4 pt-3.5 pb-2 text-sm leading-relaxed text-foreground outline-none placeholder:text-muted-foreground/70 disabled:cursor-not-allowed disabled:opacity-60 ${
          isNewSession ? "min-h-[5.25rem]" : "min-h-[4rem]"
        }`}
      />

      <div
        onClick={(e) => {
          if (e.target === e.currentTarget) textareaRef.current?.focus()
        }}
        className="flex flex-wrap items-center gap-1 px-2 pb-2 pt-1 text-xs"
      >
        {activeModel && profile ? (
          <>
            <ItemSwitcher
              variant="ghost"
              fitContent
              label="Episode model"
              className="h-7 max-w-full px-2 font-medium text-foreground"
              disabled={isBusy || submitting}
              value={activeModel.key}
              options={models.map((m) => ({
                value: m.key,
                label: modelLabel(m.provider, m.label),
                description: m.providerName,
                icon: <ProviderLogo provider={m.provider} />,
              }))}
              onValueChange={(key) => {
                const choices = models.find((m) => m.key === key)!.profiles
                setRunProfile(
                  (
                    choices.find((p) => p.reasoning_effort === profile.reasoning_effort) ??
                    choices.find((p) => p.reasoning_effort === "medium") ??
                    choices[0]
                  ).id
                )
              }}
            />
            {profile.reasoning_effort !== "default" && (
              <ItemSwitcher
                variant="ghost"
                label="Reasoning effort"
                className="h-7 px-2 text-muted-foreground hover:text-foreground"
                disabled={isBusy || submitting || activeModel.profiles.length < 2}
                value={profile.id}
                options={activeModel.profiles.map((p) => ({ value: p.id, label: p.reasoning_effort }))}
                onValueChange={setRunProfile}
              />
            )}
            <span aria-hidden className="mx-0.5 hidden h-3.5 w-px bg-border sm:inline-block" />
          </>
        ) : !catalog ? (
          <span role="status" className="inline-flex h-7 items-center px-2">
            <span aria-hidden className="h-3 w-24 animate-pulse rounded bg-muted motion-reduce:animate-none" />
            <span className="sr-only">Checking models</span>
          </span>
        ) : (
          <Link className="px-2 text-xs text-muted-foreground underline hover:text-foreground" to="/settings/models">
            {catalog.error || "Enable models in Settings"}
          </Link>
        )}

        <SimpleTooltip content="Maximum episode turns (1–64)">
          <label className="inline-flex h-7 cursor-text items-center gap-1 rounded-md px-2 text-xs text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-within:bg-accent focus-within:text-foreground dark:hover:bg-accent/50 dark:focus-within:bg-accent/50">
            <input
              type="number"
              inputMode="numeric"
              min={1}
              max={64}
              disabled={isBusy || submitting}
              value={maxTurnsValue}
              onChange={(e) => {
                const raw = e.target.value
                setMaxTurnsDraft(raw)
                const parsed = Number.parseInt(raw, 10)
                if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 64) {
                  setMaxTurns(parsed)
                }
              }}
              onBlur={() => {
                if (maxTurnsDraft !== null) {
                  const parsed = Number.parseInt(maxTurnsDraft, 10)
                  if (Number.isFinite(parsed)) {
                    setMaxTurns(Math.max(1, Math.min(64, parsed)))
                  }
                  setMaxTurnsDraft(null)
                }
              }}
              style={{ width: `${Math.max(2, maxTurnsValue.length + 0.3)}ch` }}
              className="border-0 bg-transparent p-0 text-right font-mono text-xs font-medium text-foreground tabular-nums outline-none [appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
              aria-label="Maximum episode turns"
            />
            <span>turns</span>
          </label>
        </SimpleTooltip>

        <SimpleTooltip
          content={
            persistentSession
              ? "Persistent MCP session enabled across turns"
              : "Fresh MCP session per turn (click to enable persistent session)"
          }
        >
          <button
            type="button"
            role="switch"
            aria-checked={persistentSession}
            disabled={isBusy || submitting}
            onClick={() => setPersistentSession(!persistentSession)}
            className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50 ${
              persistentSession
                ? "font-medium text-primary hover:bg-primary/10"
                : "text-muted-foreground hover:bg-accent hover:text-foreground dark:hover:bg-accent/50"
            }`}
          >
            <span
              aria-hidden
              className={`size-1.5 rounded-full transition-colors ${
                persistentSession ? "bg-primary" : "bg-muted-foreground/45"
              }`}
            />
            <span>Persistent</span>
          </button>
        </SimpleTooltip>

        <div className="ml-auto flex items-center gap-1">
          {!liveEp?.running ? (
            <SimpleTooltip content="Launch episode (⌘↵)">
              <Button
                type="button"
                size="xs"
                aria-label="Launch episode"
                className="h-7 gap-1.5 rounded-lg px-2.5 text-xs font-medium"
                disabled={isBusy || hostReserved || submitting || !instruction.trim() || !profile}
                onClick={() => void startEpisode()}
              >
                <IconPlayerPlay size={12} className="fill-current" aria-hidden />
                <span>Launch</span>
              </Button>
            </SimpleTooltip>
          ) : (
            <Button
              type="button"
              size="xs"
              variant="destructive"
              aria-label="Abort episode"
              className="h-7 gap-1.5 rounded-lg px-2.5 text-xs font-medium"
              disabled={submitting}
              onClick={() => void abortEpisode()}
            >
              <IconPlayerStop size={12} className="fill-current" aria-hidden />
              <span>Abort</span>
            </Button>
          )}
        </div>
      </div>

      {liveEp?.running && (
        <div
          role="status"
          className="flex items-center gap-2 border-t border-border/60 bg-primary/5 px-4 py-1.5 font-mono text-2xs text-primary"
        >
          <span className="status-dot" data-busy="true" aria-hidden />
          <span className="truncate">
            Running {liveEp.episode_id} · Turn {liveEp.turn_idx}/{liveEp.max_turns} · {liveEp.status} ({liveEp.elapsed_s}s)
          </span>
        </div>
      )}
    </div>
  )

  const alerts = (
    <>
      {hostReserved && (
        <p className="px-1 text-xs text-warning">
          A frozen run is using this host.{" "}
          <Link to="/run" className="underline">
            Open the job
          </Link>
        </p>
      )}
      {(error || liveEp?.error) && (
        <p role="alert" className="notice notice-error text-xs">
          {error || liveEp?.error}
        </p>
      )}
    </>
  )

  if (isNewSession) {
    return (
      <section className="work-stack" aria-label="Online episode controller">
        <div className="mx-auto my-auto flex w-full max-w-2xl flex-col gap-5 py-6 pb-[10vh]">
          <header className="flex flex-col items-center gap-2 text-center">
            <div className="flex flex-wrap items-center justify-center gap-2">
              {robotLabel && <span className="text-xs font-medium text-muted-foreground">{robotLabel}</span>}
              <EvidenceBadge source={evidenceSource} compact />
            </div>
            <h1 className="text-xl font-semibold tracking-tight text-foreground">What should the robot do?</h1>
          </header>

          {composer}
          {alerts}

          {savedEpisodes.length > 0 && (
            <div className="flex justify-center">
              <ItemSwitcher
                variant="ghost"
                fitContent
                label="Episode session"
                caption={`Recent sessions (${savedEpisodes.length})`}
                value={selectedArchiveId}
                onValueChange={(val) => {
                  setSelectedArchiveId(val)
                  setSelectedTurn(null)
                }}
                className="h-7 px-2.5 text-xs text-muted-foreground hover:text-foreground"
                options={sessionOptions}
              />
            </div>
          )}
        </div>
      </section>
    )
  }

  return (
    <section className="work-stack gap-3" aria-label="Online episode controller">
      <h1 className="sr-only">Online Episode</h1>
      {composer}
      {alerts}

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex min-w-0 flex-1 items-center gap-1.5">
          {savedEpisodes.length > 0 ? (
            <ItemSwitcher
              variant="ghost"
              fitContent
              label="Episode session"
              value={selectedArchiveId}
              onValueChange={(val) => {
                setSelectedArchiveId(val)
                setSelectedTurn(null)
              }}
              className="-ml-2 h-7 max-w-[calc(100%+0.5rem)] px-2 font-mono text-xs text-muted-foreground hover:text-foreground"
              options={sessionOptions}
            />
          ) : (
            <span className="inline-flex items-center gap-1.5 text-2xs font-medium text-muted-foreground">
              <IconHistory size={12} className="opacity-70" aria-hidden />
              <span>Live session</span>
            </span>
          )}
        </div>

        <EvidenceBadge source={evidenceSource} compact />
      </div>

      <BlackboardInspector
        blackboard={activeBlackboard}
        completionReadiness={showingLive ? liveEp?.completion_readiness : null}
        turns={activeTurns}
        selectedTurn={selectedTurn}
        onSelectTurn={setSelectedTurn}
        episodeId={activeEpId}
      />
    </section>
  )
}
