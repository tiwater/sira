/** Top-level SIRA UI v2 Workspace Shell: 6-view routing, unified SSE stream, and persistent SpatialStage. */
import { useEffect, useRef, useState } from "react"
import { Link, matchPath, Outlet, useLocation, useOutletContext } from "react-router"
import { IconX } from "@tabler/icons-react"
import { footerNavItems, isNavActive, primaryNavItems, WorkspaceSidebar } from "./app/workspace-sidebar"
import { PaneResizer } from "./components/pane-resizer"
import { Button } from "./components/ui/button"
import { SidebarInset, SidebarProvider, SidebarTrigger, useSidebar } from "./components/ui/sidebar"
import { TooltipProvider } from "./components/ui/tooltip"
import {
  base,
  buildWorkspaceRoute,
  executionReservesHost,
  invalidateReadCache,
  prefetchRead,
  request,
  scopedBaseUrl,
  seedReadCache,
  stripWorkspacePath,
  useRead,
  type Evolution,
  type ExecutionHitlState,
  type Host,
  type OnlineEpisodeState,
  type WorkspaceSpecItem,
} from "./lib/api"
import { purgeLegacyStorageKeys, readStoredValue, useStoredState, writeStoredValue } from "./lib/storage"
import { useTrainingLogs } from "./lib/training-log"
import { useScenario } from "./scenario"
import { SpatialStage } from "./spatial/SpatialStage"

type ThemeMode = "light" | "dark" | "system"

export interface Context {
  workspaceId: string
  urlWorkspaceId: string | null
  wsRoute: (subPath: string) => string
  runProfile: string
  setRunProfile: (id: string) => void
  refreshWorkspace: () => void
  trainingLogs: ReturnType<typeof useTrainingLogs>
  evolutionLoading: boolean
  hostLoading: boolean
  scenario: ReturnType<typeof useScenario>
  theme: ReturnType<typeof useTheme>
  evo?: Evolution
  episode?: OnlineEpisodeState
  host?: Host
  pending: boolean
  canStop: boolean
  hostEpoch: number
  revision: number
  command: (path: string, payload: object) => Promise<void>
}

export const useWorkspace = () => useOutletContext<Context>()

function useTheme() {
  const [mode, setMode] = useState<ThemeMode>(() => {
    try {
      const saved = localStorage.getItem("sira.theme")
      if (saved === "light" || saved === "dark") return saved
    } catch {}
    return "system"
  })
  const [systemDark, setSystemDark] = useState(() => matchMedia("(prefers-color-scheme: dark)").matches)
  useEffect(() => {
    const preference = matchMedia("(prefers-color-scheme: dark)")
    const update = () => setSystemDark(preference.matches)
    preference.addEventListener("change", update)
    return () => preference.removeEventListener("change", update)
  }, [])
  const dark = mode === "dark" || (mode === "system" && systemDark)
  useEffect(() => {
    const root = document.documentElement
    root.dataset.theme = dark ? "dark" : "light"
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", getComputedStyle(root).getPropertyValue("--background").trim())
  }, [dark])
  function chooseTheme(value: ThemeMode) {
    try {
      if (value === "system") localStorage.removeItem("sira.theme")
      else localStorage.setItem("sira.theme", value)
    } catch {}
    setMode(value)
  }
  return { mode, chooseTheme }
}

type NoticeItem = { id: number; text: string; tone: "info" | "warning" }

function WorkspaceToast({ notice, onDismiss }: { notice: NoticeItem | null; onDismiss: () => void }) {
  const { isMobile, open } = useSidebar()
  const [paused, setPaused] = useState(false)
  const dismissRef = useRef(onDismiss)
  dismissRef.current = onDismiss

  useEffect(() => {
    if (!notice || notice.tone !== "info" || paused) return
    const timer = setTimeout(() => dismissRef.current(), 3800)
    return () => clearTimeout(timer)
  }, [notice?.id, notice?.tone, paused])

  if (!notice) return null
  const leftOffset = isMobile ? "left-3 right-3" : open ? "left-[calc(var(--sidebar-width)+0.75rem)]" : "left-[calc(3rem+0.75rem)]"
  return (
    <div
      role="status"
      aria-live="polite"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      className={`fixed bottom-3 z-40 flex max-w-sm items-center gap-2 rounded-lg border px-3 py-2 text-xs shadow-lg backdrop-blur-md transition-all ${leftOffset} ${
        notice.tone === "warning" ? "border-warning/35 bg-card/95 text-foreground" : "border-border bg-card/95 text-foreground"
      }`}
    >
      <span aria-hidden className={`size-1.5 shrink-0 rounded-full ${notice.tone === "warning" ? "bg-warning" : "bg-info"}`} />
      <span className="min-w-0 flex-1 break-words">{notice.text}</span>
      <Button
        type="button"
        size="icon-xs"
        variant="ghost"
        className="size-5 shrink-0 text-muted-foreground hover:text-foreground"
        aria-label="Dismiss notification"
        onClick={onDismiss}
      >
        <IconX size={13} aria-hidden />
      </Button>
    </div>
  )
}

export function Workspace() {
  useEffect(() => {
    purgeLegacyStorageKeys()
  }, [])

  const { pathname } = useLocation()
  const { urlWorkspaceId, subPath } = stripWorkspacePath(pathname)
  const wsRoute = (target: string) => buildWorkspaceRoute(target, urlWorkspaceId)
  const page = [...primaryNavItems, ...footerNavItems].find((item) => isNavActive(item.aliases, pathname))
  const pageTitle = subPath === "/ops" ? "Online episode" : (page?.title ?? page?.label ?? "")
  useEffect(() => {
    const suffix = urlWorkspaceId ? ` (${urlWorkspaceId}) | SIRA` : " | SIRA"
    document.title = pageTitle ? `${pageTitle}${suffix}` : "SIRA"
  }, [pageTitle, urlWorkspaceId])

  const isOpsView = isNavActive(["/evolve", "/train", "/run", "/execution", "/ops"], pathname)
  const isSkillsView = Boolean(matchPath({ path: "/skills", end: false }, subPath))
  const showContextScene = isOpsView || isSkillsView
  const [contextMounted, setContextMounted] = useState(showContextScene)
  useEffect(() => {
    if (showContextScene) setContextMounted(true)
  }, [showContextScene])

  useEffect(() => {
    const timer = setTimeout(() => {
      prefetchRead("settings/models", undefined, 30_000)
      prefetchRead("workspaces", undefined, 20_000)
      prefetchRead("embodiments", undefined, 30_000)
      prefetchRead("kb/state", undefined, 20_000)
      prefetchRead("audit/ledger", undefined, 20_000)
      prefetchRead("mcp/state", undefined, 30_000)
    }, 450)
    return () => clearTimeout(timer)
  }, [urlWorkspaceId])

  const theme = useTheme()
  const [runProfile, setRunProfile] = useStoredState("sira.train.runProfile", "", (v) => (typeof v === "string" ? v : undefined))
  const [hostEpoch, setHostEpoch] = useState(0)
  const [revision, setRevision] = useState(0)
  const [fastPoll, setFastPoll] = useState(false)

  const evolution = useRead<Evolution>("evolve/state", revision, fastPoll ? 450 : 1800, hostEpoch)
  const episodeRead = useRead<OnlineEpisodeState>("ops/episode", revision, fastPoll ? 600 : 2500, hostEpoch, {
    enabled: isOpsView,
    keepPrevious: true,
  })
  const episode = episodeRead?.data

  useEffect(() => {
    const d = evolution?.data
    setFastPoll(Boolean(d?.busy || d?.pending_llm_call || d?.active_mcp_run || d?.active_probe || episode?.running))
  }, [evolution?.data?.busy, evolution?.data?.pending_llm_call, evolution?.data?.active_mcp_run, evolution?.data?.active_probe, episode?.running])

  useEffect(() => {
    if (!fastPoll || typeof EventSource === "undefined") return
    let es: EventSource | null = null
    try {
      es = new EventSource(scopedBaseUrl(urlWorkspaceId) + "api/stream")
      es.addEventListener("evolve_state", (ev) => {
        try {
          seedReadCache("evolve/state", JSON.parse((ev as MessageEvent).data) as Evolution, hostEpoch, revision)
        } catch {}
      })
      es.addEventListener("ops_episode", (ev) => {
        try {
          seedReadCache("ops/episode", JSON.parse((ev as MessageEvent).data) as OnlineEpisodeState, hostEpoch, revision)
        } catch {}
      })
      es.onerror = () => es?.close()
    } catch {
      es?.close()
    }
    return () => es?.close()
  }, [fastPoll, hostEpoch, revision, urlWorkspaceId])

  const host = useRead<Host>("state", revision, 5000, hostEpoch)
  const execution = useRead<ExecutionHitlState>("execution/state", 0, 4000, hostEpoch, { enabled: showContextScene, keepPrevious: true })
  const job = !execution?.error ? execution?.data : undefined
  const auditSummary = useRead<{ journal_entries?: { status: string }[] }>("audit/ledger", revision, 0, undefined, { staleTime: 20_000 })
  const unreconciledCount = (auditSummary?.data?.journal_entries ?? []).filter((row) =>
    /unknown|pending|timeout|unreconciled/i.test(row.status)
  ).length
  const lastSyncAt = Math.max(host?.fetchedAt ?? 0, evolution?.fetchedAt ?? 0) || undefined
  const [pending, setPending] = useState(false)
  const [notice, setNotice] = useState<NoticeItem | null>(null)
  const noticeSeq = useRef(0)

  function showNotice(text: string, tone: "info" | "warning" = "info") {
    noticeSeq.current += 1
    setNotice(text ? { id: noticeSeq.current, text, tone } : null)
  }

  type UnconfirmedRecord = { path: string; detail: string }
  const [unconfirmed, setUnconfirmed] = useState<UnconfirmedRecord | null>(() => {
    try {
      const raw = sessionStorage.getItem("sira.unconfirmed-command.v2")
      if (!raw) return null
      const parsed = JSON.parse(raw) as Partial<UnconfirmedRecord>
      return parsed.path ? { path: parsed.path, detail: parsed.detail || "" } : null
    } catch {
      return null
    }
  })
  function recordUnconfirmed(value: UnconfirmedRecord | null) {
    setUnconfirmed(value)
    try {
      if (value) sessionStorage.setItem("sira.unconfirmed-command.v2", JSON.stringify(value))
      else sessionStorage.removeItem("sira.unconfirmed-command.v2")
    } catch {}
  }

  const locked = useRef(false)
  const evo = evolution?.data
  const trainingLogs = useTrainingLogs(evo)
  const scenario = useScenario(evo)
  const ready = Boolean(!host?.error && !evolution?.error && host?.data && host.revision === revision && evo && evolution?.revision === revision)

  async function command(path: string, payload: object) {
    if (locked.current || !ready || (unconfirmed && path !== "evolve/abort" && path !== "ops/episode/abort")) return
    locked.current = true
    setPending(true)
    setNotice(null)
    try {
      const reply = await request<{
        status?: string
        detail?: string
        aborted?: boolean
        phase?: string
        active_iter_index?: number
        rollback?: unknown
        ok?: boolean
        cap_reset?: { ok?: boolean; status?: string }
        sim_setup?: { ok?: boolean; status?: string }
      }>(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
      if (path === "reset") {
        const stepConfirmed = (step?: { ok?: boolean; status?: string }) => step?.ok === true || step?.status === "reset"
        const confirmed = stepConfirmed(reply) || (stepConfirmed(reply.cap_reset) && stepConfirmed(reply.sim_setup))
        if (!confirmed) recordUnconfirmed({ path, detail: reply.detail || reply.status || "Host did not confirm scenario reset." })
        showNotice(confirmed ? "Scenario reset." : "Reset was not confirmed by the host.", confirmed ? "info" : "warning")
      } else if (path === "evolve/select" && reply.active_iter_index !== undefined) showNotice("Revision selected.")
      else if (reply.status === "switched") {
        const p = payload as { target_id?: string; host_url?: string; evidence_source?: string; label?: string; task_id?: string }
        if (p.target_id || p.host_url) {
          writeStoredValue("sira.selected-embodiment", {
            target_id: p.target_id,
            host_url: p.host_url,
            evidence_source: p.evidence_source,
            label: p.label,
          })
        }
        if (p.task_id) scenario.selectTask(p.task_id)
        invalidateReadCache(undefined, true)
        if (!showContextScene) setContextMounted(false)
        setHostEpoch((v) => v + 1)
        showNotice("Active host switched.")
      } else if (path === "kb/rollback" && reply.rollback) showNotice("Policy restored as a draft revision.")
      else if (path === "evolve/reset" && reply.phase === "idle") showNotice("Ready for a new run.")
      else if (reply.status !== "started" && !reply.aborted && reply.status !== "abort_requested")
        showNotice(reply.detail || reply.status || "Request declined.", "warning")
      else showNotice(reply.aborted || reply.status === "abort_requested" ? "Stop requested." : "Request accepted.")
      invalidateReadCache("kb/")
      invalidateReadCache("audit/ledger")
      invalidateReadCache("diagnostics/traces")
      invalidateReadCache("ops/episode")
      setRevision((v) => v + 1)
    } catch (err) {
      recordUnconfirmed({ path, detail: String(err) })
      setRevision((v) => v + 1)
      setNotice(null)
    } finally {
      locked.current = false
      setPending(false)
    }
  }

  const restoredRobot = useRef(false)
  useEffect(() => {
    if (restoredRobot.current || !ready || pending || evo?.busy || episode?.running || (job && executionReservesHost(job)) || host?.data?.run_state?.running) {
      return
    }
    restoredRobot.current = true
    if (host?.data?.active_embodiment?.id !== "primary_live") return
    const saved = readStoredValue<{ target_id?: string; host_url?: string; evidence_source?: string; label?: string } | null>(
      "sira.selected-embodiment",
      null,
      (raw) => (raw && typeof raw === "object" ? (raw as { target_id?: string; host_url?: string; evidence_source?: string; label?: string }) : undefined)
    )
    if (saved && ((saved.target_id && saved.target_id !== "primary_live") || saved.host_url)) {
      void command("embodiment/switch", saved)
    }
  }, [ready, pending, evo?.busy, episode?.running, job, host?.data?.active_embodiment?.id, host?.data?.run_state?.running])

  const errorMessage = host?.error || evolution?.error
  const hasBlockingAlerts = Boolean(errorMessage || unconfirmed)
  const activeWorkspaceId = urlWorkspaceId || host?.data?.workspace?.workspace_id || evo?.workspace?.workspace_id || "default"
  const outletContext: Context = {
    workspaceId: activeWorkspaceId,
    urlWorkspaceId,
    wsRoute,
    evolutionLoading: !evolution,
    hostLoading: !host,
    scenario,
    theme,
    trainingLogs,
    runProfile,
    setRunProfile,
    refreshWorkspace: () => setRevision((v) => v + 1),
    evo,
    episode,
    host: host?.data,
    pending: pending || !ready || Boolean(unconfirmed),
    canStop: ready && !pending,
    hostEpoch,
    revision,
    command,
  }

  const blockingBanners = hasBlockingAlerts ? (
    <div className="space-y-1.5" aria-label="Workspace alerts">
      {errorMessage && (
        <p role="alert" className="notice notice-error">
          {errorMessage}
        </p>
      )}
      {unconfirmed && (
        <section className="notice notice-warning flex flex-wrap items-center gap-x-3 gap-y-1.5" aria-label="Command reconciliation">
          <div className="min-w-0 flex-1">
            <p className="text-xs font-medium">
              Last command (<code className="font-mono">POST /api/{unconfirmed.path}</code>) did not confirm completion — actions paused to prevent duplicate execution.
            </p>
            {unconfirmed.detail && (
              <p className="muted line-clamp-2 break-words" title={unconfirmed.detail}>
                {unconfirmed.detail}
              </p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <Button size="xs" variant="outline" asChild>
              <Link to={wsRoute("/audit")}>Audit &amp; WAL</Link>
            </Button>
            <Button size="xs" variant="outline" onClick={() => setRevision((v) => v + 1)}>
              Refresh
            </Button>
            <Button
              size="xs"
              variant="default"
              disabled={!ready || pending || evo?.busy || episode?.running || host?.data?.run_state?.running}
              onClick={() => {
                recordUnconfirmed(null)
                setNotice(null)
              }}
            >
              Unlock controls
            </Button>
          </div>
        </section>
      )}
    </div>
  ) : null

  const isSettingsPage = Boolean(matchPath("/settings/*", subPath))
  const defaultSidebarOpen = (() => {
    const saved = readStoredValue<boolean | null>("sira.sidebar.open", null, (v) => (typeof v === "boolean" ? v : undefined))
    return saved !== null ? saved : !document.cookie.split("; ").includes("sidebar_state=false")
  })()

  return (
    <TooltipProvider delayDuration={180}>
      <SidebarProvider
      style={{ "--sidebar-width": "11.75rem" } as React.CSSProperties}
      className={showContextScene ? "min-[960px]:h-dvh min-[960px]:min-h-0 min-[960px]:overflow-hidden" : undefined}
      defaultOpen={defaultSidebarOpen}
    >
      <WorkspaceSidebar
        host={host?.data}
        evo={evo}
        episodeRunning={episode?.running}
        pending={outletContext.pending}
        command={command}
        onWorkspaceChanged={(ws: WorkspaceSpecItem) => {
          setHostEpoch((v) => v + 1)
          setRevision((v) => v + 1)
          showNotice(`Switched workspace to ${ws.name}.`)
        }}
        revision={revision}
        unreconciledCount={unreconciledCount}
        syncDegraded={Boolean(errorMessage && (host?.data || evolution?.data))}
        lastSyncAt={lastSyncAt}
      />
      <SidebarInset className={"min-w-0 bg-background" + (showContextScene ? " min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" : "")}>
        <div
          className={
            "w-full min-w-0" +
            (isSettingsPage ? " flex flex-1 flex-col" : " mx-auto max-w-[120rem] p-2") +
            (showContextScene ? " min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" : "")
          }
        >
          <div className="mb-1.5 flex items-center md:hidden">
            <SidebarTrigger aria-label="Toggle navigation" />
          </div>
          <div
            className={
              showContextScene
                ? "grid items-start gap-2 min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:gap-x-0 min-[960px]:grid-cols-[minmax(0,1fr)_0.625rem_var(--context-width,48%)]" +
                  (hasBlockingAlerts ? " min-[960px]:grid-rows-[auto_minmax(0,1fr)]" : " min-[960px]:grid-rows-[minmax(0,1fr)]")
                : isSettingsPage
                  ? "flex min-w-0 flex-1 flex-col"
                  : "min-w-0"
            }
          >
            {blockingBanners && (
              <div className={showContextScene ? "min-w-0 min-[960px]:col-start-1 min-[960px]:row-start-1" : "mb-2"}>{blockingBanners}</div>
            )}
            {showContextScene && <PaneResizer pane="context" />}
            {contextMounted && (
              <aside
                id="live-context"
                tabIndex={-1}
                aria-label="Live robot observation"
                aria-hidden={!showContextScene || undefined}
                className={
                  showContextScene
                    ? "max-[959px]:order-last min-w-0 min-[960px]:col-start-3 min-[960px]:row-start-1 min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" +
                      (hasBlockingAlerts ? " min-[960px]:row-span-2" : "")
                    : "hidden"
                }
              >
                {isOpsView && (
                  <a href="#task-workspace" className="sr-only focus:not-sr-only focus:mb-1.5 focus:inline-block text-xs underline min-[960px]:hidden">
                    Back to operations
                  </a>
                )}
                <SpatialStage
                  key={hostEpoch}
                  host={host?.data}
                  active={showContextScene}
                  evoBusy={Boolean(evo?.busy || episode?.running || (job && executionReservesHost(job)))}
                />
              </aside>
            )}
            <div
              id="task-workspace"
              tabIndex={-1}
              className={
                showContextScene
                  ? "work-column min-w-0 min-[960px]:col-start-1 min-[960px]:h-full min-[960px]:min-h-0 " +
                    (hasBlockingAlerts ? "min-[960px]:row-start-2" : "min-[960px]:row-start-1")
                  : isSettingsPage
                    ? "flex min-w-0 flex-1 flex-col"
                    : "min-w-0"
              }
            >
              <Outlet context={outletContext} />
            </div>
          </div>
        </div>
      </SidebarInset>
        <WorkspaceToast notice={notice} onDismiss={() => setNotice(null)} />
      </SidebarProvider>
    </TooltipProvider>
  )
}

export function legacyUrl() {
  const hash = location.hash.match(/^#\/(console|skills|knowledge|diagnostics|mcp|benchmarks|governance)$/)?.[1]
  if (!hash) return undefined
  if (hash === "console") return base + "ops"
  if (hash === "knowledge") return base + "skills?section=repository"
  if (hash === "diagnostics" || hash === "governance") return base + "audit?tab=" + hash
  return base + hash
}
