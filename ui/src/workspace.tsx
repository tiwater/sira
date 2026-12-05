import { useTrainingLogs } from "./lib/training-log"
import { PaneResizer } from "./components/pane-resizer"
import { RobotSwitcher } from "./components/robot-switcher"
import { RobotArmIcon } from "./components/robot-arm-icon"
import { useScenario } from "./scenario"
import { useEffect, useRef, useState } from "react"
import { Link, matchPath, NavLink, Outlet, useLocation, useOutletContext } from "react-router"
import {
  IconActivityHeartbeat,
  IconBook2,
  IconChartBar,
  IconComponents,
  IconLayoutSidebarLeftCollapse,
  IconLayoutSidebarLeftExpand,
  IconMcp,
  IconPlayerPlay,
  IconSettings,
  IconShieldCheck,
  IconX,
} from "@tabler/icons-react"
import { Button } from "./components/ui/button"
import { LiveContext } from "./components/live-context"
import { SiraLogo } from "./components/sira-logo"
import { Tooltip, TooltipContent, TooltipTrigger } from "./components/ui/tooltip"
import { Sidebar, SidebarContent, SidebarFooter, SidebarGroup, SidebarHeader, SidebarInset, SidebarMenu, SidebarMenuButton, SidebarMenuItem, SidebarProvider, SidebarTrigger, useSidebar } from "./components/ui/sidebar"
import { base, invalidateReadCache, prefetchRead, request, seedReadCache, useRead, executionReservesHost, type ExecutionHitlState, type Evolution, type Host } from "./lib/api"
import { readStoredValue, useStoredState, writeStoredValue } from "./lib/storage"

const navItems = [
  {to:"/train", label:"Train", title:"Training", icon:RobotArmIcon},
  {to:"/execution", label:"Execution", title:"Live Execution & HITL", icon:IconPlayerPlay},
  {to:"/skills", label:"Skills", icon:IconComponents},
  {to:"/knowledge", label:"Knowledge", icon:IconBook2},
  {to:"/diagnostics", label:"Diagnostics", icon:IconActivityHeartbeat},
  {to:"/mcp", label:"MCP inspector", icon:IconMcp},
  {to:"/governance", label:"Governance", icon:IconShieldCheck},
]

const footerItems = [
  {to:"/benchmarks", label:"Benchmarks", title:undefined, icon:IconChartBar},
  {to:"/settings", label:"Settings", title:undefined, icon:IconSettings},
]

interface Context {
  runProfile: string; setRunProfile: (id: string) => void
  refreshWorkspace: () => void
  trainingLogs: ReturnType<typeof useTrainingLogs>
  evolutionLoading: boolean; hostLoading: boolean
  scenario: ReturnType<typeof useScenario>; theme: ReturnType<typeof useTheme>
  evo?: Evolution; host?: Host; pending: boolean; canStop: boolean; hostEpoch: number; revision: number
  command: (path: string, payload: object) => Promise<void>
}
export const useWorkspace = () => useOutletContext<Context>()

type ThemeMode = "light" | "dark" | "system"

function useTheme() {
  const [mode,setMode] = useState<ThemeMode>(()=>{
    try {
      const saved = localStorage.getItem("trax.theme")
      if (saved === "light" || saved === "dark") return saved
    } catch {}
    return "system"
  })
  const [systemDark,setSystemDark] = useState(()=>matchMedia("(prefers-color-scheme: dark)").matches)
  useEffect(()=>{
    const preference = matchMedia("(prefers-color-scheme: dark)")
    const update = () => setSystemDark(preference.matches)
    preference.addEventListener("change",update)
    return ()=>preference.removeEventListener("change",update)
  },[])
  const dark = mode === "dark" || (mode === "system" && systemDark)
  useEffect(() => {
    const root = document.documentElement
    root.dataset.theme = dark ? "dark" : "light"
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content",
      getComputedStyle(root).getPropertyValue("--background").trim())
  }, [dark])
  function chooseTheme(value:ThemeMode) {
    try {
      if (value === "system") localStorage.removeItem("trax.theme")
      else localStorage.setItem("trax.theme",value)
    } catch {}
    setMode(value)
  }
  return {mode,chooseTheme}
}

type SidebarProps = Pick<Context, "host" | "evo" | "pending" | "command" | "revision"> & {
  unreconciledCount: number
  syncDegraded: boolean
  lastSyncAt?: number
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
        notice.tone === "warning"
          ? "border-warning/35 bg-card/95 text-foreground"
          : "border-border bg-card/95 text-foreground"
      }`}
    >
      <span
        aria-hidden
        className={`size-1.5 shrink-0 rounded-full ${notice.tone === "warning" ? "bg-warning" : "bg-info"}`}
      />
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
  const {pathname} = useLocation()
  const page = [...navItems, ...footerItems].find(item => matchPath({ path: item.to, end: false }, pathname))
  const pageTitle = page?.title ?? page?.label ?? ""
  useEffect(() => {
    document.title = pageTitle ? `${pageTitle} | SIRA` : "SIRA"
  }, [pageTitle])

  const isSkillsPage = Boolean(matchPath({path:"/skills",end:false},pathname))
  const isExecutionPage = Boolean(matchPath({path:"/execution",end:false},pathname))
  const isTrainPage = Boolean(matchPath({path:"/train",end:false},pathname))
  const showContextScene = isSkillsPage || isExecutionPage || isTrainPage
  const [contextMounted, setContextMounted] = useState(showContextScene)
  useEffect(() => {
    if (showContextScene) setContextMounted(true)
  }, [showContextScene])

  // Idle-prefetch common route chunk & lightweight read endpoints so first sidebar navigation is instant.
  useEffect(() => {
    const timer = setTimeout(() => {
      void import("./research")
      prefetchRead("settings/models", undefined, 30_000)
      prefetchRead("embodiments", undefined, 30_000)
      prefetchRead("kb/state", undefined, 20_000)
      prefetchRead("audit/ledger", undefined, 20_000)
      prefetchRead("mcp/state", undefined, 30_000)
    }, 500)
    return () => clearTimeout(timer)
  }, [])
  const theme = useTheme()
  const [runProfile, setRunProfile] = useStoredState("sira.train.runProfile", "", (v) => (typeof v === "string" ? v : undefined))
  const [hostEpoch,setHostEpoch] = useState(0)
  const [revision, setRevision] = useState(0)
  const [evoFastPoll, setEvoFastPoll] = useState(false)
  const evolution = useRead<Evolution>("evolve/state", revision, evoFastPoll ? 400 : 1800, hostEpoch)
  useEffect(() => {
    const d = evolution?.data
    setEvoFastPoll(Boolean(d?.busy || d?.pending_llm_call || d?.active_mcp_run || d?.active_probe))
  }, [evolution?.data?.busy, evolution?.data?.pending_llm_call, evolution?.data?.active_mcp_run, evolution?.data?.active_probe])
  useEffect(() => {
    if (!evoFastPoll || typeof EventSource === "undefined") return
    let es: EventSource | null = null
    try {
      es = new EventSource(base + "api/evolve/stream")
      es.addEventListener("evolve_state", (ev) => {
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as Evolution
          seedReadCache("evolve/state", parsed, hostEpoch, revision)
        } catch {}
      })
      es.onerror = () => {
        es?.close()
      }
    } catch {
      es?.close()
    }
    return () => {
      es?.close()
    }
  }, [evoFastPoll, hostEpoch, revision])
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
  const [unconfirmed,setUnconfirmed] = useState<UnconfirmedRecord | null>(()=>{
    try {
      // Clear legacy bare-boolean lock left by the old reset confirmation bug.
      sessionStorage.removeItem("trax.unconfirmed-command")
      const raw = sessionStorage.getItem("trax.unconfirmed-command.v2")
      if (!raw) return null
      const parsed = JSON.parse(raw) as Partial<UnconfirmedRecord>
      return parsed.path ? { path: parsed.path, detail: parsed.detail || "" } : null
    } catch { return null }
  })
  function recordUnconfirmed(value: UnconfirmedRecord | null) {
    setUnconfirmed(value)
    try {
      if (value) sessionStorage.setItem("trax.unconfirmed-command.v2", JSON.stringify(value))
      else sessionStorage.removeItem("trax.unconfirmed-command.v2")
    } catch {}
  }
  const locked = useRef(false)
  const evo = evolution?.data
  const trainingLogs = useTrainingLogs(evo)
  const scenario = useScenario(evo)
  const ready = Boolean(!host?.error && !evolution?.error && host?.data && host.revision === revision && evo && evolution?.revision === revision)
  async function command(path: string, payload: object) {
    if (locked.current || !ready || (unconfirmed && path !== "evolve/abort")) return
    locked.current = true
    setPending(true)
    setNotice(null)
    try {
      const reply = await request<{status?:string; detail?:string; aborted?:boolean; phase?:string; active_iter_index?:number; rollback?:unknown; ok?:boolean; cap_reset?:{ok?:boolean; status?:string}; sim_setup?:{ok?:boolean; status?:string}}>(path, {
        method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload),
      })
      if (path === "reset") {
        const stepConfirmed = (step?: { ok?: boolean; status?: string }) => step?.ok === true || step?.status === "reset"
        const confirmed = stepConfirmed(reply) || (stepConfirmed(reply.cap_reset) && stepConfirmed(reply.sim_setup))
        if (!confirmed) recordUnconfirmed({ path, detail: reply.detail || reply.status || "Host did not confirm scenario reset." })
        showNotice(confirmed ? "Scenario reset." : "Reset was not confirmed by the host.", confirmed ? "info" : "warning")
      }
      else if (path === "evolve/select" && reply.active_iter_index !== undefined) showNotice("Revision selected.")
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
        if (p.task_id) {
          scenario.selectTask(p.task_id)
        }
        invalidateReadCache(undefined, true)
        if (!showContextScene) setContextMounted(false)
        setHostEpoch(value=>value+1)
        showNotice("Active host switched.")
      }
      else if (path === "kb/rollback" && reply.rollback) showNotice("Policy restored as a draft revision.")
      else if (path === "evolve/reset" && reply.phase === "idle") {
        showNotice("Ready for a new run.")
      }
      else if (reply.status !== "started" && !reply.aborted) showNotice(reply.detail || reply.status || "Request declined.", "warning")
      else showNotice(reply.aborted ? "Stop requested." : "Request accepted.")
      invalidateReadCache("kb/")
      invalidateReadCache("audit/ledger")
      invalidateReadCache("diagnostics/traces")
      setRevision(value => value + 1)
    } catch (err) {
      recordUnconfirmed({ path, detail: String(err) })
      setRevision(value=>value+1)
      setNotice(null)
    } finally {
      locked.current = false
      setPending(false)
    }
  }
  const restoredRobot = useRef(false)
  useEffect(() => {
    if (restoredRobot.current || !ready || pending || evo?.busy || (job && executionReservesHost(job)) || host?.data?.run_state?.running) {
      return
    }
    restoredRobot.current = true
    const currentId = host?.data?.active_embodiment?.id
    if (currentId !== "primary_live") return
    const saved = readStoredValue<{ target_id?: string; host_url?: string; evidence_source?: string; label?: string } | null>(
      "sira.selected-embodiment",
      null,
      (raw) => (raw && typeof raw === "object" ? (raw as { target_id?: string; host_url?: string; evidence_source?: string; label?: string }) : undefined)
    )
    if (!saved) return
    if ((saved.target_id && saved.target_id !== "primary_live") || saved.host_url) {
      void command("embodiment/switch", saved)
    }
  }, [ready, pending, evo?.busy, job, host?.data?.active_embodiment?.id, host?.data?.run_state?.running])

  const errorMessage = host?.error || evolution?.error
  const hasBlockingAlerts = Boolean(errorMessage || unconfirmed)
  const outletContext = {
    evolutionLoading: !evolution, hostLoading: !host,
    scenario, theme, trainingLogs, runProfile, setRunProfile, refreshWorkspace: () => setRevision(value => value + 1),
    evo,
    host: host?.data,
    pending: pending || !ready || Boolean(unconfirmed),
    canStop: ready && !pending,
    hostEpoch,
    revision,
    command,
  } satisfies Context
  const blockingBanners = hasBlockingAlerts ? (
    <div className="space-y-1.5" aria-label="Workspace alerts">
      {errorMessage && (
        <p role="alert" className="notice notice-error">
          {errorMessage}
        </p>
      )}
      {unconfirmed && (
        <section
          className="notice notice-warning flex flex-wrap items-center gap-x-3 gap-y-1.5"
          aria-label="Command reconciliation"
        >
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
              <Link to="/diagnostics">Diagnostics</Link>
            </Button>
            <Button size="xs" variant="outline" onClick={() => setRevision((value) => value + 1)}>
              Refresh
            </Button>
            <Button
              size="xs"
              variant="default"
              disabled={!ready || pending || evo?.busy || host?.data?.run_state?.running}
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

  const isSettingsPage = Boolean(matchPath("/settings/*", pathname))
  const defaultSidebarOpen = (() => {
    const saved = readStoredValue<boolean | null>("sira.sidebar.open", null, (v) => (typeof v === "boolean" ? v : undefined))
    if (saved !== null) return saved
    return !document.cookie.split("; ").includes("sidebar_state=false")
  })()
  return <SidebarProvider
    style={{"--sidebar-width":"11.75rem"} as React.CSSProperties}
    className={showContextScene ? "min-[960px]:h-dvh min-[960px]:min-h-0 min-[960px]:overflow-hidden" : undefined}
    defaultOpen={defaultSidebarOpen}
  >
    <WorkspaceSidebar
      {...outletContext}
      unreconciledCount={unreconciledCount}
      syncDegraded={Boolean(errorMessage && (host?.data || evolution?.data))}
      lastSyncAt={lastSyncAt}
    />
    <SidebarInset className={"min-w-0 bg-background" + (showContextScene ? " min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" : "")}>
      <div className={"w-full min-w-0" + (isSettingsPage ? " flex flex-1 flex-col" : " mx-auto max-w-[120rem] p-2") + (showContextScene ? " min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" : "")}>
        <div className="mb-1.5 flex items-center md:hidden">
          <SidebarTrigger aria-label="Toggle navigation"/>
        </div>
        <div
          className={
            showContextScene
              ? "grid items-start gap-2 min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:gap-x-0 min-[960px]:grid-cols-[minmax(0,1fr)_0.625rem_var(--context-width,48%)]" +
                (hasBlockingAlerts
                  ? " min-[960px]:grid-rows-[auto_minmax(0,1fr)]"
                  : " min-[960px]:grid-rows-[minmax(0,1fr)]")
              : isSettingsPage
                ? "flex min-w-0 flex-1 flex-col"
                : "min-w-0"
          }
        >
          {blockingBanners && (
            <div className={showContextScene ? "min-w-0 min-[960px]:col-start-1 min-[960px]:row-start-1" : "mb-2"}>
              {blockingBanners}
            </div>
          )}
          {showContextScene && <PaneResizer pane="context"/>}
          {contextMounted && (
            <aside id="live-context" tabIndex={-1}
              aria-label="Live robot observation"
              aria-hidden={!showContextScene || undefined}
              className={
                showContextScene
                  ? "max-[959px]:order-last min-w-0 min-[960px]:col-start-3 min-[960px]:row-start-1 min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" +
                    (hasBlockingAlerts ? " min-[960px]:row-span-2" : "")
                  : "hidden"
              }
            >
              {(isExecutionPage || isTrainPage) && <a href="#task-workspace" className="sr-only focus:not-sr-only focus:mb-1.5 focus:inline-block text-xs underline min-[960px]:hidden">Back to {isTrainPage ? "training" : "job"}</a>}
              <LiveContext
                key={hostEpoch}
                host={host?.data}
                active={showContextScene}
                evoBusy={Boolean(evo?.busy || (job && executionReservesHost(job)))}
              />
            </aside>
          )}
          <div id="task-workspace" tabIndex={-1}
            className={
              showContextScene
                ? "work-column min-w-0 min-[960px]:col-start-1 min-[960px]:h-full min-[960px]:min-h-0 " +
                  (hasBlockingAlerts ? "min-[960px]:row-start-2" : "min-[960px]:row-start-1")
                : isSettingsPage
                  ? "flex min-w-0 flex-1 flex-col"
                  : "min-w-0"
            }
          >
            <Outlet context={outletContext}/>
          </div>
        </div>
      </div>
    </SidebarInset>
    <WorkspaceToast notice={notice} onDismiss={() => setNotice(null)}/>
  </SidebarProvider>
}

function prefetchRoute(to: string, evo?: Evolution) {
  if (to === "/execution") {
    prefetchRead("execution/state", undefined, 5_000)
  } else if (to === "/skills") {
    const first = evo?.available_skills?.[0]
    if (first?.skill_py_path) prefetchRead("kb/file?" + new URLSearchParams({ path: first.skill_py_path }), undefined, 30_000)
    if (first?.skill_md_path) prefetchRead("kb/file?" + new URLSearchParams({ path: first.skill_md_path }), undefined, 30_000)
  } else if (to === "/knowledge") {
    prefetchRead("kb/state", undefined, 20_000)
  } else if (to === "/diagnostics") {
    void import("./research")
    prefetchRead("diagnostics/traces", undefined, 20_000)
  } else if (to === "/mcp") {
    void import("./research")
    prefetchRead("mcp/state", undefined, 30_000)
  } else if (to === "/benchmarks") {
    void import("./research")
    prefetchRead("embodiments", undefined, 30_000)
  } else if (to === "/governance") {
    void import("./research")
    prefetchRead("audit/ledger", undefined, 20_000)
  } else if (to === "/settings") {
    prefetchRead("settings/models", undefined, 30_000)
  }
}

function WorkspaceSidebar({host, evo, pending, command, revision, unreconciledCount, syncDegraded, lastSyncAt}: SidebarProps) {
  const {isMobile,open,setOpenMobile,toggleSidebar} = useSidebar()
  const {pathname} = useLocation()
  const [nowMs, setNowMs] = useState(() => Date.now())
  useEffect(() => {
    if (!syncDegraded) return
    const timer = setInterval(() => setNowMs(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [syncDegraded])
  const staleSec = syncDegraded && lastSyncAt ? Math.max(1, Math.round((nowMs - lastSyncAt) / 1000)) : null
  const onTrain = Boolean(matchPath({ path: "/train", end: false }, pathname))
  const activeStage = evo?.pending_llm_call
    ? "LLM synthesis"
    : evo?.phase === "exploring"
      ? "Exploring"
      : evo?.phase === "executing"
        ? "Executing"
        : evo?.phase === "verifying"
          ? "Verifying"
          : evo?.phase || "Running"

  return <Sidebar collapsible="icon" className="border-r-0">
    {!isMobile && open && <PaneResizer pane="sidebar"/>}
    <SidebarHeader className="gap-2 p-2">
      <div className="flex items-center justify-between group-data-[collapsible=icon]:justify-center">
        <Link to="/train" aria-label="SIRA home" onClick={()=>setOpenMobile(false)} className="flex min-w-0 items-center gap-2 px-1.5 py-1 group-data-[collapsible=icon]:hidden">
          <SiraLogo className="size-6 shrink-0"/>
          <span className="font-mono text-sm font-semibold tracking-[0.18em] text-foreground">SIRA</span>
        </Link>
        {!isMobile && (open ? (
          <Button type="button" variant="ghost" size="icon-xs" className="shrink-0 text-muted-foreground"
            aria-label="Collapse navigation" aria-expanded={true}
            aria-controls="workspace-navigation" onClick={toggleSidebar}>
            <IconLayoutSidebarLeftCollapse className="size-4" aria-hidden/>
          </Button>
        ) : (
          <Tooltip>
            <TooltipTrigger asChild>
              <Button type="button" variant="ghost" size="icon-xs"
                className="group/brand relative size-7 shrink-0 rounded-md p-0 hover:bg-sidebar-accent"
                aria-label="Expand navigation" aria-expanded={false}
                aria-controls="workspace-navigation" onClick={toggleSidebar}>
                <SiraLogo className="size-6 transition-opacity duration-150 group-hover/brand:opacity-0 group-focus-visible/brand:opacity-0"/>
                <IconLayoutSidebarLeftExpand aria-hidden className="absolute size-4 text-foreground opacity-0 transition-opacity duration-150 group-hover/brand:opacity-100 group-focus-visible/brand:opacity-100"/>
              </Button>
            </TooltipTrigger>
            <TooltipContent side="right">Expand navigation</TooltipContent>
          </Tooltip>
        ))}
      </div>
      <RobotSwitcher host={host} busy={!!evo?.busy} pending={pending} revision={revision} command={command} />
    </SidebarHeader>
    <SidebarContent id="workspace-navigation" className="px-2">
      <SidebarGroup className="p-0">
        <SidebarMenu className="gap-0.5">{navItems.map(({to,label,icon:Icon})=><SidebarMenuItem key={to}>
          <SidebarMenuButton asChild isActive={Boolean(matchPath({path:to,end:false},pathname))} tooltip={label}
            className="h-8 rounded-lg px-2.5 text-sm font-medium">
            <NavLink to={to} onClick={()=>setOpenMobile(false)} onMouseEnter={()=>prefetchRoute(to, evo)} onFocus={()=>prefetchRoute(to, evo)}>
              <Icon aria-hidden/>
              <span className="min-w-0 flex-1 truncate">{label}</span>
              {to === "/train" && evo?.busy && (
                <span className="status-dot ml-auto shrink-0 group-data-[collapsible=icon]:hidden" data-busy={true} title={evo.busy_detail || activeStage} aria-label="Run active" />
              )}
              {to === "/governance" && unreconciledCount > 0 && (
                <span
                  className="ml-auto shrink-0 rounded bg-warning/20 px-1.5 py-0.25 font-mono text-2xs font-medium text-foreground ring-1 ring-warning/40 tabular-nums group-data-[collapsible=icon]:hidden"
                  title={`${unreconciledCount} unreconciled SQLite intent-journal receipt(s)`}
                >
                  {unreconciledCount}
                </span>
              )}
            </NavLink>
          </SidebarMenuButton>
        </SidebarMenuItem>)}</SidebarMenu>
      </SidebarGroup>
    </SidebarContent>

    <SidebarFooter className="gap-1.5 p-2">
      {evo?.busy && !onTrain && (
        <Link
          to="/train"
          onClick={() => setOpenMobile(false)}
          title={evo.busy_detail || activeStage}
          className="flex items-center gap-2 rounded-lg border border-primary/25 bg-primary/10 px-2.5 py-1.5 text-2xs text-foreground transition-colors hover:bg-primary/15 group-data-[collapsible=icon]:hidden"
        >
          <span className="status-dot shrink-0" data-busy={true} aria-hidden />
          <span className="min-w-0 flex-1 truncate font-medium">{activeStage}</span>
        </Link>
      )}
      {syncDegraded && (
        <div
          role="status"
          className="flex items-center gap-1.5 rounded-lg border border-warning/35 bg-warning/10 px-2.5 py-1 text-2xs text-foreground tabular-nums group-data-[collapsible=icon]:hidden"
          title="Live polling degraded — showing last cached workspace state"
        >
          <span className="size-1.5 shrink-0 rounded-full bg-warning" aria-hidden />
          <span className="truncate">Cached{staleSec ? ` · ${staleSec}s ago` : ""}</span>
        </div>
      )}
      <SidebarMenu className="gap-0.5">
        {footerItems.map(({ to, label, icon: Icon }) => (
          <SidebarMenuItem key={to}>
            <SidebarMenuButton
              asChild
              aria-label={label}
              tooltip={label}
              isActive={Boolean(matchPath({ path: to, end: false }, pathname))}
              className="h-8 rounded-lg px-2.5 text-sm font-medium"
            >
              <NavLink
                to={to}
                onClick={() => setOpenMobile(false)}
                onMouseEnter={() => prefetchRoute(to, evo)}
                onFocus={() => prefetchRoute(to, evo)}
              >
                <Icon aria-hidden />
                <span className="min-w-0 flex-1 truncate">{label}</span>
              </NavLink>
            </SidebarMenuButton>
          </SidebarMenuItem>
        ))}
      </SidebarMenu>
    </SidebarFooter>
  </Sidebar>
}

export function legacyUrl() {
  const hash = location.hash.match(/^#\/(console|skills|knowledge|diagnostics|mcp|benchmarks|governance)$/)?.[1]
  if (hash) return base+(hash==="console"?"train":hash)
}
