import { useTrainingLogs } from "./lib/training-log"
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
  IconSettings,
  IconShieldCheck,
  IconX,
} from "@tabler/icons-react"
import { Button } from "./components/ui/button"
import { LiveContext } from "./components/live-context"
import { TraxLogo } from "./components/trax-logo"
import { Tooltip, TooltipContent, TooltipTrigger } from "./components/ui/tooltip"
import { Sidebar, SidebarContent, SidebarFooter, SidebarGroup, SidebarHeader, SidebarInset, SidebarMenu, SidebarMenuButton, SidebarMenuItem, SidebarProvider, SidebarTrigger, useSidebar } from "./components/ui/sidebar"
import { base, request, useRead, type Evolution, type Host } from "./lib/api"

const navItems = [
  {to:"/train", label:"Train", title:"Training", icon:RobotArmIcon},
  {to:"/skills", label:"Skills", icon:IconComponents},
  {to:"/knowledge", label:"Knowledge", icon:IconBook2},
  {to:"/diagnostics", label:"Diagnostics", icon:IconActivityHeartbeat},
  {to:"/mcp", label:"MCP inspector", icon:IconMcp},
  {to:"/benchmarks", label:"Benchmarks", icon:IconChartBar},
  {to:"/governance", label:"Governance", icon:IconShieldCheck},
]

interface Context {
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

type SidebarProps = Pick<Context, "host" | "evo" | "pending" | "command" | "revision">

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
  const leftOffset = isMobile ? "left-3 right-3" : open ? "left-[calc(11.75rem+0.75rem)]" : "left-[calc(3rem+0.75rem)]"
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
  const page = navItems.find(item => matchPath({ path: item.to, end: false }, pathname))
  const pageTitle = page?.title ?? page?.label ?? (matchPath("/settings/*", pathname) ? "Settings" : "")
  useEffect(() => {
    document.title = pageTitle ? `${pageTitle} | TRAX` : "TRAX"
  }, [pageTitle])

  const isSkillsPage = Boolean(matchPath({path:"/skills",end:false},pathname))
  const showContextScene = isSkillsPage || Boolean(matchPath({path:"/train",end:false},pathname))
  const theme = useTheme()
  const [hostEpoch,setHostEpoch] = useState(0)
  const [revision, setRevision] = useState(0)
  const evolution = useRead<Evolution>("evolve/state", revision, 1800, hostEpoch)
  const host = useRead<Host>("state", revision, 5000, hostEpoch)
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
        scenario.reset()
        setHostEpoch(value=>value+1)
        showNotice("Active host switched.")
      }
      else if (path === "kb/rollback" && reply.rollback) showNotice("Policy restored as a draft revision.")
      else if (path === "evolve/reset" && reply.phase === "idle") {
        scenario.selectTask("")
        showNotice("Ready for a new run.")
      }
      else if (reply.status !== "started" && !reply.aborted) showNotice(reply.detail || reply.status || "Request declined.", "warning")
      else showNotice(reply.aborted ? "Stop requested." : "Request accepted.")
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
  const errorMessage = host?.error || evolution?.error
  const hasBlockingAlerts = Boolean(errorMessage || unconfirmed)
  const outletContext = {
    evolutionLoading: !evolution, hostLoading: !host,
    scenario, theme, trainingLogs, refreshWorkspace: () => setRevision(value => value + 1),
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

  return <SidebarProvider
    style={{"--sidebar-width":"11.75rem"} as React.CSSProperties}
    className={showContextScene ? "min-[960px]:h-dvh min-[960px]:min-h-0 min-[960px]:overflow-hidden" : undefined}
    defaultOpen={!document.cookie.split("; ").includes("sidebar_state=false")}
  >
    <WorkspaceSidebar {...outletContext}/>
    <SidebarInset className={"min-w-0 bg-background" + (showContextScene ? " min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" : "")}>
      <div className={"w-full min-w-0" + (matchPath("/settings/*", pathname) ? " flex flex-1 flex-col" : " mx-auto max-w-[120rem] p-2") + (showContextScene ? " min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" : "")}>
        <div className="mb-1.5 flex items-center md:hidden">
          <SidebarTrigger aria-label="Toggle navigation"/>
        </div>
        {showContextScene ? (
          <div
            className={
              "grid items-start gap-2 min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:grid-cols-[minmax(0,1fr)_minmax(21rem,0.92fr)] xl:grid-cols-[minmax(0,1fr)_minmax(24rem,0.96fr)] min-[1440px]:grid-cols-[minmax(0,1.08fr)_minmax(28rem,1fr)]" +
              (hasBlockingAlerts
                ? " min-[960px]:grid-rows-[auto_minmax(0,1fr)]"
                : " min-[960px]:grid-rows-[minmax(0,1fr)]")
            }
          >
            {blockingBanners && (
              <div className="min-w-0 min-[960px]:col-start-1 min-[960px]:row-start-1">
                {blockingBanners}
              </div>
            )}
            <aside
              aria-label="Live robot observation"
              className={
                "min-w-0 min-[960px]:col-start-2 min-[960px]:row-start-1 min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:overflow-hidden" +
                (hasBlockingAlerts ? " min-[960px]:row-span-2" : "")
              }
            >
              <LiveContext key={hostEpoch} host={host?.data}/>
            </aside>
            <div
              className={
                "work-column min-w-0 min-[960px]:col-start-1 min-[960px]:h-full min-[960px]:min-h-0 " +
                (hasBlockingAlerts ? "min-[960px]:row-start-2" : "min-[960px]:row-start-1")
              }
            >
              <Outlet context={outletContext}/>
            </div>
          </div>
        ) : (
          <>
            {blockingBanners && <div className="mb-2">{blockingBanners}</div>}
            <Outlet context={outletContext}/>
          </>
        )}
      </div>
    </SidebarInset>
    <WorkspaceToast notice={notice} onDismiss={() => setNotice(null)}/>
  </SidebarProvider>
}

function WorkspaceSidebar({host, evo, pending, command, revision}: SidebarProps) {
  const {isMobile,open,setOpenMobile,toggleSidebar} = useSidebar()
  const {pathname} = useLocation()
  return <Sidebar collapsible="icon" className="border-r-0">
    <SidebarHeader className="flex-row items-center justify-between px-2 py-2 group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:px-0">
      <Link to="/train" aria-label="TRAX home" onClick={()=>setOpenMobile(false)} className="flex min-w-0 items-center gap-2 px-1.5 py-1 group-data-[collapsible=icon]:hidden">
        <TraxLogo className="size-6 shrink-0"/>
        <span className="font-mono text-sm font-semibold tracking-[0.18em] text-foreground">TRAX</span>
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
              <TraxLogo className="size-6 transition-opacity duration-150 group-hover/brand:opacity-0 group-focus-visible/brand:opacity-0"/>
              <IconLayoutSidebarLeftExpand aria-hidden className="absolute size-4 text-foreground opacity-0 transition-opacity duration-150 group-hover/brand:opacity-100 group-focus-visible/brand:opacity-100"/>
            </Button>
          </TooltipTrigger>
          <TooltipContent side="right">Expand navigation</TooltipContent>
        </Tooltip>
      ))}
    </SidebarHeader>
    <SidebarContent id="workspace-navigation" className="px-2">
      <SidebarGroup className="p-0">
        <SidebarMenu className="gap-0.5">{navItems.map(({to,label,icon:Icon})=><SidebarMenuItem key={to}>
          <SidebarMenuButton asChild isActive={Boolean(matchPath({path:to,end:false},pathname))} tooltip={label}
            className="h-8 rounded-lg px-2.5 text-sm font-medium">
            <NavLink to={to} onClick={()=>setOpenMobile(false)}><Icon aria-hidden/><span>{label}</span></NavLink>
          </SidebarMenuButton>
        </SidebarMenuItem>)}</SidebarMenu>
      </SidebarGroup>
    </SidebarContent>

    <SidebarFooter className="gap-1.5 p-2">
      <RobotSwitcher host={host} busy={!!evo?.busy} pending={pending} revision={revision} command={command} />
      <SidebarMenu>
        <SidebarMenuItem><SidebarMenuButton asChild aria-label="Settings" tooltip="Settings" isActive={pathname.startsWith("/settings")} className="h-8"><NavLink to="/settings" onClick={()=>setOpenMobile(false)}><IconSettings aria-hidden/><span>Settings</span></NavLink></SidebarMenuButton></SidebarMenuItem>
      </SidebarMenu>
    </SidebarFooter>
  </Sidebar>
}

export function legacyUrl() {
  const hash = location.hash.match(/^#\/(console|skills|knowledge|diagnostics|mcp|benchmarks|governance)$/)?.[1]
  if (hash) return base+(hash==="console"?"train":hash)
}
