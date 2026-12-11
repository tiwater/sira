/** 6-View Consolidated Navigation Sidebar for SIRA UI v2. */
import { useEffect, useState } from "react"
import { Link, matchPath, NavLink, useLocation } from "react-router"
import {
  IconChartBar,
  IconComponents,
  IconLayoutSidebarLeftCollapse,
  IconLayoutSidebarLeftExpand,
  IconMcp,
  IconRefreshDot,
  IconSettings,
  IconShieldCheck,
} from "@tabler/icons-react"
import { PaneResizer } from "../components/pane-resizer"
import { RobotArmIcon } from "../components/robot-arm-icon"
import { RobotSwitcher } from "../components/robot-switcher"
import { SiraLogo } from "../components/sira-logo"
import { WorkspaceSwitcher } from "../components/workspace-switcher"
import { Button } from "../components/ui/button"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  useSidebar,
} from "../components/ui/sidebar"
import { Tooltip, TooltipContent, TooltipTrigger } from "../components/ui/tooltip"
import {
  buildWorkspaceRoute,
  prefetchRead,
  stripWorkspacePath,
  type Evolution,
  type Host,
  type WorkspaceSpecItem,
} from "../lib/api"

export const primaryNavItems = [
  { to: "/evolve", aliases: ["/evolve", "/train"], label: "Evolve", title: "Stage 1 evolution", icon: IconRefreshDot },
  { to: "/run", aliases: ["/run", "/execution"], label: "Run", title: "Frozen execution", icon: RobotArmIcon },
  { to: "/skills", aliases: ["/skills", "/knowledge"], label: "Skills", title: "Skills & Knowledge", icon: IconComponents },
  { to: "/audit", aliases: ["/audit", "/diagnostics", "/governance"], label: "Evidence", title: "Receipts & routes", icon: IconShieldCheck },
]

export const footerNavItems = [
  { to: "/benchmarks", aliases: ["/benchmarks"], label: "Verify", title: "Leaderboards", icon: IconChartBar },
  { to: "/mcp", aliases: ["/mcp"], label: "Inspect", title: "MCP contract", icon: IconMcp },
  { to: "/settings", aliases: ["/settings"], label: "Settings", title: "Settings", icon: IconSettings },
]

export function isNavActive(aliases: string[], pathname: string): boolean {
  const { subPath } = stripWorkspacePath(pathname)
  return aliases.some((p) => Boolean(matchPath({ path: p, end: false }, subPath)))
}

function prefetchRoute(to: string, evo?: Evolution) {
  if (to === "/evolve") {
    prefetchRead("evolve/state", undefined, 5_000)
  } else if (to === "/run") {
    prefetchRead("execution/state", undefined, 5_000)
  } else if (to === "/skills") {
    prefetchRead("kb/state", undefined, 20_000)
    const first = evo?.available_skills?.[0]
    if (first?.skill_py_path) prefetchRead("kb/file?" + new URLSearchParams({ path: first.skill_py_path }), undefined, 30_000)
  } else if (to === "/audit") {
    prefetchRead("audit/ledger", undefined, 15_000)
    prefetchRead("diagnostics/traces", undefined, 15_000)
  } else if (to === "/mcp") {
    prefetchRead("mcp/state", undefined, 30_000)
  } else if (to === "/benchmarks") {
    prefetchRead("benchmarks/overview", undefined, 20_000)
    prefetchRead("embodiments", undefined, 30_000)
  } else if (to === "/settings") {
    prefetchRead("settings/models", undefined, 30_000)
  }
}

export function WorkspaceSidebar({
  host,
  evo,
  episodeRunning,
  pending,
  command,
  onWorkspaceChanged,
  revision,
  unreconciledCount,
  syncDegraded,
  lastSyncAt,
}: {
  host?: Host
  evo?: Evolution
  episodeRunning?: boolean
  pending: boolean
  command: (path: string, payload: object) => Promise<void>
  onWorkspaceChanged: (workspace: WorkspaceSpecItem) => void
  revision: number
  unreconciledCount: number
  syncDegraded: boolean
  lastSyncAt?: number
}) {
  const { isMobile, open, setOpenMobile, toggleSidebar } = useSidebar()
  const { pathname } = useLocation()
  const { urlWorkspaceId } = stripWorkspacePath(pathname)
  const wsHref = (target: string) => buildWorkspaceRoute(target, urlWorkspaceId)
  const [nowMs, setNowMs] = useState(() => Date.now())
  useEffect(() => {
    if (!syncDegraded) return
    const timer = setInterval(() => setNowMs(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [syncDegraded])

  const staleSec = syncDegraded && lastSyncAt ? Math.max(1, Math.round((nowMs - lastSyncAt) / 1000)) : null
  const onEvolve = isNavActive(["/evolve", "/train"], pathname)
  const opsBusy = Boolean(evo?.busy || episodeRunning)
  const activeStage = episodeRunning
    ? "Online episode"
    : evo?.pending_llm_call
      ? "LLM synthesis"
      : evo?.phase === "exploring"
        ? "Exploring"
        : evo?.phase === "executing"
          ? "Executing"
          : evo?.phase === "verifying"
            ? "Verifying"
            : evo?.phase || "Running"

  return (
    <Sidebar collapsible="icon" className="border-r-0">
      {!isMobile && open && <PaneResizer pane="sidebar" />}
      <SidebarHeader className="gap-2 p-2">
        <div className="flex items-center justify-between group-data-[collapsible=icon]:justify-center">
          <Link
            to={wsHref("/ops")}
            aria-label="SIRA home"
            onClick={() => setOpenMobile(false)}
            className="flex min-w-0 items-center gap-2 px-1.5 py-1 group-data-[collapsible=icon]:hidden"
          >
            <SiraLogo className="size-6 shrink-0" />
            <span className="font-mono text-sm font-semibold tracking-[0.18em] text-foreground">SIRA</span>
          </Link>
          {!isMobile &&
            (open ? (
              <Button
                type="button"
                variant="ghost"
                size="icon-xs"
                className="shrink-0 text-muted-foreground"
                aria-label="Collapse navigation"
                aria-expanded={true}
                aria-controls="workspace-navigation"
                onClick={toggleSidebar}
              >
                <IconLayoutSidebarLeftCollapse className="size-4" aria-hidden />
              </Button>
            ) : (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon-xs"
                    className="group/brand relative size-7 shrink-0 rounded-md p-0 hover:bg-sidebar-accent"
                    aria-label="Expand navigation"
                    aria-expanded={false}
                    aria-controls="workspace-navigation"
                    onClick={toggleSidebar}
                  >
                    <SiraLogo className="size-6 transition-opacity duration-150 group-hover/brand:opacity-0 group-focus-visible/brand:opacity-0" />
                    <IconLayoutSidebarLeftExpand
                      aria-hidden
                      className="absolute size-4 text-foreground opacity-0 transition-opacity duration-150 group-hover/brand:opacity-100 group-focus-visible/brand:opacity-100"
                    />
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="right">Expand navigation</TooltipContent>
              </Tooltip>
            ))}
        </div>
        <WorkspaceSwitcher
          host={host}
          busy={opsBusy}
          pending={pending}
          revision={revision}
          onWorkspaceChanged={onWorkspaceChanged}
        />
        <RobotSwitcher host={host} busy={opsBusy} pending={pending} revision={revision} command={command} />
      </SidebarHeader>

      <SidebarContent id="workspace-navigation" className="px-2">
        <SidebarGroup className="p-0">
          <SidebarMenu className="gap-0.5">
            {primaryNavItems.map(({ to, aliases, label, icon: Icon }) => (
              <SidebarMenuItem key={to}>
                <SidebarMenuButton
                  asChild
                  isActive={isNavActive(aliases, pathname)}
                  tooltip={label}
                  className="h-8 rounded-lg px-2.5 text-sm font-medium"
                >
                  <NavLink
                    to={wsHref(to)}
                    onClick={() => setOpenMobile(false)}
                    onMouseEnter={() => prefetchRoute(to, evo)}
                    onFocus={() => prefetchRoute(to, evo)}
                  >
                    <Icon aria-hidden />
                    <span className="min-w-0 flex-1 truncate">{label}</span>
                    {to === "/evolve" && opsBusy && (
                      <span
                        className="status-dot ml-auto shrink-0 group-data-[collapsible=icon]:hidden"
                        data-busy={true}
                        title={evo?.busy_detail || activeStage}
                        aria-label="Run active"
                      />
                    )}
                    {to === "/audit" && unreconciledCount > 0 && (
                      <span
                        className="ml-auto shrink-0 rounded bg-warning/20 px-1.5 py-0.25 font-mono text-2xs font-medium text-foreground ring-1 ring-warning/40 tabular-nums group-data-[collapsible=icon]:hidden"
                        title={`${unreconciledCount} unreconciled SQLite WAL intent-journal receipt(s)`}
                      >
                        {unreconciledCount}
                      </span>
                    )}
                  </NavLink>
                </SidebarMenuButton>
              </SidebarMenuItem>
            ))}
          </SidebarMenu>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter className="gap-1.5 p-2">
        {opsBusy && !onEvolve && (
          <Link
            to={wsHref("/evolve")}
            onClick={() => setOpenMobile(false)}
            title={evo?.busy_detail || activeStage}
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
          {footerNavItems.map(({ to, aliases, label, icon: Icon }) => (
            <SidebarMenuItem key={to}>
              <SidebarMenuButton
                asChild
                aria-label={label}
                tooltip={label}
                isActive={isNavActive(aliases, pathname)}
                className="h-8 rounded-lg px-2.5 text-sm font-medium"
              >
                <NavLink
                  to={wsHref(to)}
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
  )
}
