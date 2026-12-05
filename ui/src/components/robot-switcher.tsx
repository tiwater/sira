import { useState } from "react"
import { Popover } from "radix-ui"
import { IconCheck, IconSelector } from "@tabler/icons-react"
import { Link } from "react-router"
import { RobotArmIcon } from "./robot-arm-icon"
import { EvidenceBadge, evidenceSourceLabel } from "./evidence-badge"
import { LoadingState } from "./loading-state"
import { Button } from "./ui/button"
import { SidebarMenuButton, useSidebar } from "./ui/sidebar"
import { useRead, type Host } from "../lib/api"

interface Target { id: string; label: string; evidence_source: string; enabled?: boolean }
interface Catalog { active_id: string; targets: Target[]; custom_hosts_enabled?: boolean }

export function RobotSwitcher({ host, revision, busy, pending, command }: {
  host?: Host; revision: number; busy: boolean; pending: boolean
  command: (path: string, payload: object) => Promise<void>
}) {
  const { isMobile, setOpenMobile } = useSidebar()
  const [open, setOpen] = useState(false)
  const [retry, setRetry] = useState(0)
  const catalog = useRead<Catalog>(open ? "embodiments" : null, revision + retry, 0, undefined, { staleTime: 30_000 })
  const active = host?.active_embodiment
  const label = active?.label || "Choose robot"
  const rawSource = active?.evidence_source || host?.evidence_source
  const source = rawSource ? evidenceSourceLabel(rawSource) : ""
  const modeQualifier = /\bLocal\b/i.test(label) ? "Local" : /\bLive\b/i.test(label) ? "Live" : ""
  const subtitle = [source, modeQualifier].filter(Boolean).join(" · ")
  const isPhysical = rawSource === "physical_robot"
  const locked = busy || pending || !!host?.run_state?.running
  return <Popover.Root open={open} onOpenChange={setOpen}>
    <Popover.Trigger asChild>
      <SidebarMenuButton aria-label={`Switch robot: ${label}`} tooltip={`Switch robot · ${label}${source ? ` (${source})` : ""}`}
        className="h-12 gap-2 data-[state=open]:bg-sidebar-accent">
        <RobotArmIcon aria-hidden />
        <span className="grid min-w-0 flex-1 text-left group-data-[collapsible=icon]:hidden">
          <span className="truncate text-sm font-medium">{label.replace(/\s*\([^)]*\)$/, "") || label}</span>
          <span className={`truncate text-xs ${isPhysical ? "font-semibold text-destructive" : "text-muted-foreground"}`}>
            {subtitle || "Robot connection"}
          </span>
        </span>
        <IconSelector className="size-3.5 text-muted-foreground group-data-[collapsible=icon]:hidden" aria-hidden />
      </SidebarMenuButton>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content aria-label="Switch robot" side={isMobile ? "bottom" : "right"} align="start" sideOffset={8}
        collisionPadding={8} className="z-50 w-max min-w-72 max-w-[min(38rem,var(--radix-popover-content-available-width),calc(100vw-1rem))] max-h-(--radix-popover-content-available-height) overflow-y-auto rounded-lg border bg-popover p-1.5 text-popover-foreground shadow-md">
        {catalog?.error ? <div className="space-y-1 p-2">
          <p role="alert" className="text-sm">Couldn’t load the robot list.</p>
          <Button size="xs" variant="outline" disabled={catalog.revision !== revision + retry}
            onClick={() => setRetry(value => value + 1)}>Retry</Button>
        </div>
          : !catalog?.data ? <LoadingState label="Loading robots" />
          : <>
            {catalog.data.targets.length === 0 && <p className="p-2 text-sm">No robots available.</p>}
            <div className="grid gap-1.5">
              {catalog.data.targets.map(target => {
                const current = target.id === catalog.data?.active_id
                return <button key={target.id} type="button" disabled={locked || target.enabled === false}
                  aria-current={current || undefined}
                  onClick={() => {
                    setOpen(false)
                    if (!current) void command("embodiment/switch", {target_id: target.id})
                  }}
                  className="flex w-full items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left hover:bg-accent focus-visible:outline-ring aria-[current=true]:bg-accent disabled:opacity-60">
                  <span className="grid min-w-0 gap-0.5">
                    <span className="break-words text-sm font-medium">{target.label}</span>
                    <span className="flex flex-wrap items-center gap-1.5">
                      <EvidenceBadge source={target.evidence_source} compact />
                      {current && <span className="text-2xs text-muted-foreground">· Active</span>}
                    </span>
                  </span>
                  {current && <IconCheck size={15} className="shrink-0 text-primary" aria-hidden />}
                </button>
              })}
            </div>
            {(busy || host?.run_state?.running) && <p className="p-2 text-xs text-muted-foreground">Switching is available when the run finishes.</p>}
            {catalog.data.custom_hosts_enabled && <Link className="block px-2.5 py-2 text-xs underline" to="/benchmarks?view=hosts#custom-host"
              onClick={() => { setOpen(false); setOpenMobile(false) }}>Connect another robot</Link>}
          </>}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
