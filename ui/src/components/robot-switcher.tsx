import { useState } from "react"
import { Popover } from "radix-ui"
import { IconCheck, IconSelector } from "@tabler/icons-react"
import { Link } from "react-router"
import { RobotArmIcon } from "./robot-arm-icon"
import { LoadingState } from "./loading-state"
import { Button } from "./ui/button"
import { SidebarMenuButton, useSidebar } from "./ui/sidebar"
import { useRead, type Host } from "../lib/api"

interface Target { id: string; label: string; evidence_source: string; enabled?: boolean }
interface Catalog { active_id: string; targets: Target[]; custom_hosts_enabled?: boolean }

function environment(source?: string) {
  if (source === "physical_robot") return "Physical robot"
  if (source === "recorded_data") return "Recorded data"
  return source ? source.charAt(0).toUpperCase() + source.slice(1).replaceAll("_", " ") : ""
}

export function RobotSwitcher({ host, revision, busy, pending, command }: {
  host?: Host; revision: number; busy: boolean; pending: boolean
  command: (path: string, payload: object) => Promise<void>
}) {
  const { isMobile, setOpenMobile } = useSidebar()
  const [open, setOpen] = useState(false)
  const [choice, setChoice] = useState("")
  const catalog = useRead<Catalog>(open ? "embodiments" : null, revision)
  const active = host?.active_embodiment
  const label = active?.label || "Choose robot"
  const source = environment(active?.evidence_source || host?.evidence_source)
  const selected = catalog?.data?.targets.find(t => t.id === choice && t.enabled !== false && t.id !== catalog.data?.active_id)
  const locked = busy || pending || !!host?.run_state?.running
  function changeOpen(next: boolean) {
    setChoice("")
    setOpen(next)
  }
  return <Popover.Root open={open} onOpenChange={changeOpen}>
    <Popover.Trigger asChild>
      <SidebarMenuButton aria-label={`Switch robot: ${label}`} tooltip={`Switch robot · ${label}`}
        className="h-12 gap-2 data-[state=open]:bg-sidebar-accent">
        <RobotArmIcon aria-hidden />
        <span className="grid min-w-0 flex-1 text-left group-data-[collapsible=icon]:hidden">
          <span className="truncate text-sm font-medium">{label.replace(/\s*\([^)]*\)$/, "") || label}</span>
          <span className="truncate text-xs text-muted-foreground">{source || "Robot connection"}</span>
        </span>
        <IconSelector className="size-3.5 text-muted-foreground group-data-[collapsible=icon]:hidden" aria-hidden />
      </SidebarMenuButton>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content aria-label="Switch robot" side={isMobile ? "top" : "right"} align="end" sideOffset={8}
        collisionPadding={8} className="z-50 w-80 max-w-[calc(100vw-1rem)] max-h-(--radix-popover-content-available-height) overflow-y-auto rounded-lg border bg-popover p-1.5 text-popover-foreground shadow-md">
        {catalog?.error ? <p role="alert" className="p-2 text-sm">{catalog.error}</p>
          : !catalog?.data ? <LoadingState label="Loading robots" />
          : <>
            {catalog.data.targets.length === 0 && <p className="p-2 text-sm">No robots available.</p>}
            <div className="grid gap-1.5">
              {catalog.data.targets.map(target => {
                const current = target.id === catalog.data?.active_id
                return <button key={target.id} type="button" disabled={locked || target.enabled === false}
                  aria-pressed={target.id === (selected?.id ?? catalog.data?.active_id)}
                  onClick={() => setChoice(target.id)}
                  className="flex w-full items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left hover:bg-accent focus-visible:outline-ring aria-pressed:bg-accent disabled:opacity-60">
                  <span className="grid min-w-0">
                    <span className="wrap-anywhere text-sm font-medium">{target.label}</span>
                    <span className="text-xs text-muted-foreground">{environment(target.evidence_source)}{current ? " · Active" : ""}</span>
                  </span>
                  {target.id === (selected?.id ?? catalog.data?.active_id) && <IconCheck size={15} className="shrink-0 text-primary" aria-hidden />}
                </button>
              })}
            </div>
            {(busy || host?.run_state?.running) && <p className="p-2 text-xs text-muted-foreground">Switching is available when the run finishes.</p>}
            {selected && <div className="flex justify-end gap-1 pt-2">
              <Button size="xs" variant="ghost" onClick={() => changeOpen(false)}>Cancel</Button>
              <Button size="xs" disabled={locked} onClick={() => {
                changeOpen(false)
                void command("embodiment/switch", {target_id: selected.id})
              }}>Switch robot</Button>
            </div>}
            {catalog.data.custom_hosts_enabled && <Link className="block px-2.5 py-2 text-xs underline" to="/benchmarks?view=hosts#custom-host"
              onClick={() => { changeOpen(false); setOpenMobile(false) }}>Connect another robot</Link>}
          </>}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}
