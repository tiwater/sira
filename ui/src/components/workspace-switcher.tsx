import { useState } from "react"
import { Popover } from "radix-ui"
import { IconCheck, IconFolderCode, IconPlus, IconSelector } from "@tabler/icons-react"
import { useLocation, useNavigate } from "react-router"
import { EvidenceBadge } from "./evidence-badge"
import { LoadingState } from "./loading-state"
import { Button } from "./ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "./ui/dialog"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "./ui/hover-card"
import { Input } from "./ui/input"
import { SidebarMenuButton, useSidebar } from "./ui/sidebar"
import {
  buildWorkspaceRoute,
  invalidateReadCache,
  request,
  stripWorkspacePath,
  useRead,
  type Host,
  type WorkspaceSpecItem,
  type WorkspacesCatalog,
} from "../lib/api"

const SLUG_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/

export function WorkspaceSwitcher({
  host,
  revision,
  busy,
  pending,
  onWorkspaceChanged,
}: {
  host?: Host
  revision: number
  busy: boolean
  pending: boolean
  onWorkspaceChanged: (workspace: WorkspaceSpecItem) => void
}) {
  const { isMobile, setOpenMobile } = useSidebar()
  const { pathname, search } = useLocation()
  const navigate = useNavigate()
  const { urlWorkspaceId, subPath } = stripWorkspacePath(pathname)

  const [open, setOpen] = useState(false)
  const [createOpen, setCreateOpen] = useState(false)
  const [switching, setSwitching] = useState(false)
  const [refreshTick, setRefreshTick] = useState(0)

  // New-workspace form state
  const [slug, setSlug] = useState("")
  const [name, setName] = useState("")
  const [projectGroup, setProjectGroup] = useState("LADDER")
  const [subBoard, setSubBoard] = useState("")
  const [embodimentId, setEmbodimentId] = useState("")
  const [evidenceTier, setEvidenceTier] = useState("simulator")
  const [formError, setFormError] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)

  const catalog = useRead<WorkspacesCatalog>("workspaces", revision + refreshTick, 0, undefined, {
    staleTime: 15_000,
  })
  const data = catalog?.data
  const currentId = urlWorkspaceId || data?.active_workspace_id || host?.workspace?.workspace_id || "default"
  const activeSpec: WorkspaceSpecItem | undefined =
    data?.workspaces?.find((w) => w.workspace_id === currentId) ||
    data?.active_workspace ||
    host?.workspace ||
    undefined

  const titleLabel = activeSpec?.name || currentId
  const groupSubtitle = [
    activeSpec?.project_group && activeSpec.project_group !== "default" ? activeSpec.project_group : "default",
    activeSpec?.sub_board,
  ]
    .filter(Boolean)
    .join(" · ")
  const locked = busy || pending || switching || Boolean(host?.run_state?.running)

  async function selectWorkspace(target: WorkspaceSpecItem) {
    setOpen(false)
    if (locked) return
    setSwitching(true)
    try {
      await request("workspaces/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace_id: target.workspace_id }),
      })
      const nextUrl =
        (target.workspace_id === "default" && !urlWorkspaceId
          ? subPath
          : buildWorkspaceRoute(subPath, target.workspace_id)) + search
      navigate(nextUrl)
      invalidateReadCache(undefined, true)
      setRefreshTick((v) => v + 1)
      onWorkspaceChanged(target)
      setOpenMobile(false)
    } catch (err) {
      setFormError(String(err))
    } finally {
      setSwitching(false)
    }
  }

  async function handleCreateSubmit(e: React.FormEvent) {
    e.preventDefault()
    const cleanId = slug.trim().toLowerCase()
    if (!SLUG_RE.test(cleanId)) {
      setFormError("ID must be lowercase letters, numbers, '-' or '_' (1-64 chars).")
      return
    }
    setCreating(true)
    setFormError(null)
    try {
      const res = await request<{ workspace: WorkspaceSpecItem }>("workspaces", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          workspace_id: cleanId,
          name: name.trim() || cleanId,
          project_group: projectGroup.trim() || "default",
          sub_board: subBoard.trim(),
          embodiment_id: embodimentId.trim() || host?.active_embodiment?.id || host?.driver || "unknown",
          evidence_tier: evidenceTier,
          activate: true,
        }),
      })
      setCreateOpen(false)
      setSlug("")
      setName("")
      setSubBoard("")
      const nextUrl = buildWorkspaceRoute(subPath, res.workspace.workspace_id) + search
      navigate(nextUrl)
      invalidateReadCache(undefined, true)
      setRefreshTick((v) => v + 1)
      onWorkspaceChanged(res.workspace)
      setOpenMobile(false)
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err))
    } finally {
      setCreating(false)
    }
  }

  const groupedEntries = Object.entries(data?.grouped || {})

  return (
    <>
      <Popover.Root open={open} onOpenChange={setOpen}>
        <Popover.Trigger asChild>
          <SidebarMenuButton
            aria-label={`Switch workspace: ${titleLabel}`}
            tooltip={`Workspace · ${titleLabel} (${groupSubtitle})`}
            className="h-11 gap-2 data-[state=open]:bg-sidebar-accent"
          >
            <IconFolderCode className="size-4 shrink-0 text-primary" aria-hidden />
            <span className="grid min-w-0 flex-1 text-left group-data-[collapsible=icon]:hidden">
              <span className="truncate text-xs font-semibold text-foreground">{titleLabel}</span>
              <span className="truncate font-mono text-2xs text-muted-foreground">{groupSubtitle}</span>
            </span>
            <IconSelector className="size-3.5 text-muted-foreground group-data-[collapsible=icon]:hidden" aria-hidden />
          </SidebarMenuButton>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            aria-label="Switch workspace"
            side={isMobile ? "bottom" : "right"}
            align="start"
            sideOffset={8}
            collisionPadding={8}
            className="z-50 w-80 max-w-[calc(100vw-1rem)] max-h-(--radix-popover-content-available-height) overflow-y-auto rounded-lg border bg-popover p-1.5 text-popover-foreground shadow-md"
          >
            {catalog?.error ? (
              <div className="space-y-1.5 p-2 text-xs">
                <p role="alert" className="text-destructive">
                  {catalog.error}
                </p>
                <Button size="xs" variant="outline" onClick={() => setRefreshTick((v) => v + 1)}>
                  Retry
                </Button>
              </div>
            ) : !data ? (
              <LoadingState label="Loading workspaces" />
            ) : (
              <div className="space-y-2">
                {groupedEntries.map(([group, items]) => (
                  <div key={group} className="space-y-0.5">
                    <div className="flex items-center justify-between px-2 py-1 text-2xs font-semibold tracking-wider text-muted-foreground uppercase">
                      <span>{group}</span>
                      <span className="font-mono">{items.length}</span>
                    </div>
                    {items.map((item) => {
                      const isCurrent = item.workspace_id === currentId
                      return (
                        <HoverCard key={item.workspace_id} openDelay={320}>
                          <HoverCardTrigger asChild>
                            <button
                              type="button"
                              disabled={locked}
                              aria-current={isCurrent || undefined}
                              onClick={() => void selectWorkspace(item)}
                              className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left transition-colors hover:bg-accent focus-visible:outline-ring aria-[current=true]:bg-accent disabled:opacity-60"
                            >
                              <span className="grid min-w-0 flex-1 gap-0.5">
                                <span className="truncate text-xs font-medium text-foreground">{item.name}</span>
                                <span className="flex flex-wrap items-center gap-1 font-mono text-2xs text-muted-foreground">
                                  <span className="truncate">{item.sub_board || item.workspace_id}</span>
                                  {item.evidence_tier && <EvidenceBadge source={item.evidence_tier} compact />}
                                </span>
                              </span>
                              {isCurrent && <IconCheck size={14} className="shrink-0 text-primary" aria-hidden />}
                            </button>
                          </HoverCardTrigger>
                          <HoverCardContent side="right" align="start" className="w-64 space-y-1 text-2xs">
                            <div className="font-mono font-semibold text-foreground">{item.workspace_id}</div>
                            <div className="text-muted-foreground">
                              Group: <span className="font-mono text-foreground">{item.project_group}</span>
                              {item.sub_board ? ` / ${item.sub_board}` : ""}
                            </div>
                            <div className="text-muted-foreground">
                              Embodiment: <span className="font-mono text-foreground">{item.embodiment_id}</span>
                            </div>
                            {item.description && <p className="pt-0.5 text-muted-foreground">{item.description}</p>}
                          </HoverCardContent>
                        </HoverCard>
                      )
                    })}
                  </div>
                ))}

                <div className="border-t pt-1.5">
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    disabled={locked}
                    className="w-full justify-start gap-1.5 text-xs"
                    onClick={() => {
                      setOpen(false)
                      setFormError(null)
                      setCreateOpen(true)
                    }}
                  >
                    <IconPlus size={13} aria-hidden />
                    New workspace
                  </Button>
                </div>
              </div>
            )}
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>

      <Dialog open={createOpen} onOpenChange={setCreateOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Create isolated workspace</DialogTitle>
            <DialogDescription>
              Provisions an isolated four-zone directory (<code className="font-mono text-xs">knowledge/</code>,{" "}
              <code className="font-mono text-xs">runtime/</code>, <code className="font-mono text-xs">traces/</code>,{" "}
              <code className="font-mono text-xs">recordings/</code>) with its own Git EKB.
            </DialogDescription>
          </DialogHeader>
          <form onSubmit={(e) => void handleCreateSubmit(e)} className="space-y-3 text-xs">
            <div className="grid gap-1.5 sm:grid-cols-2">
              <label className="grid gap-1">
                <span className="font-medium text-foreground">Workspace ID</span>
                <Input
                  required
                  placeholder="ladder-simpler-v02"
                  value={slug}
                  onChange={(e) => setSlug(e.target.value)}
                  className="h-8 font-mono text-xs"
                  aria-label="Workspace ID"
                />
              </label>
              <label className="grid gap-1">
                <span className="font-medium text-foreground">Display name</span>
                <Input
                  placeholder="LADDER SimplerEnv v2"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="h-8 text-xs"
                  aria-label="Display name"
                />
              </label>
            </div>
            <div className="grid gap-1.5 sm:grid-cols-2">
              <label className="grid gap-1">
                <span className="font-medium text-foreground">Project group</span>
                <Input
                  placeholder="LADDER"
                  value={projectGroup}
                  onChange={(e) => setProjectGroup(e.target.value)}
                  className="h-8 text-xs"
                  aria-label="Project group"
                />
              </label>
              <label className="grid gap-1">
                <span className="font-medium text-foreground">Sub-board</span>
                <Input
                  placeholder="simplerenv_long"
                  value={subBoard}
                  onChange={(e) => setSubBoard(e.target.value)}
                  className="h-8 font-mono text-xs"
                  aria-label="Sub-board"
                />
              </label>
            </div>
            <div className="grid gap-1.5 sm:grid-cols-2">
              <label className="grid gap-1">
                <span className="font-medium text-foreground">Embodiment ID</span>
                <Input
                  placeholder="widowx_250s"
                  value={embodimentId}
                  onChange={(e) => setEmbodimentId(e.target.value)}
                  className="h-8 font-mono text-xs"
                  aria-label="Embodiment ID"
                />
              </label>
              <label className="grid gap-1">
                <span className="font-medium text-foreground">Evidence tier</span>
                <select
                  aria-label="Evidence tier"
                  value={evidenceTier}
                  onChange={(e) => setEvidenceTier(e.target.value)}
                  className="h-8 rounded-md border bg-background px-2 text-xs text-foreground"
                >
                  <option value="simulator">Simulator</option>
                  <option value="fixture">Fixture</option>
                  <option value="recorded">Recorded</option>
                  <option value="physical_robot">Physical robot</option>
                </select>
              </label>
            </div>
            {formError && (
              <p role="alert" className="rounded border border-destructive/40 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
                {formError}
              </p>
            )}
            <DialogFooter>
              <Button type="button" size="sm" variant="outline" onClick={() => setCreateOpen(false)}>
                Cancel
              </Button>
              <Button type="submit" size="sm" disabled={creating}>
                {creating ? "Creating…" : "Create workspace"}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </>
  )
}
