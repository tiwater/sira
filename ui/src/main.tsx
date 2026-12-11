import { createRoot } from "react-dom/client"
import { createBrowserRouter, Navigate, RouterProvider } from "react-router"
import { LoadingState } from "./components/loading-state"
import { TooltipProvider } from "./components/ui/tooltip"
import { EvolveWorkspace, OnlineEpisodeWorkspace, RunWorkspace } from "./pages/ops/OperationsPage"
import { SkillsAndKnowledgePage } from "./pages/skills/SkillsAndKnowledgePage"
import { WorkspaceSettings } from "./settings"
import { SpatialStage } from "./spatial/SpatialStage"
import { legacyUrl, Workspace } from "./workspace"
import "./style.css"

const lazyAudit = async () => ({ Component: (await import("./pages/audit/AuditAndGovernancePage")).AuditAndGovernancePage })
const lazyMcp = async () => ({ Component: (await import("./pages/mcp/McpWorkbenchPage")).McpWorkbenchPage })
const lazyBenchmarks = async () => ({ Component: (await import("./pages/benchmarks/BenchmarksPage")).BenchmarksPage })

function StandaloneSpatialViewer() {
  return (
    <TooltipProvider delayDuration={180}>
      <main className="h-dvh w-screen overflow-hidden bg-background p-2">
        <SpatialStage active standalone />
      </main>
    </TooltipProvider>
  )
}

const legacy = legacyUrl()
if (legacy) {
  location.replace(legacy)
} else {
  const workspaceChildren = [
    { index: true, element: <Navigate to="evolve" replace /> },
    { path: "evolve", Component: EvolveWorkspace },
    { path: "train", Component: EvolveWorkspace },
    { path: "run", Component: RunWorkspace },
    { path: "execution", Component: RunWorkspace },
    { path: "ops", Component: OnlineEpisodeWorkspace },
    { path: "skills", Component: SkillsAndKnowledgePage },
    { path: "skills/:id", Component: SkillsAndKnowledgePage },
    { path: "knowledge", Component: SkillsAndKnowledgePage },
    { path: "audit", lazy: lazyAudit },
    { path: "diagnostics", lazy: lazyAudit },
    { path: "governance", lazy: lazyAudit },
    { path: "mcp", lazy: lazyMcp },
    { path: "benchmarks", lazy: lazyBenchmarks },
    { path: "settings/:section?", Component: WorkspaceSettings },
  ]
  const router = createBrowserRouter(
    [
      { path: "/evidencescene/viewer", Component: StandaloneSpatialViewer },
      {
        path: "/w/:workspaceId",
        Component: Workspace,
        HydrateFallback: () => <LoadingState label="Loading workspace" className="p-2" />,
        children: workspaceChildren,
      },
      {
        path: "/",
        Component: Workspace,
        HydrateFallback: () => <LoadingState label="Loading workspace" className="p-2" />,
        children: workspaceChildren,
      },
    ],
    { basename: "/sira" }
  )
  createRoot(document.getElementById("root")!).render(<RouterProvider router={router} />)
}
