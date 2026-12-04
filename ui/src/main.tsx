import { createRoot } from "react-dom/client"
import { createBrowserRouter, Navigate, RouterProvider } from "react-router"
import { Workspace, legacyUrl } from "./workspace"
import { LoadingState } from "./components/loading-state"
import { WorkspaceSettings } from "./settings"
import { Train } from "./train"
import { Execution } from "./execution"
import { Skills } from "./skills"
import { Knowledge } from "./knowledge"
import "./style.css"

function researchRoute(name: "Diagnostics" | "Mcp" | "Benchmarks" | "Governance") {
  return async () => ({ Component: (await import("./research"))[name] })
}

const legacy = legacyUrl()
if (legacy) location.replace(legacy)
else {
  const router = createBrowserRouter([{path:"/", Component:Workspace, HydrateFallback: () => <LoadingState label="Loading workspace" className="p-2" />, children:[
    {index:true, element:<Navigate to="/train" replace/>},
    {path:"settings/:section?", Component:WorkspaceSettings},
    {path:"train", Component:Train}, {path:"execution", Component:Execution}, {path:"skills", Component:Skills},
    {path:"diagnostics", lazy:researchRoute("Diagnostics")}, {path:"mcp", lazy:researchRoute("Mcp")},
    {path:"benchmarks", lazy:researchRoute("Benchmarks")}, {path:"governance", lazy:researchRoute("Governance")},
    {path:"skills/:id", Component:Skills}, {path:"knowledge", Component:Knowledge},
  ]}], {basename:"/sira"})
  createRoot(document.getElementById("root")!).render(<RouterProvider router={router}/>)
}
