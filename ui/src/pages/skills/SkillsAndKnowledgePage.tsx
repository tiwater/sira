import { useLocation, useNavigate, useSearchParams } from "react-router"
import { IconBook, IconSparkles } from "@tabler/icons-react"
import { SimpleTooltip } from "../../components/ui/tooltip"
import { stripWorkspacePath } from "../../lib/api"
import { useWorkspace } from "../../workspace"
import { KnowledgeRepositoryPanel } from "./KnowledgeRepositoryPanel"
import { SkillsCatalogPanel } from "./SkillsCatalogPanel"

export function SkillsAndKnowledgePage() {
  const { pathname } = useLocation()
  const { subPath } = stripWorkspacePath(pathname)
  const { wsRoute } = useWorkspace()
  const navigate = useNavigate()
  const [params] = useSearchParams()

  const activeSection =
    subPath === "/knowledge" ||
    params.get("section") === "kb" ||
    ["facts", "forbidden", "history", "eval_log"].includes(params.get("view") || "")
      ? "kb"
      : "catalog"

  return (
    <div className="work-stack gap-2.5">
      <nav
        aria-label="Skills and knowledge sections"
        className="flex shrink-0 flex-wrap items-center gap-1 rounded-lg border bg-muted/50 p-1 text-xs"
      >
        <SimpleTooltip content="Promoted Python skills & 0-LLM replay">
          <button
            type="button"
            aria-pressed={activeSection === "catalog"}
            onClick={() => navigate(wsRoute("/skills"))}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors ${
              activeSection === "catalog"
                ? "bg-card text-foreground shadow-xs ring-1 ring-border"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            }`}
          >
            <IconSparkles size={14} aria-hidden />
            <span>Skills</span>
          </button>
        </SimpleTooltip>
        <SimpleTooltip content="FACTS.md calibration, BENCHMARK_LOG.md, FORBIDDEN.md & Git EKB">
          <button
            type="button"
            aria-pressed={activeSection === "kb"}
            onClick={() => navigate(wsRoute("/knowledge"))}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors ${
              activeSection === "kb"
                ? "bg-card text-foreground shadow-xs ring-1 ring-border"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            }`}
          >
            <IconBook size={14} aria-hidden />
            <span>Knowledge</span>
          </button>
        </SimpleTooltip>
      </nav>

      {activeSection === "kb" ? <KnowledgeRepositoryPanel /> : <SkillsCatalogPanel />}
    </div>
  )
}
