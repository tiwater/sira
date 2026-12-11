import { Link } from "react-router"
import { executionReservesHost, useRead, type ExecutionHitlState } from "../../lib/api"
import { useWorkspace } from "../../workspace"
import { HitlExecutionPanel } from "./HitlExecutionPanel"
import { OnlineEpisodePanel } from "./OnlineEpisodePanel"
import { SkillDistillPanel } from "./SkillDistillPanel"

function useHostReserved() {
  const { hostEpoch } = useWorkspace()
  const execution = useRead<ExecutionHitlState>("execution/state", 0, 3500, hostEpoch, { keepPrevious: true })
  return executionReservesHost(execution?.data)
}

export function EvolveWorkspace() {
  const hostReserved = useHostReserved()
  return (
    <div className="work-stack mx-auto w-full max-w-5xl gap-2.5 p-2 sm:p-3">
      <SkillDistillPanel hostReserved={hostReserved} />
    </div>
  )
}

export function RunWorkspace() {
  return (
    <div className="work-stack mx-auto w-full max-w-5xl gap-2.5 p-2 sm:p-3">
      <section aria-label="Stage 2 execution" className="rounded-lg border bg-card px-3 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-medium text-foreground">Stage 2 · frozen skill</span>
          <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-2xs text-foreground">0 LLM calls</span>
        </div>
        <p className="mt-1 leading-relaxed text-muted-foreground">
          This job runs one frozen policy and the natural-language instruction. Takeover, clarification, and unknown
          receipts stay here and do not change the skill.
        </p>
      </section>
      <HitlExecutionPanel />
    </div>
  )
}

export function OnlineEpisodeWorkspace() {
  const { wsRoute } = useWorkspace()
  const hostReserved = useHostReserved()
  return (
    <div className="work-stack mx-auto w-full max-w-5xl gap-2.5 p-2 sm:p-3">
      <p className="rounded-lg border border-warning/35 bg-warning/10 px-3 py-2 text-xs leading-relaxed text-foreground">
        This page generates code on every turn. Scored work uses{" "}
        <Link className="font-medium underline" to={wsRoute("/evolve")}>
          Evolve
        </Link>{" "}
        on seen_dev, then{" "}
        <Link className="font-medium underline" to={wsRoute("/run")}>
          Run
        </Link>{" "}
        of the frozen skill.
      </p>
      <OnlineEpisodePanel hostReserved={hostReserved} />
    </div>
  )
}
