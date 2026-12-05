import { useEffect, useRef, useState } from "react"
import { Link, useLocation, useSearchParams } from "react-router"
import type { Evolution, ProbeAction, ProbeFinding } from "../lib/api"
import { CodeView } from "./code-view"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./ui/tabs"

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {}
}

function phrase(value: unknown) {
  if (typeof value !== "string" || /^[\s]*[\[{]/.test(value)) return ""
  const line = value.trim().replace(/\s+/g, " ")
  return line.length > 180 ? line.slice(0, 177) + "…" : line
}

function position(value: unknown) {
  return Array.isArray(value) && value.length === 3 && value.every(Number.isFinite)
    ? `(${value.map(n => n.toFixed(3)).join(", ")}) m` : ""
}

function hostResult(action: ProbeAction) {
  if (action.host_result) return action.host_result
  // Older journals contain a preview which can end in the middle of a JSON value.
  try { return record(JSON.parse(action.result_preview || "")) } catch { return {} }
}

function words(value: string) {
  return value.replaceAll("_", " ")
}

export function describeAction(action: ProbeAction) {
  const tool = action.action || ""
  const args = action.arguments || {}
  const target = phrase(args.entity_id || args.object_id)
  const mode = words(phrase(args.task_mode))
  const point = position(args.target_world || [args.x, args.y, args.z])
  const result = hostResult(action)
  const reason = phrase(result.reason || action.telemetry?.err)
  const state = phrase(result.status || action.state)
  let title: string
  switch (tool) {
    case "assess_spatial_requirements": title = `Check ${mode || "spatial"} requirements${target ? " for " + target : ""}`; break
    case "revalidate_spatial_requirements": title = "Recheck whether the pose is usable"; break
    case "get_robot_state": title = "Read the robot’s current state"; break
    case "get_scene_objects": title = "Read the objects reported in the scene"; break
    case "evaluate_wrist_viewpoints": title = "Evaluate candidate wrist viewpoints"; break
    case "move_to_target":
    case "move_ee": title = "Request an end-effector move" + (point ? " to " + point : ""); break
    case "set_gripper": title = args.open_ratio === 0 ? "Request gripper closure" : args.open_ratio === 1 ? "Request gripper opening" : "Set the gripper opening" + (typeof args.open_ratio === "number" ? ` to ${Math.round(args.open_ratio * 100)}%` : ""); break
    case "go_home": title = "Request a return to the home pose"; break
    case "query_command_status": title = "Check the recorded status of a command"; break
    case "verify_task": title = "Check the task outcome"; break
    default: {
      const name = words(tool).replace(/[.]/g, " ")
      title = name ? name[0].toUpperCase() + name.slice(1) : "Unidentified call"
      const parameters = Object.entries(args).filter(([key, value]) =>
        key !== "command_id" && key !== "assessment_id" &&
        (typeof value === "number" || typeof value === "boolean" || Boolean(phrase(value))))
      const detail = parameters.slice(0, 3).map(([key, value]) => `${words(key)} ${phrase(value) || String(value)}`)
      if (detail.length) title += " · " + detail.join(", ")
    }
  }

  let outcome = ""
  if (state === "outcome_unconfirmed") {
    outcome = "Call attempted · outcome unconfirmed"
  } else if (tool === "verify_task" && typeof result.passed === "boolean") {
    outcome = result.passed ? "Host verification passed" : "Host verification failed"
  } else if (result.ok === false || /unknown|timeout|error|reject|refus|fail|block/i.test(state)) {
    outcome = [result.ok === false && (!state || state === "done") ? "Host reported failure" : words(state), words(reason)].filter(Boolean).join(" · ")
  } else if (tool === "revalidate_spatial_requirements" && (state || result.decision)) {
    outcome = [result.decision === "hold" ? "Hold" : words(phrase(result.decision)),
      state === "unsatisfied" ? "Requirements not met" : words(state), reason === "same_pose_revision" ? "pose revision unchanged" : words(reason)].filter(Boolean).join(" · ")
  } else if (tool === "assess_spatial_requirements" && state === "unsatisfied") {
    const exceeded = Array.isArray(result.missing_evidence) && result.missing_evidence.some(v => typeof v === "string" && v.endsWith("_stddev_exceeded"))
    outcome = exceeded || reason.includes("_stddev_exceeded") ? "Pose uncertainty exceeds the requested limit" : "Spatial requirements not met"
  } else if (tool === "evaluate_wrist_viewpoints" && reason === "no_single_candidate_meets_requirements") {
    outcome = "No single candidate meets the requirements"
  } else if (tool === "get_robot_state" && position(result.ee_pos_m)) {
    outcome = "End effector at " + position(result.ee_pos_m)
  } else if (tool === "move_ee" && result.ok === true) {
    outcome = "Host acknowledged the move" + (typeof result.tracking_error_mm === "number" ? ` · tracking error ${result.tracking_error_mm} mm` : "")
  } else if (reason) {
    outcome = words(reason)
  } else if (state === "done" || state === "ok") {
    outcome = "Host call returned"
  } else if (state) {
    outcome = "Host reported " + words(state)
  }
  return {title, outcome}
}

function recordedActions(evo: Evolution, finding: ProbeFinding) {
  const run = finding.llm_call_id == null ? undefined : evo.executed_runs?.slice().reverse().find(item => item.stage === `01_explore_r${finding.round}` &&
    (!item.scenario_key || item.scenario_key === evo.task_id) &&
    item.finding?.llm_call_id === finding.llm_call_id &&
    (!finding.probe_sha256 || item.source_sha256?.startsWith(finding.probe_sha256)))
  const calls = finding.methods_called || []
  const entries = run?.journal_entries?.filter(e => !e.action?.startsWith("sqlite.journal[")) || []
  const complete = entries.length === calls.length && entries.every((e, i) => e.action === calls[i])
  return {run, actions: complete ? entries : calls.map(action => ({action})), complete}
}

function roundOutcome(finding: ProbeFinding, actions: ProbeAction[]) {
  if (finding.ast_compliant === false) return "Code check blocked the probe."
  if (finding.error) return "Probe stopped · " + (phrase(finding.error) || "See technical details")
  const check = actions.slice().reverse().find(a => a.action === "revalidate_spatial_requirements")
  if (check?.state === "unsatisfied") {
    const delta = record(record(finding.return_value).measured).wrist_displacement_m
    const measured = Array.isArray(delta) && delta.length === 3 && delta.every(Number.isFinite)
      ? `Probe measured ${delta[2] > 0 ? "+" : ""}${(delta[2] * 1000).toFixed(1)} mm of wrist motion along Z. `
      : ""
    return measured + "Pose requirements were still unmet on recheck."
  }
  const last = actions.at(-1)
  if (last) {
    const {title, outcome} = describeAction(last)
    return outcome ? `${title} · ${outcome}` : title
  }
  return "No host calls recorded."
}

function ActionList({actions}: {actions: ProbeAction[]}) {
  return <ol className="divide-y" aria-label="Recorded actions">
    {actions.map((action, index) => {
      const {title, outcome} = describeAction(action)
      const afterMove = action.action === "get_robot_state" && actions[index - 1]?.action === "move_ee"
      return <li key={index} className="flex items-baseline gap-2 py-1.5 text-xs">
        <span className="w-5 shrink-0 text-right font-mono text-muted-foreground">{index + 1}</span>
        <div className="min-w-0 break-words"><span>{afterMove ? "Read the robot state after the move request" : title}</span>
          {outcome && <span className="block text-muted-foreground">{outcome}</span>}
        </div>
      </li>
    })}
  </ol>
}

function ProbeDetails({finding, run}: {finding: ProbeFinding; run?: Evolution["executed_runs"][number]}) {
  const [open, setOpen] = useState(false)
  return <details className="border-t pt-2 text-xs" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer text-muted-foreground">Technical details</summary>
    {open && <div className="mt-2 space-y-2">
      <div className="flex flex-wrap gap-3 text-muted-foreground">
        <span>{finding.wall_s}s · syntax {finding.ast_compliant ? "ok" : "blocked"}</span>
        {finding.llm_call_id != null && <Link className="underline" to={`/diagnostics?model=${finding.llm_call_id}`}>Model call</Link>}
        {run && <Link className="underline" to={`/diagnostics?run=${run.run_index}`}>Run #{run.run_index}</Link>}
      </div>
      <Tabs defaultValue="measurements"><TabsList>
        <TabsTrigger value="measurements">Measurements</TabsTrigger><TabsTrigger value="calls">Calls</TabsTrigger>
        {run?.source && <TabsTrigger value="source">Python</TabsTrigger>}
      </TabsList>
        <TabsContent value="measurements"><CodeView lang="json" className="max-h-64" code={JSON.stringify(finding, null, 2)}/></TabsContent>
        <TabsContent value="calls"><CodeView lang="json" className="max-h-64" code={JSON.stringify({methods: finding.methods_called, journal: run?.journal_entries, refusals: finding.limit_refusals}, null, 2)}/></TabsContent>
        {run?.source && <TabsContent value="source"><CodeView lang="python" className="max-h-64" code={run.source}/></TabsContent>}
      </Tabs>
    </div>}
  </details>
}

type Revision = Evolution["iterations"][number]

function synthesisRounds(evo: Evolution, revision?: Revision) {
  const call = evo.llm_calls?.find(c => c.origin === "llm_compile" && c.call_id === revision?.llm_meta?.call_id)
  const block = call?.prompt?.split("STAGE-1 EMPIRICAL EXPLORATION FINDINGS:\n")[1]?.split("\n\nREQUIREMENTS:")[0]
  if (!block) return []
  try {
    const inputs: unknown = JSON.parse(block)
    if (!Array.isArray(inputs)) return []
    return evo.exploration_findings.filter(f => f.probe_sha256 && inputs.some(value => {
      const item = record(value)
      return item.round === f.round && item.probe_sha256 === f.probe_sha256 && item.llm_call_id === f.llm_call_id
    })).map(f => f.round)
  } catch { return [] }
}

export function Exploration({evo, revision}: {evo: Evolution; revision?: Revision}) {
  const [params] = useSearchParams()
  const {hash} = useLocation()
  const focus = useRef<HTMLAnchorElement>(null)
  const pin = params.get("probe")
  const [closedRound, setClosedRound] = useState<number>()
  const findings = evo.exploration_findings || []
  const live = evo.active_probe
  const selected = pin ?? (!params.has("revision") && !live && findings.at(-1)?.round !== closedRound ? String(findings.at(-1)?.round) : null)
  useEffect(() => {
    if (pin && (hash === "#exploration" || hash === `#probe-${pin}`)) focus.current?.focus()
  }, [pin, hash, findings.length])
  const inputs = synthesisRounds(evo, revision)
  if (!findings.length && !live) return null
  return <section id="exploration" aria-label="Exploration" className="rounded-lg border bg-card px-3 py-2">
    <h2 className="text-sm font-semibold">Exploration</h2>
    {findings.map(finding => {
      const {run, actions, complete} = recordedActions(evo, finding)
      const expanded = selected === String(finding.round)
      const query = new URLSearchParams(params)
      if (expanded) query.delete("probe")
      else query.set("probe", String(finding.round))
      const result = record(finding.return_value)
      const question = phrase(result.prerequisite)
      const unknowns = Array.isArray(result.unknown_outcomes) ? result.unknown_outcomes.map(phrase).filter(Boolean) : []
      return <div key={finding.round} className="mt-2 border-t pt-2">
        <Link to={{search: query.toString(), hash: expanded ? "#exploration" : `#probe-${finding.round}`}}
          ref={pin === String(finding.round) ? focus : undefined} id={`probe-${finding.round}`}
          onClick={() => setClosedRound(expanded ? finding.round : undefined)}
          aria-label={`Inspect probe ${finding.round}`} aria-expanded={expanded} aria-controls={`round-actions-${finding.round}`}
          className="block rounded-sm text-xs focus-visible:outline-ring">
          <span className="flex justify-between gap-2"><strong>Recorded round {finding.round}</strong>
            <span className="text-muted-foreground">{actions.length} {actions.length === 1 ? "action" : "actions"} {expanded ? "▾" : "▸"}</span></span>
          {question && <span className="mt-1 block">{question}</span>}
          <span className="mt-0.5 block text-muted-foreground">{roundOutcome(finding, actions)}</span>
        </Link>
        <div id={`round-actions-${finding.round}`} hidden={!expanded}>
          {expanded && <div className="mt-2 space-y-2">
            {!complete && actions.length > 0 && <p className="muted">Only the sequence of calls is recorded here.</p>}
            <ActionList actions={actions}/>
            {unknowns.length > 0 && <p className="text-xs"><strong>Probe left unverified</strong> · {unknowns.join(", ")}</p>}
            <ProbeDetails finding={finding} run={run}/>
          </div>}
        </div>
      </div>
    })}
    {inputs.length > 0 && <p className="mt-2 border-t pt-2 text-xs text-muted-foreground">Revision {revision?.iter_index} was generated with findings from {inputs.length === 1 ? "round" : "rounds"} {inputs.join(", ")}.</p>}
    {live && <div className="mt-2 border-t pt-2"><h3 className="text-xs font-semibold">In progress · Round {live.round}</h3>
      {live.actions.length ? <ActionList actions={live.actions}/> : <p className="muted">Waiting for the first host response.</p>}
    </div>}
  </section>
}
