import type { JournalEntry } from "../components/intent-journal"
import { useEffect, useState } from "react"

export const base = "/trax/"

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(base + "api/" + path, { cache: "no-store", ...options })
  if (!response.ok) throw new Error(`Request failed (${response.status})`)
  const data = await response.json()
  if (data.error) throw new Error(String(data.error))
  return data as T
}

// Only reads are polled. A late response must never replace another selection.
export function useRead<T>(path: string | null, revision = 0, interval = 0, retainScope?: number) {
  const [result, setResult] = useState<{path: string; revision: number; retainScope?: number; data?: T; error?: string}>()
  useEffect(() => {
    if (!path) return
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      try {
        const data = await request<T>(path!, {signal: abort.signal})
        if (!abort.signal.aborted) setResult({path: path!, revision, retainScope, data})
      } catch (err) {
        if (!abort.signal.aborted) setResult(previous => ({
          path: path!, revision, retainScope, error: String(err),
          data: retainScope !== undefined && previous?.path === path && previous?.retainScope === retainScope
            ? previous.data : undefined,
        }))
      } finally {
        if (interval && !abort.signal.aborted) timer = setTimeout(read, interval)
      }
    }
    void read()
    return () => { abort.abort(); clearTimeout(timer) }
  }, [path, revision, interval, retainScope])
  return result?.path === path && result?.retainScope === retainScope ? result : undefined
}

export interface Skill {
  skill_name: string; skill_py_path: string; skill_md_path: string; embodiment_id: string
  status: string; evidence_source: string; verified_seeds: number[]; promotion_stage?: string
  verify_detail?: string; mcp_tools_sha256?: string
}
export interface ProbeFinding {
  round:number; llm_call_id:number; wall_s:number; ast_compliant:boolean; methods_called:string[]
  error?:string; limit_refusals?:unknown[]; return_value?:unknown
  post_probe_robot?:unknown; post_probe_objects?:unknown
}
export interface ExecutionSnapshot {
  run_index:number; stage:string; label?:string; status?:string; source?:string; source_sha256?:string; methods?:string[]; git_commit?:string
}
export interface SkillPromotion {
  stage?:string; tag?:string | null; skill_path?:string; commit?:string; verified_seeds?:number[]
}
export interface RevisionBaseline {
  iter_index:number; source_sha256:string; task_passed?:boolean; wall_s?:number; call_count?:number
  evidence_source?:string; attribution?:{layer?:string; code?:string; summary?:string}
}
export interface ScenarioDefinition {
  id: string; name: string; task_id: string; instruction: string; rounds: number; revision: number
}

// Older console processes return the lowercase Codex dispatch ID as the label.
export function modelLabel(provider: string, label: string) {
  if (provider !== "codex_cli") return label
  return label.replace(/^gpt-([\d.]+)-([a-z][a-z0-9-]*)$/, (_, version, family: string) =>
    "GPT-" + version + " " + family.split("-").map(word => word[0].toUpperCase() + word.slice(1)).join(" "))
}

export function agentLabel(provider: string, fallback = provider) {
  const names: Record<string, string> = {
    codex_cli: "Codex CLI", agy_cli: "Gemini via Antigravity", dsh_cli: "DeepSeek DSH",
  }
  return names[provider] ?? fallback
}

export interface ModelCatalog {
  preferred: string
  providers: {label: string; provider: string; status: string; models: {
    key: string; label: string; enabled: boolean; recommended: boolean
    profiles: {id: string; reasoning_effort: string}[]
  }[]}[]
}

export interface Evolution {
  model_profile?: string
  scenarios: ScenarioDefinition[]
  engine?:string; kb_branch?:string
  exploration_findings: ProbeFinding[]; executed_runs: ExecutionSnapshot[]
  phase: string; busy: boolean; busy_detail: string; stop_requested: boolean; next_step: string | null
  task_id: string; task_instruction: string; task_profiles: Record<string,string>
  task_instructions: Record<string,string>; explore_rounds: number
  active_iter_index: number; available_skills: Skill[]; iterations: {iter_index: number; origin: string; source: string; source_sha256?:string; revision_baseline?:RevisionBaseline | null; unified_diff?: string; subroutines?: unknown; promotion?: SkillPromotion | null; pareto_decision?: {accepted:boolean; reason_code?:string; detail?:string}; ast_check?: unknown; attribution?: unknown; journal_entries?: JournalEntry[]; execution?: {task_passed: boolean; verify_result?: unknown; methods?: string[]}}[]
  event_log: {t: string; tag: string; msg: string}[]
  step_value_summary: {
    first_pass_iter?:number | null; first_pass_wall_s?:number | null; first_pass_calls?:number | null
    optimized_iter?:number | null; optimized_wall_s?:number | null; optimized_speedup_pct?:number | null
    last_multiseed?: {task_id:string; seeds:number[]; passed_seeds:number[]; p50_s:number; p95_s:number
      results:{seed:number; passed:boolean; wall_s:number; calls:number; detail?:string}[]
      promotion?:SkillPromotion | null} | null
    last_skill_replay_error?: {skill_py_path:string; detail:string} | null
    last_skill_replay?: {skill_py_path:string; task_passed:boolean; calls:number; wall_s:number; seed:number; methods?:string[]; attribution?:{layer?:string; code?:string; summary?:string}; journal_entries?:JournalEntry[]; verify_result?:{detail:string; status?:string}}}
}
export interface CapabilityCheck {
  status:string; detail?:string; missing_methods?:string[]
  discovered?:{execution_authority:string; perception_owner:string; sdk_version:string; sdk_contract_sha256:string; allowed_methods:string[]} | null
}
export interface Host {
  observation_id?: string
  capability_check?: CapabilityCheck
  driver: string
  evidence_source: string
  active_embodiment?: { id?: string; label?: string; evidence_source?: string } | null
  cameras: string[]
  sim_view_available?: boolean
  sim_scene_available?: boolean
  run_state?: { running: boolean }
}
export interface Knowledge {
  branch:string; tags:string[]; workspace_stats?: {sqlite_ledgers?:string[]; llm_calls_logged?:number; mcp_wire_logged?:number; recordings_count?:number}; facts_md:string; forbidden_md:string; skills:Skill[]
  git_log:{sha:string; short_sha:string; subject:string; date:string}[]
}
