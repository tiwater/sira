import type { JournalEntry } from "../components/intent-journal"
import { useEffect, useRef, useState } from "react"

export const base = "/sira/"

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(base + "api/" + path, { cache: "no-store", ...options })
  if (!response.ok) throw new Error(`Request failed (${response.status})`)
  const data = await response.json()
  if (data.error) throw new Error(String(data.error))
  return data as T
}

interface CacheEntry {
  data: unknown
  revision: number
  fetchedAt: number
}

const MAX_CACHE_ENTRIES = 160
const readCache = new Map<string, CacheEntry>()
const inFlightReads = new Map<string, Promise<unknown>>()
const cacheListeners = new Map<string, Set<() => void>>()

function makeCacheKey(path: string, retainScope?: number) {
  return retainScope !== undefined ? `${retainScope}|${path}` : path
}

function setCacheEntry(key: string, entry: CacheEntry) {
  if (readCache.has(key)) readCache.delete(key)
  readCache.set(key, entry)
  if (readCache.size > MAX_CACHE_ENTRIES) {
    const oldest = readCache.keys().next().value
    if (oldest !== undefined) readCache.delete(oldest)
  }
  const listeners = cacheListeners.get(key)
  if (listeners) {
    for (const notify of listeners) notify()
  }
}

function subscribeCache(key: string, listener: () => void) {
  let set = cacheListeners.get(key)
  if (!set) {
    set = new Set()
    cacheListeners.set(key, set)
  }
  set.add(listener)
  return () => {
    set?.delete(listener)
    if (set?.size === 0) cacheListeners.delete(key)
  }
}

/** Write fresh server data directly into the shared SWR cache so other views update without a flash. */
export function seedReadCache<T>(path: string, data: T, retainScope?: number, revision = 0) {
  const key = makeCacheKey(path, retainScope)
  const prev = readCache.get(key)
  setCacheEntry(key, {
    data,
    revision: Math.max(revision, prev?.revision ?? 0),
    fetchedAt: Date.now(),
  })
}

/** Mark cached entries stale (or remove them when hard=true) so the next mount/poll revalidates immediately. */
export function invalidateReadCache(prefix?: string, hard = false) {
  for (const [key, entry] of [...readCache.entries()]) {
    const path = key.includes("|") ? key.slice(key.indexOf("|") + 1) : key
    if (!prefix || path.startsWith(prefix)) {
      if (hard) readCache.delete(key)
      else readCache.set(key, { ...entry, fetchedAt: 0 })
    }
  }
}

function fetchDeduplicated<T>(path: string, key: string): Promise<T> {
  const existing = inFlightReads.get(key)
  if (existing) return existing as Promise<T>
  const promise = request<T>(path).finally(() => {
    if (inFlightReads.get(key) === promise) inFlightReads.delete(key)
  })
  inFlightReads.set(key, promise)
  return promise
}

/** Warm a read endpoint in the background without blocking or throwing. */
export function prefetchRead<T>(path: string, retainScope?: number, staleTime = 10_000) {
  const key = makeCacheKey(path, retainScope)
  const cached = readCache.get(key)
  if (cached && Date.now() - cached.fetchedAt < staleTime) return
  void fetchDeduplicated<T>(path, key)
    .then((data) => {
      const prev = readCache.get(key)
      setCacheEntry(key, { data, revision: prev?.revision ?? 0, fetchedAt: Date.now() })
    })
    .catch(() => {})
}

export interface ReadOptions {
  /** Skip immediate re-fetch when cached data is newer than this many milliseconds (ignored when revision bumps). */
  staleTime?: number
  /** Keep showing the previous path's data while a newly selected path loads for the first time. */
  keepPrevious?: boolean
  /** Pause network fetches & polling timers while keeping any cached data mounted and visible. */
  enabled?: boolean
}

export interface ReadResult<T> {
  path: string
  revision: number
  retainScope?: number
  data?: T
  error?: string
  fetchedAt?: number
}

// Stale-while-revalidate read hook with in-flight deduplication and host-scope isolation.
// A late response must never replace another selection.
export function useRead<T>(
  path: string | null,
  revision = 0,
  interval = 0,
  retainScope?: number,
  options?: ReadOptions
): ReadResult<T> | undefined {
  const staleTime = options?.staleTime ?? (interval > 0 ? 0 : 2500)
  const keepPrevious = options?.keepPrevious ?? false
  const enabled = options?.enabled ?? true
  const cacheKey = path ? makeCacheKey(path, retainScope) : null

  const [result, setResult] = useState<ReadResult<T> | undefined>(() => {
    if (!path || !cacheKey) return undefined
    const cached = readCache.get(cacheKey)
    return cached
      ? { path, revision: cached.revision, retainScope, data: cached.data as T, fetchedAt: cached.fetchedAt }
      : undefined
  })
  const lastValidRef = useRef<ReadResult<T> | undefined>(
    result?.data !== undefined ? result : undefined
  )
  if (result?.data !== undefined && result.retainScope === retainScope) {
    lastValidRef.current = result
  }

  useEffect(() => {
    if (!path || !cacheKey) return
    let active = true
    let timer: ReturnType<typeof setTimeout>

    const syncFromCache = () => {
      if (!active) return
      const entry = readCache.get(cacheKey)
      if (entry) {
        setResult((prev) =>
          prev?.path === path &&
          prev.retainScope === retainScope &&
          prev.data === entry.data &&
          prev.revision === entry.revision &&
          prev.fetchedAt === entry.fetchedAt &&
          !prev.error
            ? prev
            : { path, revision: entry.revision, retainScope, data: entry.data as T, fetchedAt: entry.fetchedAt }
        )
      }
    }

    const unsubscribe = subscribeCache(cacheKey, syncFromCache)

    async function read() {
      try {
        const data = await fetchDeduplicated<T>(path!, cacheKey!)
        if (!active) return
        const fetchedAt = Date.now()
        setCacheEntry(cacheKey!, { data, revision, fetchedAt })
        setResult({ path: path!, revision, retainScope, data, fetchedAt })
      } catch (err) {
        if (!active) return
        const cached = readCache.get(cacheKey!)
        setResult((previous) => ({
          path: path!,
          revision,
          retainScope,
          error: String(err),
          fetchedAt: previous?.fetchedAt ?? cached?.fetchedAt,
          data:
            retainScope !== undefined && previous?.path === path && previous?.retainScope === retainScope
              ? previous.data
              : retainScope !== undefined && cached
                ? (cached.data as T)
                : undefined,
        }))
      } finally {
        if (interval && active) timer = setTimeout(read, interval)
      }
    }

    const cached = readCache.get(cacheKey)
    if (cached) syncFromCache()
    if (!enabled) {
      return () => {
        active = false
        unsubscribe()
        clearTimeout(timer)
      }
    }
    const isFresh = Boolean(cached && cached.revision >= revision && staleTime > 0 && Date.now() - cached.fetchedAt < staleTime)
    if (isFresh) {
      if (interval) timer = setTimeout(read, interval)
    } else {
      void read()
    }

    return () => {
      active = false
      unsubscribe()
      clearTimeout(timer)
    }
  }, [path, cacheKey, revision, interval, retainScope, staleTime, enabled])

  if (!path || !cacheKey) return undefined
  if (result?.path === path && result?.retainScope === retainScope) return result
  const cached = readCache.get(cacheKey)
  if (cached) return { path, revision: cached.revision, retainScope, data: cached.data as T, fetchedAt: cached.fetchedAt }
  const prev = lastValidRef.current
  if (keepPrevious && prev && prev.retainScope === retainScope && prev.data !== undefined) {
    return prev
  }
  return undefined
}

export interface Skill {
  skill_name: string; skill_py_path: string; skill_md_path: string; embodiment_id: string
  status: string; evidence_source: string; verified_seeds: number[]; promotion_stage?: string
  verify_detail?: string; verify_metrics?: Record<string, unknown>; mcp_tools_sha256?: string
}
export interface ProbeFinding {
  round:number; llm_call_id:number; wall_s:number; ast_compliant:boolean; methods_called:string[]
  error?:string; limit_refusals?:unknown[]; return_value?:unknown
  post_probe_robot?:unknown; post_probe_objects?:unknown
}
export interface ExecutionSnapshot {
  run_index:number; iter_index?:number | null; stage:string; label?:string; status?:string; source?:string; source_sha256?:string; methods?:string[]; git_commit?:string
}
export interface EvolutionLlmCall {
  call_id: number
  iter_index?: number | null
  origin?: string
  provider?: string
  model?: string
  reasoning_effort?: string
  status?: string
  started_utc?: string
  recorded_utc?: string
  wall_s?: number
  prompt_chars?: number
  response_chars?: number
  prompt?: string
  raw_response?: string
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

export interface McpToolStat {
  tool: string
  calls: number
  total_ms: number
  avg_ms: number
  p95_ms: number
}
export interface ExecutionProfile {
  total_calls?: number
  read_only_calls?: number
  non_idempotent_calls?: number
  total_mcp_ms?: number
  p50_call_ms?: number
  p95_call_ms?: number
  bottleneck_tool?: string | null
  by_tool?: McpToolStat[]
  redundant_consecutive_calls?: unknown[]
  optimization_hints?: string[]
}
export interface IterationExecution {
  task_passed: boolean
  host_runtime_status?: string
  wall_s?: number
  methods?: string[]
  profile?: ExecutionProfile | null
  limit_refusals?: unknown[]
  duplicate_non_idempotent?: boolean
  unknown_events_observed?: number
  queried_after_unknown?: boolean
  runtime_error?: string | null
  verify_result?: { passed?: boolean; status?: string; detail?: string; metrics?: Record<string, unknown> } | null
}
export interface Evolution {
  model_profile?: string
  scenarios: ScenarioDefinition[]
  engine?:string; kb_branch?:string
  exploration_findings: ProbeFinding[]; executed_runs: ExecutionSnapshot[]
  llm_calls?: EvolutionLlmCall[]; pending_llm_call?: EvolutionLlmCall | null; m1_archive?: Record<string, unknown>
  phase: string; busy: boolean; busy_detail: string; stop_requested: boolean; next_step: string | null
  task_id: string; task_instruction: string; task_profiles: Record<string,string>
  task_instructions: Record<string,string>; explore_rounds: number
  active_iter_index: number; available_skills: Skill[]; iterations: {iter_index: number; origin: string; source: string; source_sha256?:string; revision_baseline?:RevisionBaseline | null; unified_diff?: string; subroutines?: unknown; llm_meta?: {call_id?: number; wall_s?: number; prompt_chars?: number; response_chars?: number; model?: string; provider?: string} | null; promotion?: SkillPromotion | null; pareto_decision?: {accepted:boolean; reason_code?:string; detail?:string}; ast_check?: {compliant?: boolean; violations?: string[]} | null; attribution?: {layer?: string; code?: string; summary?: string} | null; journal_entries?: JournalEntry[]; execution?: IterationExecution | null}[]
  event_log: {t: string; tag: string; msg: string}[]
  step_value_summary: {
    explore_rounds_done?:number; explore_mcp_calls?:number; explore_refusals_found?:number; ast_blocked_iters?:number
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

export interface SceneObjectItem {
  id?: string
  object_id?: string
  appearance?: string
  label?: string
  world_m?: number[]
  center_world_m?: number[]
  height_above_table_m?: number
  grasped?: boolean
  observable_ambiguous?: boolean
}

export interface HitlProposal {
  step_index: number
  subroutine: string
  tool: string
  arguments: Record<string, unknown>
  inferred_target_id?: string | null
}

export interface HitlCorrectionRecord {
  correction_id: string
  captured_at_utc: string
  embodiment_id: string
  evidence_source: string
  task_id: string
  task_instruction: string
  expected_target_id?: string | null
  policy_id: string
  policy_sha256: string
  disposition: "skill_defect" | "order_override" | "clarification_needed"
  regression_case_id?: string | null
  resolved: boolean
  resolved_by_sha256?: string | null
  pre_intervention?: {
    active_subroutine?: string
    proposed_call?: HitlProposal | null
    scene_before?: { objects?: SceneObjectItem[] }
  }
  intervention?: {
    mode?: string
    selected_target_id?: string | null
    verified_hold?: boolean
    grasped_object_id?: string | null
    operator_note?: string
  }
  post_intervention?: {
    resumption_mode?: string
    job_passed?: boolean
    verify_result?: { passed?: boolean; detail?: string }
  }
  clarification_request?: { question?: string; options?: string[] } | null
  verification_summary?: {
    candidate_sha256?: string
    all_passed_unaided?: boolean
    trials?: { role: string; task_id: string; seed: number; passed_unaided: boolean; verify_result?: { detail?: string } }[]
  } | null
}

export interface ExecutionHitlState {
  state: string
  job_id?: string | null
  embodiment_id: string
  evidence_source: string
  task_id: string
  task_instruction: string
  seed: number
  policy_id: string
  policy_sha256: string
  human_interventions: number
  takeover_id?: string | null
  host_authority?: {
    control_owner?: string
    stopped?: boolean
    step_seq?: number
    grasped_object_id?: string | null
    ee_pos_m?: number[]
    pending_unknown_commands?: string[]
    detail?: string
  }
  pending_proposal?: HitlProposal | null
  selected_target?: { object_id: string; world_m?: number[]; step_seq?: number } | null
  intervention_mode?: string | null
  verified_hold: boolean
  grasped_object_id?: string | null
  live_trace: { step: number; action: string; state: string; latency_ms?: number; result_preview?: string }[]
  journal_entries: JournalEntry[]
  last_error?: string | null
  last_result?: {
    status?: string
    task_passed?: boolean
    task_passed_unassisted?: boolean
    human_interventions?: number
    wall_s?: number
    correction_id?: string | null
    disposition?: string | null
    verify_result?: { passed?: boolean; detail?: string }
  } | null
  corrections: HitlCorrectionRecord[]
  unresolved_skill_defects: number
  scene_objects: SceneObjectItem[]
  scene_zones: Record<string, number[]>
  robot_state?: { ee_pos_m?: number[]; gripper_open_ratio?: number; grasped_object_id?: string | null }
  executable_policies: { id: string; label: string; kind: string; task_id?: string }[]
  task_profiles: Record<string, string>
  task_instructions: Record<string, string>
  compiler_busy: boolean
  compiler_busy_detail: string
  last_hitl_compile_report?: {
    ok: boolean
    correction_id: string
    resolved: boolean
    candidate_iter_index?: number
    candidate_sha256?: string
    trials?: { role: string; task_id: string; seed: number; passed_unaided: boolean; wall_s?: number; verify_result?: { detail?: string } }[]
  } | null
}
