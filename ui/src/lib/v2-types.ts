/** SIRA UI v2 contracts for OnlineEpisodeController, EpisodeBlackboard, ES4 Pillars 1-5, and Leaderboards. */
import type { CapabilityCheck, SceneObjectItem } from "./api"

export interface SpatialCursor {
  scene_id?: string
  epoch: number
  revision: number
}

// ---- Plane 2: EpisodeBlackboard & OnlineEpisodeController ----
export interface SubgoalRecord {
  subgoal_id: string
  description: string
  status: "pending" | "in_progress" | "verified" | "failed" | "skipped" | string
  target_entity_id?: string | null
  proof_cursor?: SpatialCursor | null
  proof_verdict?: string | null
  proof_source?: string | null
  proof_summary?: string | null
  failure_reason?: string | null
  created_turn: number
  updated_turn: number
}

export interface StationVisitRecord {
  station_id: string
  base_world_xy_m: [number, number]
  base_yaw_rad: number
  first_turn: number
  last_turn: number
  visit_count: number
  observed_entity_ids: string[]
  blocked_directions: string[]
}

export interface FailedHotspotRecord {
  hotspot_id?: string
  action?: string
  center_xyz_m?: [number, number, number] | number[]
  radius_m?: number
  fail_count?: number
  last_reason?: string
  last_turn?: number
}

export interface TurnDigestRecord {
  turn: number
  steps_before: number
  steps_after: number
  actions: string[]
  summary: string
  error?: string | null
  scene_revision?: number | null
}

export interface EpisodeBlackboardData {
  contract_version?: string
  current_turn: number
  latest_scene_cursor?: SpatialCursor | null
  last_command_id?: string | null
  vars: Record<string, unknown>
  subgoals: SubgoalRecord[]
  failed_hotspots: FailedHotspotRecord[]
  stations: StationVisitRecord[]
  turn_digest: TurnDigestRecord[]
}

export interface CompletionReadiness {
  declared_count: number
  verified_count: number
  ready_to_finish: boolean
  unverified_subgoals?: { subgoal_id: string; status: string }[]
}

export interface OnlineEpisodeTurn {
  turn: number
  code?: string
  is_draft?: boolean
  hardware_approval?: boolean
  result?: Record<string, unknown> | unknown
  error?: string | null
  pending_unknown?: boolean
  perception_blocks?: Record<string, unknown>[]
  spatial_cursors?: { step?: number; tool?: string; cursor?: SpatialCursor }[]
  trace?: { action: string; status: string; latency_ms?: number | null; result_preview?: string }[]
  cameras?: string[]
}

export interface PersistedWalEntry {
  source_db: string
  id: string
  tool: string
  command_id?: string | null
  status: string
  latency_ms?: number | null
  spatial_cursor?: SpatialCursor | null
  request?: unknown
  receipt?: unknown
}

export interface OnlineEpisodeSummaryItem {
  episode_id: string
  instruction: string
  status: string
  done: boolean
  turns_executed: number
  max_turns: number
  evidence_source: string
  recorded_utc?: string
}

export interface OnlineEpisodeState {
  running: boolean
  status: string
  episode_id?: string | null
  instruction: string
  model_profile?: string
  turn_idx: number
  max_turns: number
  elapsed_s: number
  error?: string | null
  evidence_source: string
  blackboard: EpisodeBlackboardData
  completion_readiness: CompletionReadiness
  turns: OnlineEpisodeTurn[]
  journal_entries: PersistedWalEntry[]
  last_summary?: Record<string, unknown> | null
  recent_episodes: OnlineEpisodeSummaryItem[]
}

// ---- Plane 1: EvidenceScene v4 Pillars 1-5 & Unified SpatialStage ----
export interface OrientedBox3DData {
  center_xyz_m: [number, number, number]
  extents_xyz_m: [number, number, number]
  rotation_3x3?: [[number, number, number], [number, number, number], [number, number, number]]
  principal_axis_xyz?: [number, number, number]
  up_alignment_cos?: number
}

export interface ObjectState3DData {
  entity_id?: string
  obb: OrientedBox3DData
  height?: {
    z_min_m: number
    z_p50_m: number
    z_max_m: number
    support_plane_z_m?: number | null
  }
  voxel_count?: number
  supported_by?: string[]
  contained_in?: string[]
  visibility: "verified" | "partial" | "occluded" | "out_of_fov" | "held" | "unknown" | string
  observing_camera_ids?: string[]
}

export interface VolumetricRelationEdgeData {
  subject_id: string
  object_id: string
  relation: "supported_by" | "contained_in" | "adjacent_contact" | string
  confidence: number
  overlap_xy_ratio?: number
  vertical_gap_m?: number
  observability?: string
}

export interface SweptSegmentData {
  segment_index: number
  status: "clear" | "blocked" | "unknown" | string
  min_clearance_m?: number | null
  observed_free_ratio: number
  occupied_voxel_count: number
  unobserved_voxel_count: number
  first_contact_xyz_m?: [number, number, number] | null
  blocking_entity_id?: string | null
}

export interface SweptCollisionVerdictData {
  decision: "clear" | "blocked" | "unknown" | "unavailable" | string
  safe_travel_fraction?: number
  safe_travel_distance_m?: number
  first_unobserved_path_distance_m?: number | null
  first_collision_path_distance_m?: number | null
  total_path_length_m?: number
  min_clearance_m?: number | null
  observed_free_ratio?: number
  first_blocking_xyz_m?: [number, number, number] | null
  blocking_entity_id?: string | null
  reobservation_hint?: {
    recommended_camera_role?: string
    recommended_viewpoint_xyz_m?: [number, number, number]
    reason?: string
  } | null
  segments?: SweptSegmentData[]
  reason?: string
}

export interface PrecisionMatingData {
  decision?: "aligned" | "misaligned" | "seated" | "blocked" | "unknown" | string
  radial_offset_m?: number | null
  axial_tilt_deg?: number | null
  insertion_depth_m?: number | null
  estimated_clearance_m?: number | null
  reason?: string
  feature?: {
    kind: string
    center_xyz_m: [number, number, number]
    axis_unit_xyz: [number, number, number]
    primary_size_m: number
    observability: string
  } | null
}

export interface EntityTrack4DData {
  entity_id: string
  samples: { centroid_xyz_m: [number, number, number]; lifecycle_state?: string }[]
  current_velocity_xyz_mps?: [number, number, number] | null
  is_settling: boolean
  recent_events?: {
    kind: string
    displacement_m?: number | null
    speed_mps?: number | null
    location_xyz_m?: [number, number, number] | null
    reason: string
  }[]
}

export interface VOStatusData {
  valid?: boolean
  status?: string
  method?: string
  observability_status?: string
  observability_rank?: number | null
  inlier_count?: number
  residual_rmse_m?: number | null
  drift_bound_m?: number | null
  reason?: string
}

export interface RobotKinematicsSnapshot {
  available: boolean
  robot_model?: string
  meshes?: {
    link_name?: string
    asset_path: string
    sha256?: string
    world_from_mesh_4x4: number[][]
    rgba?: [number, number, number, number]
  }[]
}

export interface UnifiedSpatialState {
  schema: string
  observation_id: string
  driver: string
  evidence_source: string
  cursor?: SpatialCursor | null
  cameras: string[]
  sim_observer_available: boolean
  sim_view_available: boolean
  kinematics?: RobotKinematicsSnapshot | null
  scene_observation?: {
    status?: string
    detail?: string
    step_seq?: number
    objects?: SceneObjectItem[] | Record<string, unknown>
    raw_snapshot?: Record<string, unknown>
  }
  mcp_scene?: Record<string, unknown> | null
  mcp_robot?: { ee_pos_m?: number[]; gripper_open_ratio?: number; grasped_object_id?: string | null } | null
  es4: {
    available: boolean
    schema_version?: number | null
    entities_3d: Record<string, ObjectState3DData>
    fallback_entities: SceneObjectItem[]
    relation_edges: VolumetricRelationEdgeData[]
    tracks_4d: Record<string, EntityTrack4DData>
    surfaces: Record<string, { ready?: boolean; triangle_count?: number }>
    selected_surface_target?: { entity_id?: string; target_xyz_m?: number[] } | null
    vo_status?: VOStatusData | null
    latest_clearance?: SweptCollisionVerdictData | null
    latest_precision_mating?: PrecisionMatingData | null
    latest_contact_verdict?: {
      verdict?: string
      consistent?: boolean
      contact_point_xyz_m?: [number, number, number]
      push_direction_xyz?: [number, number, number]
    } | null
    latest_delta?: {
      changed_entity_ids?: string[]
      unobserved_entity_ids?: string[]
      entity_deltas?: Record<string, { delta_class: string; translation_norm_m?: number | null }>
    } | null
  }
}

// ---- Benchmarks & Receipt Replay ----
export interface LeaderboardAxis {
  axis_id: string
  group: string
  label_top: string
  label_sub: string
  metric_label: string
  scale: number
  sira_value: number
  sira_ci?: string
  sira_version: string
  sample_text: string
  scope: "full_frozen" | "partial_unseen" | "diagnostic" | string
  scope_label: string
  hardware?: string
  leader_name: string
  leader_value: number
  secondary_name?: string
  secondary_value?: number
  receipt_path?: string
  notes?: string
}

export interface LeaderboardSummaryCard {
  id: string
  name: string
  priority: string
  official_url: string
  official_metric: string
  official_leader: string
  sira_stage: string
  hardware: string
  frozen_version: string
  status_kind: string
}

export interface ReplayBundleRef {
  id: string
  kind: "leaderboard_receipt" | "workspace_episode"
  group?: string
  label: string
  version?: string
  scope?: string
  scope_label?: string
  sira_value?: number
  leader_value?: number
  leader_name?: string
  evidence_source: string
  official_submission: boolean
  path: string
  turns_executed?: number
  status?: string
  instruction?: string
}

export interface BenchmarkTestRunRow {
  run_id: string
  recorded_utc: string
  suite: string
  track: string
  scope: "full_frozen" | "partial_unseen" | "diagnostic" | "unrun" | string
  sira_version: string
  evidencescene_version?: string
  evidence_source: string
  official_submission: boolean
  metric_name: string
  score: number
  passed?: number | null
  total?: number | null
  leader_name?: string
  leader_score?: number | null
  receipt_path: string
  notes?: string
}

export interface BoardSubRadarSpec {
  board_id: string
  priority: string
  title: string
  subtitle?: string
  metric_unit?: string
  headline_sira?: number
  headline_leader?: number
  axes: LeaderboardAxis[]
}

export interface BenchmarksOverview {
  schema: string
  leaderboard_progress: {
    as_of?: string
    updated_at_local?: string
    evidence_notice?: string
    shared_core?: {
      sira_version?: string
      evidencescene_version?: string
      evidencescene_commit?: string
      planes?: { plane: string; accent: string; modules: string[] }[]
    }
    leaderboards_summary?: LeaderboardSummaryCard[]
    axes?: LeaderboardAxis[]
    verified_full_suite_bars?: { label: string; value: number; display: string; style: string }[]
  }
  radar_views?: {
    overall_radar?: {
      title: string
      subtitle?: string
      axes: LeaderboardAxis[]
    }
    board_radars?: BoardSubRadarSpec[]
  }
  test_runs?: BenchmarkTestRunRow[]
  m1_archive: Record<string, {
    label: string
    evidence_source?: string
    summary_by_method: Record<string, Record<string, unknown>>
    report_available?: boolean
  }>
  replay_bundles: ReplayBundleRef[]
}

export interface ReceiptReplayPayload {
  kind: "episode_bundle" | "leaderboard_receipt"
  bundle_id?: string
  path?: string
  evidence_source: string
  official_submission: boolean
  hardware_approval: boolean
  summary: Record<string, unknown>
  blackboard?: EpisodeBlackboardData
  turns?: {
    turn_dir: string
    meta: Record<string, unknown>
    code: string
    is_draft: boolean
    hardware_approval: boolean
    cameras: string[]
  }[]
  episodes?: Record<string, unknown>[]
  journal_entries?: PersistedWalEntry[]
  notes_markdown?: string
}

// ---- Workspace Isolation & Two-Phase CaP EKB Governance ----
export interface WorkspaceSpecItem {
  workspace_id: string
  name: string
  project_group: string
  sub_board: string
  embodiment_id: string
  evidence_tier: "fixture" | "simulator" | "recorded" | "physical_robot" | string
  description: string
  created_utc: string
}

export interface WorkspacesCatalog {
  active_workspace_id: string
  active_workspace: WorkspaceSpecItem
  requested_workspace_id?: string
  requested_workspace?: WorkspaceSpecItem
  workspaces: WorkspaceSpecItem[]
  grouped: Record<string, WorkspaceSpecItem[]>
}

export interface SkillRegressionSummary {
  passed: number
  total: number
  all_passed: boolean
  failed_tasks?: string[]
}

export interface Gate2BlockedSkillItem {
  skill_name: string
  embodiment_id: string
  code_sha256?: string
  verified_utc?: string
  regression_summary?: SkillRegressionSummary | null
  regressed_tasks: string[]
}

export interface Gate2Summary {
  verified_main_count: number
  active_mounted_count: number
  blocked_regression_count: number
  candidate_count: number
  mounted_skills: string[]
  blocked_skills: Gate2BlockedSkillItem[]
}

export interface FactsCalibrationEntry {
  embodiment_id: string
  evidence_source: string
  mcp_tools_sha256: string
  tools_count: number
  non_idempotent_tools: string[]
  workspace_bounds_m: Record<string, unknown>
  preferred_reach_range_m?: number[] | null
  max_jaw_width_m?: number | null
  empirical_step_calibration: Record<string, { avg: number; max: number }>
  observed_gripper_width_range_m?: [number, number] | null
  zones?: Record<string, unknown>
  measured_observations_count?: number
}

export interface BenchmarkLogEntry {
  recorded_utc: string
  policy_version: string
  policy_sha: string
  contract_sha: string
  split_kind: "seen_dev" | "unseen_blind" | "full_official_frozen" | string
  pass_text: string
  passed?: number | null
  total?: number | null
  rate_text: string
  rate_pct?: number | null
  online_llm_calls: number
  zero_online_code_gen: boolean
  notes: string
}

export interface CapGovernanceSummary {
  branch?: string
  policy_semver_tags: string[]
  latest_policy_version?: string | null
  next_policy_semver?: string
  mounted_skills: string[]
  gate2_summary?: Gate2Summary
  facts_calibration: FactsCalibrationEntry[]
  benchmark_log_entries: BenchmarkLogEntry[]
}

// ---- Audit & MCP Safety ----
export interface McpSafetyToolItem {
  name: string
  description?: string
  read_only: boolean
  idempotent: boolean
  destructive: boolean
  sira_reconciliation_required?: boolean
  journaled: boolean
}

export interface AuditLedgerSnapshot {
  workspace?: WorkspaceSpecItem
  ledger_path: string
  evidence_source?: string
  driver?: string
  capability_check?: CapabilityCheck
  records: Record<string, unknown>[]
  manifest?: Record<string, unknown> | null
  journal_entries: PersistedWalEntry[]
  cap_governance?: CapGovernanceSummary | null
  llm_calls?: {
    call_id: number
    recorded_utc?: string
    origin?: string
    provider?: string
    model?: string
    status?: string
    wall_s?: number
    prompt_chars?: number
    response_chars?: number
    prompt?: string
    raw_response?: string
    is_draft?: boolean
    hardware_approval?: boolean
  }[]
  mcp_safety?: {
    endpoint_label?: string
    tools_sha256: string
    total_tools: number
    journaled_tools: string[]
    destructive_tools: string[]
    read_only_tools: string[]
    actuation_tools: string[]
    tools: McpSafetyToolItem[]
  } | null
}
