/** Structured EvidenceScene v4 Pillars 1-5 epistemic telemetry panel inside SpatialStage. */
import { EmptyState } from "../components/empty-state"
import { EvidenceBadge } from "../components/evidence-badge"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../components/ui/hover-card"
import type { UnifiedSpatialState } from "../lib/api"

function fmtVec(v?: number[] | null) {
  if (!Array.isArray(v) || v.length < 3) return "—"
  return v.slice(0, 3).map((n) => Number(n).toFixed(3)).join(", ")
}

export function Es4PillarsInspector({ spatial }: { spatial?: UnifiedSpatialState }) {
  if (!spatial?.es4) {
    return (
      <div className="flex h-full items-center justify-center p-4 pt-11">
        <EmptyState compact message="Waiting for spatial snapshot…" />
      </div>
    )
  }

  const { es4, cursor, evidence_source } = spatial
  const entities = Object.entries(es4.entities_3d ?? {})
  const tracks = Object.values(es4.tracks_4d ?? {})
  const clearance = es4.latest_clearance
  const mating = es4.latest_precision_mating
  const vo = es4.vo_status
  const delta = es4.latest_delta

  return (
    <div className="flex h-full flex-col gap-2 overflow-y-auto p-3 pt-11 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-card px-2.5 py-2">
        <div className="flex items-center gap-2">
          <span className="font-semibold">EvidenceScene v4</span>
          <EvidenceBadge source={evidence_source} compact />
        </div>
        <span className="font-mono text-2xs text-muted-foreground">
          {cursor ? `epoch ${cursor.epoch} · rev ${cursor.revision}` : "no cursor"}
        </span>
      </div>

      {/* Pillar 1: Volumetric 3D Entity Graph (HoverCard for full 3D OBB / cameras / relations) */}
      <section className="space-y-1.5 rounded-lg border bg-card p-2.5" aria-label="Pillar 1 Volumetric Entity Graph">
        <div className="flex items-center justify-between">
          <h3 className="font-medium">Pillar 1 · 3D Entities</h3>
          <span className="tag font-mono">{entities.length || (es4.fallback_entities ?? []).length}</span>
        </div>
        {entities.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {entities.slice(0, 16).map(([eid, ent]) => {
              const deltaCls = delta?.entity_deltas?.[eid]?.delta_class
              return (
                <HoverCard key={eid}>
                  <HoverCardTrigger asChild>
                    <div className="inline-flex cursor-default items-center gap-1.5 rounded-md border bg-muted/45 px-2 py-1">
                      <span className="font-mono font-medium">{eid}</span>
                      <span className="tag text-2xs">{ent.visibility}</span>
                    </div>
                  </HoverCardTrigger>
                  <HoverCardContent align="start" className="w-72 space-y-1 font-mono text-2xs">
                    <div className="flex items-center justify-between font-semibold text-foreground">
                      <span>{eid}</span>
                      <span>{ent.visibility}</span>
                    </div>
                    <div className="text-muted-foreground">center: [{fmtVec(ent.obb?.center_xyz_m)}] m</div>
                    {ent.obb?.extents_xyz_m && (
                      <div className="text-muted-foreground">extents: [{fmtVec(ent.obb.extents_xyz_m)}] m</div>
                    )}
                    {deltaCls && <div className="text-primary">delta: {deltaCls}</div>}
                    {Boolean(ent.observing_camera_ids?.length) && (
                      <div className="text-muted-foreground">cameras: {ent.observing_camera_ids!.join(", ")}</div>
                    )}
                  </HoverCardContent>
                </HoverCard>
              )
            })}
          </div>
        ) : (es4.fallback_entities ?? []).length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {(es4.fallback_entities ?? []).slice(0, 12).map((item, idx) => {
              const id = item.id || item.object_id || `obj_${idx}`
              return (
                <HoverCard key={id}>
                  <HoverCardTrigger asChild>
                    <span className="cursor-default rounded-md border bg-muted/45 px-2 py-1 font-mono">{id}</span>
                  </HoverCardTrigger>
                  <HoverCardContent align="start" className="w-60 font-mono text-2xs">
                    <div className="font-semibold text-foreground">{id}</div>
                    <div className="text-muted-foreground">xyz: [{fmtVec(item.world_m ?? item.center_world_m)}] m</div>
                  </HoverCardContent>
                </HoverCard>
              )
            })}
          </div>
        ) : (
          <p className="muted text-2xs">None observed.</p>
        )}
        {(es4.relation_edges ?? []).length > 0 && (
          <div className="flex flex-wrap gap-1 pt-0.5">
            {(es4.relation_edges ?? []).slice(0, 8).map((e, i) => (
              <span key={i} className="rounded border px-1.5 py-0.5 font-mono text-2xs text-muted-foreground">
                {e.subject_id} → {e.relation} → {e.object_id}
              </span>
            ))}
          </div>
        )}
      </section>

      {/* Pillar 2 & 3: Tri-State Swept Clearance & Precision Mating */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <section className="space-y-1 rounded-lg border bg-card p-2.5" aria-label="Pillar 2 Tri-State Clearance">
          <div className="flex items-center justify-between">
            <h3 className="font-medium">Pillar 2 · Clearance</h3>
            <span className="tag font-mono">{clearance?.decision || "idle"}</span>
          </div>
          {clearance && (
            <p className="font-mono text-2xs text-muted-foreground">
              {[
                clearance.safe_travel_distance_m != null ? `Certified travel ${(clearance.safe_travel_distance_m * 1000).toFixed(1)} mm`
                  : clearance.safe_travel_fraction != null ? `Certified travel ${(clearance.safe_travel_fraction * 100).toFixed(0)}%` : null,
                clearance.observed_free_ratio != null && `Observed free ${(clearance.observed_free_ratio * 100).toFixed(0)}%`,
                clearance.first_unobserved_path_distance_m != null && `First unknown at ${(clearance.first_unobserved_path_distance_m * 1000).toFixed(1)} mm`,
                clearance.first_collision_path_distance_m != null && `First collision at ${(clearance.first_collision_path_distance_m * 1000).toFixed(1)} mm`,
              ].filter(Boolean).join(" · ") || clearance.reason || "No path measurements reported"}
              {clearance.reobservation_hint?.reason ? ` · ${clearance.reobservation_hint.reason}` : ""}
            </p>
          )}
        </section>

        <section className="space-y-1 rounded-lg border bg-card p-2.5" aria-label="Pillar 3 Precision Mating">
          <div className="flex items-center justify-between">
            <h3 className="font-medium">Pillar 3 · Mating</h3>
            <span className="tag font-mono">{mating?.decision || "idle"}</span>
          </div>
          {mating && (
            <p className="font-mono text-2xs text-muted-foreground">
              {mating.radial_offset_m != null ? `err ${(mating.radial_offset_m * 1000).toFixed(1)}mm` : ""}
              {mating.axial_tilt_deg != null ? ` · tilt ${mating.axial_tilt_deg.toFixed(1)}°` : ""}
            </p>
          )}
        </section>
      </div>

      {/* Pillar 4: 4D Tracking & Schur-Gated Visual Odometry */}
      <section className="space-y-1 rounded-lg border bg-card p-2.5" aria-label="Pillar 4 4D Tracking and VO">
        <div className="flex items-center justify-between">
          <h3 className="font-medium">Pillar 4 · 4D &amp; VO</h3>
          <span className="font-mono text-2xs text-muted-foreground">
            {vo ? `VO ${vo.status || vo.observability_status || "idle"} (${vo.observability_rank ?? "—"}/6)` : `${tracks.length} tracks`}
          </span>
        </div>
        {tracks.length > 0 && (
          <div className="flex flex-wrap gap-1">
            {tracks.slice(0, 8).map((tr) => (
              <span key={tr.entity_id} className="rounded bg-muted/60 px-1.5 py-0.5 font-mono text-2xs">
                {tr.entity_id} · {tr.is_settling ? "settling" : "stable"}
              </span>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}
