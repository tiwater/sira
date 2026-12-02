import { IconAlertTriangle } from "@tabler/icons-react"

export function evidenceSourceLabel(source?: string | null): string {
  if (!source) return "Unavailable"
  if (source === "physical_robot") return "Physical robot"
  if (source === "recorded_data") return "Recorded data"
  if (source === "recorded_shadow") return "Recorded shadow"
  return source.charAt(0).toUpperCase() + source.slice(1).replaceAll("_", " ")
}

export function EvidenceBadge({
  source,
  compact = false,
  className = "",
}: {
  source?: string | null
  compact?: boolean
  className?: string
}) {
  const label = evidenceSourceLabel(source)
  const isPhysical = source === "physical_robot"
  const isSim = source === "simulator"
  const isRecorded = source === "recorded_data" || source === "recorded_shadow"

  const tone = isPhysical
    ? "bg-destructive/15 text-destructive ring-1 ring-destructive/40 font-semibold"
    : isSim
      ? "bg-info/15 text-foreground ring-1 ring-info/30 font-medium"
      : isRecorded
        ? "bg-warning/15 text-foreground ring-1 ring-warning/35 font-medium"
        : "bg-secondary text-secondary-foreground font-medium"

  return (
    <span
      className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-2xs leading-tight ${tone} ${className}`}
      title={`Evidence source: ${label}`}
    >
      {isPhysical && <IconAlertTriangle size={compact ? 10 : 11} aria-hidden />}
      <span>{label}</span>
    </span>
  )
}
