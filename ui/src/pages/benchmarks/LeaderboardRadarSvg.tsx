import type { LeaderboardAxis } from "../../lib/v2-types"

function polar(cx: number, cy: number, radius: number, angleDeg: number): [number, number] {
  const rad = (angleDeg * Math.PI) / 180
  return [cx + radius * Math.cos(rad), cy + radius * Math.sin(rad)]
}

function polygonPoints(cx: number, cy: number, maxR: number, values: number[], scales: number[]): string {
  const n = values.length
  if (!n) return ""
  return values
    .map((val, idx) => {
      const ang = -90 + (360 * idx) / n
      const scale = scales[idx] > 0 ? scales[idx] : 100
      const frac = Math.max(0, Math.min(1, val / scale))
      const [x, y] = polar(cx, cy, maxR * frac, ang)
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(" ")
}

function priorityPillTone(priority?: string) {
  if (priority === "P0") return "bg-primary text-primary-foreground"
  if (priority === "P1") return "bg-info/25 text-foreground ring-1 ring-info/45"
  return "bg-secondary text-secondary-foreground"
}

export function LeaderboardRadarSvg({
  axes,
  title = "Overall Standing",
  subtitle = "0–100 normalized · * partial / diagnostic",
  priority,
  compact = false,
  showSubItemStrip = false,
  selected = false,
  ariaLabel,
  onSelectBoard,
  onSelectReceipt,
}: {
  axes: LeaderboardAxis[]
  title?: string
  subtitle?: string
  priority?: string
  compact?: boolean
  showSubItemStrip?: boolean
  selected?: boolean
  ariaLabel?: string
  onSelectBoard?: () => void
  onSelectReceipt?: (receiptPath: string) => void
}) {
  const n = axes.length
  if (n < 2) return null

  const w = compact ? 520 : 580
  const h = compact ? 324 : 388
  const cx = w / 2
  const cy = compact ? 162 : 192
  const maxR = compact ? 98 : 118

  const siraVals = axes.map((a) => Number(a.sira_value) || 0)
  const leaderVals = axes.map((a) => Number(a.leader_value) || 0)
  const secVals = axes.map((a) => Number(a.secondary_value ?? 0) || 0)
  const scales = axes.map((a) => (Number(a.scale) > 0 ? Number(a.scale) : 100))

  const secPts = polygonPoints(cx, cy, maxR, secVals, scales)
  const leaderPts = polygonPoints(cx, cy, maxR, leaderVals, scales)
  const siraPts = polygonPoints(cx, cy, maxR, siraVals, scales)

  return (
    <div
      className={`flex flex-col justify-between rounded-lg border bg-card p-3 transition-colors ${
        selected ? "border-primary ring-1 ring-primary/40" : ""
      }`}
    >
      <div className="mb-1 flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            {priority && (
              <span className={`rounded px-1.5 py-0.5 font-mono text-2xs font-bold ${priorityPillTone(priority)}`}>
                {priority}
              </span>
            )}
            {onSelectBoard ? (
              <button
                type="button"
                onClick={onSelectBoard}
                className="text-left text-sm font-semibold text-foreground hover:text-primary hover:underline"
              >
                {title}
              </button>
            ) : (
              <h2 className="text-sm font-semibold text-foreground">{title}</h2>
            )}
          </div>
          {subtitle && <p className="mt-0.5 text-2xs text-muted-foreground">{subtitle}</p>}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="mx-auto h-auto w-full select-none"
        role="img"
        aria-label={ariaLabel || title}
      >
        {/* Concentric rings */}
        {[20, 40, 60, 80, 100].map((pct) => (
          <circle
            key={pct}
            cx={cx}
            cy={cy}
            r={(maxR * pct) / 100}
            fill="none"
            className={pct === 100 ? "stroke-muted-foreground/45" : "stroke-border"}
            strokeWidth={pct === 100 ? 1.2 : 0.85}
          />
        ))}

        {/* Radial spokes */}
        {axes.map((axis, idx) => {
          const ang = -90 + (360 * idx) / n
          const [x2, y2] = polar(cx, cy, maxR, ang)
          return <line key={axis.axis_id} x1={cx} y1={cy} x2={x2} y2={y2} className="stroke-border" strokeWidth={0.9} />
        })}

        {/* Ring numeric ticks */}
        {[20, 40, 60, 80].map((pct) => {
          const [tx, ty] = polar(cx, cy, (maxR * pct) / 100, 132)
          return (
            <text key={pct} x={tx + 2} y={ty + 3} className="fill-muted-foreground/70 font-mono text-[8.5px]">
              {pct}
            </text>
          )
        })}

        {/* Polygons: Secondary ref, Official #1, SIRA */}
        {secVals.some((v) => v > 0) && (
          <polygon
            points={secPts}
            fill="none"
            className="stroke-muted-foreground/45"
            strokeWidth={1.25}
            strokeDasharray="3 3"
          />
        )}
        <polygon
          points={leaderPts}
          className="fill-muted-foreground/8 stroke-foreground/65"
          strokeWidth={1.75}
          strokeDasharray="5 3"
        />
        <polygon
          points={siraPts}
          fill="#00758B"
          fillOpacity={0.19}
          stroke="#00758B"
          strokeWidth={2.4}
          strokeLinejoin="round"
        />

        {/* Vertex markers and perimeter labels */}
        {axes.map((axis, idx) => {
          const ang = -90 + (360 * idx) / n
          const scale = scales[idx]
          const [lx, ly] = polar(cx, cy, maxR * Math.max(0, Math.min(1, leaderVals[idx] / scale)), ang)
          const [ox, oy] = polar(cx, cy, maxR * Math.max(0, Math.min(1, siraVals[idx] / scale)), ang)

          const cosA = Math.cos((ang * Math.PI) / 180)
          const sinA = Math.sin((ang * Math.PI) / 180)
          const anchor = Math.abs(cosA) < 0.18 ? "middle" : cosA > 0 ? "start" : "end"
          const labelR = maxR + (Math.abs(cosA) < 0.18 ? (sinA < 0 ? 28 : 20) : 15)
          const [tx, ty] = polar(cx, cy, labelR, ang)
          const baseY = sinA < -0.8 ? ty - 14 : sinA > 0.8 ? ty + 6 : ty - 8
          const isFull = axis.scope === "full_frozen"
          const isUnrun = axis.scope === "unrun"
          const siraText = `${siraVals[idx].toFixed(1)}${isFull || isUnrun ? "" : "*"}`
          const clickable = Boolean(!isUnrun && axis.receipt_path && onSelectReceipt)

          return (
            <g
              key={axis.axis_id}
              className={clickable ? "cursor-pointer" : undefined}
              onClick={() => {
                if (axis.receipt_path && onSelectReceipt) onSelectReceipt(axis.receipt_path)
              }}
            >
              <rect
                x={lx - 2.8}
                y={ly - 2.8}
                width={5.6}
                height={5.6}
                rx={1}
                className="fill-foreground/75 stroke-card"
                strokeWidth={1.1}
              />
              {isFull ? (
                <circle cx={ox} cy={oy} r={4.8} fill="#00758B" className="stroke-card" strokeWidth={1.7} />
              ) : (
                <circle cx={ox} cy={oy} r={4.4} className="fill-card" stroke="#00758B" strokeWidth={2.2} />
              )}
              <text x={tx} y={baseY} textAnchor={anchor}>
                <tspan x={tx} dy={0} className="fill-foreground text-[10.5px] font-semibold">
                  {axis.label_top}
                </tspan>
                <tspan x={tx} dy={12} className="fill-muted-foreground text-[9.5px]">
                  {axis.label_sub}
                </tspan>
                <tspan x={tx} dy={12.5} fill="#00758B" className="font-mono text-[10.5px] font-bold">
                  {siraText}
                </tspan>
                <tspan dx={3} className="fill-muted-foreground font-mono text-[9.8px]">
                  / {leaderVals[idx].toFixed(1)}
                </tspan>
              </text>
            </g>
          )
        })}
      </svg>

      {showSubItemStrip ? (
        <div className="mt-1 grid grid-cols-2 gap-1 border-t pt-2 font-mono text-2xs tabular-nums sm:grid-cols-2">
          {axes.map((a) => {
            const gap = a.sira_value - a.leader_value
            const isFull = a.scope === "full_frozen"
            const isUnrun = a.scope === "unrun"
            return (
              <button
                key={a.axis_id}
                type="button"
                disabled={isUnrun || !a.receipt_path}
                onClick={() => !isUnrun && a.receipt_path && onSelectReceipt?.(a.receipt_path)}
                className="flex items-center justify-between gap-1 rounded bg-muted/45 px-2 py-1 text-left transition-colors hover:bg-muted disabled:cursor-default"
              >
                <span className="truncate font-sans text-foreground" title={`${a.label_top} · ${a.label_sub}`}>
                  {a.label_top.replace(/^P\d\s*·\s*/, "")}
                  {a.group === "LADDER" ? ` ${a.label_sub.split(" ")[0]}` : ""}
                </span>
                <span className="shrink-0">
                  <strong className={isUnrun ? "text-muted-foreground" : "text-primary"}>
                    {a.sira_value.toFixed(1)}
                    {isFull || isUnrun ? "" : "*"}
                  </strong>
                  <span className="text-muted-foreground">/{a.leader_value.toFixed(1)} </span>
                  <span className={!isUnrun && gap >= 0 ? "text-success" : "text-muted-foreground"}>
                    ({gap >= 0 ? `+${gap.toFixed(1)}` : gap.toFixed(1)})
                  </span>
                </span>
              </button>
            )
          })}
        </div>
      ) : (
        <div className="mt-1 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 border-t pt-2 text-2xs text-muted-foreground">
          <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
            <span className="inline-block size-2.5 rounded-full bg-[#00758B]" />
            SIRA (Frozen)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block size-2.5 rounded-full border-2 border-[#00758B] bg-card" />
            SIRA (<code>*</code> Partial)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block size-2 rounded-[1px] bg-foreground/75" />
            #1
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-3 border-t border-dashed border-muted-foreground" />
            #2
          </span>
        </div>
      )}
    </div>
  )
}
