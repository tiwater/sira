import { useState } from "react"
import { IconAlertTriangle, IconCheck } from "@tabler/icons-react"
import { CodeView, type CodeLanguage } from "../../components/code-view"
import { EmptyState } from "../../components/empty-state"
import { Button } from "../../components/ui/button"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../../components/ui/hover-card"
import { SimpleTooltip } from "../../components/ui/tooltip"

export interface PersistedJournalRow {
  source_db: string
  id: string
  tool: string
  command_id?: string | null
  status: string
  latency_ms?: number | null
  spatial_cursor?: { epoch?: number; revision?: number; scene_id?: string } | null
  request?: unknown
  receipt?: unknown
}

export function RecordView({
  value,
  lang,
  className = "max-h-[calc(100dvh-11rem)]",
}: {
  value: unknown
  lang?: CodeLanguage
  className?: string
}) {
  const isString = typeof value === "string"
  const text = isString ? value : JSON.stringify(value, null, 2)
  const resolvedLang: CodeLanguage = lang ?? (isString ? "plain" : "json")
  return <CodeView code={text} lang={resolvedLang} className={className} />
}

export function CopyRecord({
  label,
  text,
  lang = "plain",
  className,
}: {
  label: string
  text?: string
  lang?: CodeLanguage
  className?: string
}) {
  const [status, setStatus] = useState("")
  return (
    <section className="space-y-1">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">{label}</span>
        <div className="flex items-center gap-2">
          {status && (
            <span className="muted" role="status">
              {status}
            </span>
          )}
          <Button
            size="xs"
            variant="ghost"
            aria-label={`Copy ${label.toLowerCase()}`}
            disabled={!text}
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(text ?? "")
                setStatus("Copied")
              } catch {
                setStatus("Copy unavailable")
              }
            }}
          >
            Copy
          </Button>
        </div>
      </div>
      {text ? (
        <RecordView value={text} lang={lang} className={className} />
      ) : (
        <EmptyState compact message={`No ${label.toLowerCase()} recorded.`} />
      )}
    </section>
  )
}

export function PersistedJournalTable({ rows }: { rows: PersistedJournalRow[] }) {
  if (!rows.length) {
    return <EmptyState compact message="No SQLite WAL intent records yet." />
  }
  return (
    <div className="overflow-x-auto rounded-lg border bg-card">
      <table className="w-full text-left text-xs tabular-nums">
        <thead className="border-b bg-muted/60 text-2xs font-semibold tracking-wide text-muted-foreground uppercase">
          <tr>
            {["Tool", "Command ID", "Status", "Cursor", "Latency", ""].map((label, idx) => (
              <th key={idx} scope="col" className={`px-3 py-2 ${idx === 5 ? "text-right" : ""}`}>
                {label || <span className="sr-only">Payload</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y">
          {rows.map((row) => {
            const unknown = /unknown|pending|timeout|unreconciled/i.test(row.status)
            return (
              <tr key={`${row.source_db}:${row.id}`} className="align-middle hover:bg-muted/25">
                <td className="px-3 py-2 font-mono font-medium whitespace-nowrap text-foreground">
                  <SimpleTooltip content={`Ledger: ${row.source_db}`}>
                    <span className="cursor-default">{row.tool || "—"}</span>
                  </SimpleTooltip>
                </td>
                <td className="px-3 py-2 font-mono text-xs">
                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <span className="inline-block max-w-64 cursor-default truncate text-foreground">
                        {row.command_id || row.id}
                      </span>
                    </HoverCardTrigger>
                    <HoverCardContent align="start" className="w-80 space-y-1 font-mono text-2xs break-all">
                      <div className="font-semibold text-foreground">{row.command_id || row.id}</div>
                      {row.command_id && row.id !== row.command_id && (
                        <div className="text-muted-foreground">id: {row.id}</div>
                      )}
                      <div className="text-muted-foreground">db: {row.source_db}</div>
                    </HoverCardContent>
                  </HoverCard>
                </td>
                <td className="px-3 py-2 whitespace-nowrap">
                  <span
                    className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${
                      unknown
                        ? "bg-warning/15 text-foreground ring-1 ring-warning/40"
                        : "bg-secondary text-secondary-foreground"
                    }`}
                  >
                    {unknown ? <IconAlertTriangle size={12} aria-hidden /> : <IconCheck size={12} aria-hidden />}
                    {row.status}
                  </span>
                </td>
                <td className="px-3 py-2 font-mono text-xs whitespace-nowrap text-muted-foreground">
                  {row.spatial_cursor
                    ? `ep ${row.spatial_cursor.epoch ?? "—"} · rev ${row.spatial_cursor.revision ?? "—"}`
                    : "—"}
                </td>
                <td className="px-3 py-2 font-mono text-xs whitespace-nowrap text-muted-foreground">
                  {typeof row.latency_ms === "number" ? `${row.latency_ms.toFixed(1)} ms` : "—"}
                </td>
                <td className="px-3 py-2 text-right whitespace-nowrap">
                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <button
                        type="button"
                        className="rounded border bg-card px-2 py-0.5 text-2xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                      >
                        Payload
                      </button>
                    </HoverCardTrigger>
                    <HoverCardContent align="end" className="w-96 p-2">
                      <RecordView
                        value={{ request: row.request, receipt: row.receipt }}
                        className="max-h-60"
                      />
                    </HoverCardContent>
                  </HoverCard>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
