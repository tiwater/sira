import { Link } from "react-router"
import { IconAlertTriangle, IconCheck } from "@tabler/icons-react"
import { EmptyState } from "./empty-state"
import { CodeView, detectCodeLanguage } from "./code-view"

export interface JournalEntry {
  step?: number
  action?: string
  state?: string
  journal_id?: string
  result_preview?: string
  latency_ms?: number
}

export function IntentJournal({ entries }: { entries?: JournalEntry[] }) {
  if (!entries?.length) {
    return (
      <EmptyState
        compact
        message={
          entries
            ? "No intent journal entries for this execution."
            : "No intent journal attached to this snapshot."
        }
      />
    )
  }

  return (
    <section className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="section-title">Intent journal</h3>
        <Link to="/governance" className="text-2xs text-primary hover:underline">
          SQLite ledger →
        </Link>
      </div>
      <div className="overflow-x-auto rounded-lg border bg-card">
        <table className="w-full text-left text-xs tabular-nums">
          <thead className="bg-muted/70 text-muted-foreground">
            <tr>
              <th scope="col" className="px-2 py-1.5 font-medium">Step</th>
              <th scope="col" className="px-2 py-1.5 font-medium">Action</th>
              <th scope="col" className="px-2 py-1.5 font-medium">State / receipt</th>
              <th scope="col" className="px-2 py-1.5 font-medium">Latency</th>
            </tr>
          </thead>
          <tbody>
            {entries.map((entry, index) => {
              const unknown = /unknown|pending|timeout|unreconciled/i.test(entry.state || "")
              return (
                <tr className="border-t align-top" key={index}>
                  <td className="px-2 py-1.5 font-mono">{entry.step ?? "—"}</td>
                  <td className="break-all px-2 py-1.5 font-mono text-xs">{entry.action || "—"}</td>
                  <td className="px-2 py-1.5">
                    <span
                      className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${
                        unknown
                          ? "bg-warning/15 text-foreground ring-1 ring-warning/40"
                          : "bg-secondary text-secondary-foreground"
                      }`}
                    >
                      {unknown ? <IconAlertTriangle size={11} aria-hidden /> : <IconCheck size={11} aria-hidden />}
                      {entry.state || "—"}
                    </span>
                    {entry.journal_id && (
                      <code className="mt-1 block break-all text-2xs text-muted-foreground">{entry.journal_id}</code>
                    )}
                    {entry.result_preview && (
                      <details className="mt-1">
                        <summary className="text-2xs text-muted-foreground hover:text-foreground">Result preview</summary>
                        <CodeView
                          code={entry.result_preview}
                          lang={detectCodeLanguage(undefined, entry.result_preview)}
                          className="mt-1 max-h-48 whitespace-pre-wrap break-all"
                        />
                      </details>
                    )}
                  </td>
                  <td className="px-2 py-1.5 font-mono text-2xs text-muted-foreground">
                    {typeof entry.latency_ms === "number" ? `${entry.latency_ms.toFixed(1)} ms` : "—"}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
