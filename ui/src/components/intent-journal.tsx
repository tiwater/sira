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

export function IntentJournal({entries}: {entries?: JournalEntry[]}) {
  if (!entries?.length) {
    return <EmptyState compact message={entries ? "No intent journal entries for this execution." : "No intent journal attached to this snapshot."} />
  }

  return <section className="space-y-2">
    <h3 className="section-title">Intent journal</h3>
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="bg-muted">
          <tr><th scope="col" className="p-2">Step</th><th scope="col" className="p-2">Action</th><th scope="col" className="p-2">State / receipt</th></tr>
        </thead>
        <tbody>{entries.map((entry,index)=><tr className="border-t align-top" key={index}>
          <td className="p-2">{entry.step ?? "—"}</td>
          <td className="break-all p-2 font-mono text-xs">{entry.action || "—"}</td>
          <td className="p-2"><span className="font-medium">{entry.state || "—"}</span>
            {entry.journal_id && <code className="mt-1 block break-all text-xs">{entry.journal_id}</code>}
            {entry.result_preview && <details className="mt-1"><summary className="text-xs">Result preview</summary>
              <CodeView code={entry.result_preview} lang={detectCodeLanguage(undefined, entry.result_preview)} className="whitespace-pre-wrap break-all" />
            </details>}
          </td>
        </tr>)}</tbody>
      </table>
    </div>
  </section>
}
