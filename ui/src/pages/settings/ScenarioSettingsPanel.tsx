import { useEffect, useId, useRef, useState } from "react"
import { EmptyState } from "../../components/empty-state"
import { LoadingState } from "../../components/loading-state"
import { Button } from "../../components/ui/button"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../../components/ui/hover-card"
import { Input } from "../../components/ui/input"
import { Textarea } from "../../components/ui/textarea"
import { base, type ScenarioDefinition } from "../../lib/api"
import { useWorkspace } from "../../workspace"

function Choices<T extends string | number>({
  label,
  options,
  value,
  onChange,
}: {
  label: string
  options: readonly { value: T; label: string }[]
  value: T
  onChange: (value: T) => void
}) {
  const name = useId()
  return (
    <fieldset>
      <legend className="label">{label}</legend>
      <div className="flex flex-wrap gap-1">
        {options.map((option) => (
          <label key={String(option.value)} className="relative">
            <input
              type="radio"
              name={name}
              value={option.value}
              checked={value === option.value}
              onChange={() => onChange(option.value)}
              className="peer sr-only"
            />
            <span className="block rounded-md px-3 py-1.5 text-sm text-muted-foreground peer-checked:bg-secondary peer-checked:font-medium peer-checked:text-foreground peer-focus-visible:ring-2 peer-focus-visible:ring-ring peer-disabled:opacity-60">
              {option.label}
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}

export function ScenarioSettingsPanel() {
  const { evo, evolutionLoading, refreshWorkspace } = useWorkspace()
  const [editor, setEditor] = useState<ScenarioDefinition | null>(null)
  const [removing, setRemoving] = useState<ScenarioDefinition | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState("")
  const opener = useRef<HTMLButtonElement | null>(null)
  const addButton = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (editor || removing || !opener.current) return
    const target = opener.current.isConnected ? opener.current : addButton.current
    target?.focus()
    opener.current = null
  }, [editor, removing])

  if (!evo) return evolutionLoading ? <LoadingState label="Loading scenarios" /> : null
  const profiles = evo.task_profiles
  const records = evo.scenarios ?? []

  async function change(operation: "create" | "update" | "delete", record: ScenarioDefinition) {
    setSaving(true)
    setError("")
    try {
      const response = await fetch(base + "api/scenarios/" + operation, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(record),
      })
      const result = await response.json()
      if (!response.ok || !result.ok) throw new Error(result.error || "Could not save the scenario.")
      if (operation === "delete") opener.current = addButton.current
      refreshWorkspace()
      setEditor(null)
      setRemoving(null)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      setSaving(false)
    }
  }

  function edit(record: ScenarioDefinition, trigger: HTMLButtonElement) {
    opener.current = trigger
    setRemoving(null)
    setError("")
    setEditor({ mode: "skill_distill", max_turns: 12, ...record })
  }

  return (
    <>
      <Button
        ref={addButton}
        size="sm"
        disabled={!!editor || !!removing || saving}
        onClick={(event) =>
          edit(
            {
              id: crypto.randomUUID(),
              revision: 0,
              name: "",
              instruction: "",
              rounds: 2,
              mode: "skill_distill",
              max_turns: 12,
              task_id: Object.keys(profiles)[0] ?? "online_episode",
            },
            event.currentTarget
          )
        }
      >
        Add scenario
      </Button>
      {error && (
        <p role="alert" className="notice notice-error">
          {error}
        </p>
      )}
      {editor && (
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault()
            void change(editor.revision ? "update" : "create", editor)
          }}
        >
          <fieldset disabled={saving} className="space-y-3">
            <div>
              <label className="label" htmlFor="scenario-name">
                Name
              </label>
              <Input
                autoFocus
                id="scenario-name"
                required
                maxLength={160}
                value={editor.name}
                onChange={(e) => setEditor({ ...editor, name: e.target.value })}
              />
            </div>
            <Choices
              label="Execution mode"
              value={editor.mode ?? "skill_distill"}
              options={[
                { value: "skill_distill", label: "Skill Distillation" },
                { value: "online_episode", label: "Online Episode" },
              ]}
              onChange={(mode) => setEditor({ ...editor, mode })}
            />
            {Object.keys(profiles).length > 0 && (
              <Choices
                label="Verification task"
                value={editor.task_id}
                options={Object.entries(profiles).map(([value, label]) => ({
                  value,
                  label: label.replaceAll("->", "→"),
                }))}
                onChange={(task_id) => setEditor({ ...editor, task_id })}
              />
            )}
            <div>
              <label className="label" htmlFor="scenario-instruction">
                Task instruction
              </label>
              <Textarea
                id="scenario-instruction"
                required
                value={editor.instruction}
                onChange={(e) => setEditor({ ...editor, instruction: e.target.value })}
              />
            </div>
            <div className="flex flex-wrap gap-4">
              <div>
                <label className="label" htmlFor="scenario-rounds">
                  Exploration rounds
                </label>
                <Input
                  id="scenario-rounds"
                  type="number"
                  min={0}
                  max={6}
                  step={1}
                  required
                  className="w-20"
                  value={editor.rounds ?? 2}
                  onChange={(e) => setEditor({ ...editor, rounds: Number(e.target.value) })}
                />
              </div>
              {editor.mode === "online_episode" && (
                <div>
                  <label className="label" htmlFor="scenario-max-turns">
                    Max episode turns
                  </label>
                  <Input
                    id="scenario-max-turns"
                    type="number"
                    min={1}
                    max={64}
                    step={1}
                    required
                    className="w-20"
                    value={editor.max_turns ?? 12}
                    onChange={(e) => setEditor({ ...editor, max_turns: Number(e.target.value) })}
                  />
                </div>
              )}
            </div>
            <div className="flex gap-2">
              <Button size="sm" type="submit" disabled={!editor.name.trim() || !editor.instruction.trim() || !editor.task_id}>
                Save scenario
              </Button>
              <Button
                size="sm"
                type="button"
                variant="ghost"
                onClick={() => {
                  setError("")
                  setEditor(null)
                }}
              >
                Cancel
              </Button>
            </div>
          </fieldset>
        </form>
      )}
      {!records.length && !editor && <EmptyState message="No scenarios saved." />}
      <ul aria-label="Scenarios" className="grid gap-2">
        {records.map((record) => (
          <li key={record.id} className="rounded-lg border bg-card p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <h3 className="truncate text-sm font-medium">{record.name.replaceAll("->", "→")}</h3>
                <span className="shrink-0 rounded border bg-muted/50 px-1.5 py-0.5 font-mono text-2xs text-muted-foreground">
                  {record.mode === "online_episode"
                    ? `${record.max_turns ?? 12} turns`
                    : `${record.rounds} rounds`}
                </span>
              </div>
              {record.readonly_leaderboard ? (
                <span className="tag">Leaderboard</span>
              ) : (
                <div className="flex gap-1">
                  <Button
                    size="xs"
                    variant="ghost"
                    disabled={!!editor || !!removing || saving}
                    onClick={(event) => edit(record, event.currentTarget)}
                  >
                    Edit
                  </Button>
                  <Button
                    size="xs"
                    variant="ghost"
                    disabled={!!editor || !!removing || saving}
                    onClick={(event) => {
                      opener.current = event.currentTarget
                      setError("")
                      setRemoving(record)
                    }}
                  >
                    Delete
                  </Button>
                </div>
              )}
            </div>
            <HoverCard>
              <HoverCardTrigger asChild>
                <p className="mt-1 line-clamp-1 cursor-default text-xs text-muted-foreground">{record.instruction}</p>
              </HoverCardTrigger>
              <HoverCardContent align="start" className="w-96 space-y-1">
                <div className="font-medium text-foreground">{record.name.replaceAll("->", "→")}</div>
                <p className="whitespace-pre-wrap text-2xs leading-relaxed text-muted-foreground">
                  {record.instruction}
                </p>
              </HoverCardContent>
            </HoverCard>
            {removing?.id === record.id && (
              <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Confirm deletion">
                <span>Delete this saved scenario?</span>
                <Button size="xs" variant="destructive" disabled={saving} onClick={() => void change("delete", removing)}>
                  Delete scenario
                </Button>
                <Button
                  size="xs"
                  variant="ghost"
                  disabled={saving}
                  onClick={() => {
                    setRemoving(null)
                    setError("")
                  }}
                >
                  Cancel
                </Button>
              </div>
            )}
          </li>
        ))}
      </ul>
    </>
  )
}
