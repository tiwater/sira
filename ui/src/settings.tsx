import { ProviderLogo } from "./components/provider-logo"
import { SiraLogo } from "./components/sira-logo"
import { EvidenceBadge } from "./components/evidence-badge"
import { useEffect, useId, useRef, useState } from "react"
import { LoadingState } from "./components/loading-state"
import {
  IconBook2,
  IconBrandGithub,
  IconCheck,
  IconCopy,
  IconCpu,
  IconExternalLink,
  IconFlask2,
  IconGitPullRequest,
  IconInfoCircle,
  IconPalette,
  IconRefresh,
} from "@tabler/icons-react"
import { agentLabel, modelLabel, base, invalidateReadCache, request, seedReadCache, useRead, type ModelCatalog, type ScenarioDefinition } from "./lib/api"
import { readStoredValue, writeStoredValue } from "./lib/storage"
import { Checkbox } from "./components/ui/checkbox"
import { Input } from "./components/ui/input"
import { EmptyState } from "./components/empty-state"
import { Link, Navigate, NavLink, useParams } from "react-router"
import { Button } from "./components/ui/button"
import { useSidebar } from "./components/ui/sidebar"
import { Textarea } from "./components/ui/textarea"
import { useWorkspace } from "./workspace"

const sections = [
  { id: "scenario", label: "Scenario", icon: IconFlask2 },
  { id: "models", label: "Models", icon: IconCpu },
  { id: "review", label: "Policy review", icon: IconGitPullRequest },
  { id: "appearance", label: "Appearance", icon: IconPalette },
  { id: "about", label: "About", icon: IconInfoCircle },
]

function Choices<T extends string | number>({ label, options, value, onChange }: {
  label: string
  options: readonly { value: T; label: string }[]
  value: T
  onChange: (value: T) => void
}) {
  const name = useId()
  return <fieldset>
    <legend className="label">{label}</legend>
    <div className="flex flex-wrap gap-1">
      {options.map(option => (
        <label key={option.value} className="relative">
          <input type="radio" name={name} value={option.value} checked={value === option.value}
            onChange={() => onChange(option.value)}
            className="peer sr-only" />
          <span className="block rounded-md px-3 py-1.5 text-sm text-muted-foreground peer-checked:bg-secondary peer-checked:font-medium peer-checked:text-foreground peer-focus-visible:ring-2 peer-focus-visible:ring-ring peer-disabled:opacity-60">
            {option.label}
          </span>
        </label>
      ))}
    </div>
  </fieldset>
}

function ScenarioSettings() {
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
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(record),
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
    setEditor({ ...record })
  }

  return <>
    <Button ref={addButton} size="sm" disabled={!!editor || !!removing || saving} onClick={event => edit({
      id: crypto.randomUUID(), revision: 0, name: "", instruction: "", rounds: 2,
      task_id: Object.keys(profiles)[0] ?? "",
    }, event.currentTarget)}>Add scenario</Button>
    {error && <p role="alert" className="notice notice-error">{error}</p>}
    {editor && <form className="space-y-3" onSubmit={event => {
      event.preventDefault()
      void change(editor.revision ? "update" : "create", editor)
    }}>
      <fieldset disabled={saving} className="space-y-3">
        <div><label className="label" htmlFor="scenario-name">Name</label>
          <Input autoFocus id="scenario-name" required maxLength={160} value={editor.name}
            onChange={e => setEditor({ ...editor, name: e.target.value })} /></div>
        <Choices label="Verification task" value={editor.task_id}
          options={Object.entries(profiles).map(([value, label]) => ({ value, label: label.replaceAll("->", "→") }))}
          onChange={task_id => setEditor({ ...editor, task_id })} />
        <div><label className="label" htmlFor="scenario-instruction">Task instruction</label>
          <Textarea id="scenario-instruction" required value={editor.instruction}
            onChange={e => setEditor({ ...editor, instruction: e.target.value })} /></div>
        <div><label className="label" htmlFor="scenario-rounds">Exploration rounds</label>
          <Input id="scenario-rounds" type="number" min={1} max={3} step={1} required className="w-20"
            value={editor.rounds || ""} onChange={e => setEditor({ ...editor, rounds: Number(e.target.value) })} /></div>
        <div className="flex gap-2">
          <Button size="sm" type="submit" disabled={!editor.name.trim() || !editor.instruction.trim() || !editor.task_id}>Save scenario</Button>
          <Button size="sm" type="button" variant="ghost" onClick={() => { setError(""); setEditor(null) }}>Cancel</Button>
        </div>
      </fieldset>
    </form>}
    {!records.length && !editor && <EmptyState message="No scenarios saved." />}
    <ul aria-label="Scenarios" className="grid gap-2">
      {records.map(record => <li key={record.id} className="rounded-lg bg-card p-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-sm font-medium">{record.name.replaceAll("->", "→")}</h3>
          {record.readonly_leaderboard ? (
            <span className="tag">Leaderboard Suite</span>
          ) : (
            <div className="flex gap-1">
              <Button size="xs" variant="ghost" disabled={!!editor || !!removing || saving} onClick={event => edit(record, event.currentTarget)}>Edit</Button>
              <Button size="xs" variant="ghost" disabled={!!editor || !!removing || saving}
                onClick={event => { opener.current = event.currentTarget; setError(""); setRemoving(record) }}>Delete</Button>
            </div>
          )}
        </div>
        <p className="mt-1 whitespace-pre-wrap text-sm text-muted-foreground">{record.instruction}</p>
        <p className="mt-2 text-xs text-muted-foreground">Exploration rounds · {record.rounds}</p>
        {removing?.id === record.id && <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Confirm deletion">
          <span>Delete this saved scenario?</span>
          <Button size="xs" variant="destructive" disabled={saving} onClick={() => void change("delete", removing)}>Delete scenario</Button>
          <Button size="xs" variant="ghost" disabled={saving} onClick={() => { setRemoving(null); setError("") }}>Cancel</Button>
        </div>}
      </li>)}
    </ul>
  </>
}

function ModelSettings() {
  const [revision, refresh] = useState(0)
  const result = useRead<ModelCatalog>("settings/models", revision, 0, undefined, { staleTime: 30_000 })
  const [change, setChange] = useState<{key: string; enabled: boolean}>()
  const [scanning, setScanning] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState("")
  const checking = scanning || !result || result.revision < revision
  async function rescan() {
    setChange(undefined)
    setError("")
    setScanning(true)
    try {
      const fresh = await request<ModelCatalog>(`settings/models?refresh=${Date.now()}`)
      seedReadCache("settings/models", fresh, undefined, revision)
    } catch (cause) {
      setError(String(cause))
    } finally {
      setScanning(false)
    }
  }
  async function toggle(key: string, enabled: boolean) {
    setChange({key, enabled})
    setSaving(true)
    setError("")
    try {
      await request("settings/models", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({key, enabled}),
      })
      invalidateReadCache("settings/models")
      refresh(value => value + 1)
    } catch (cause) { setChange(undefined); setError(String(cause)) }
    finally { setSaving(false) }
  }
  return <div className="space-y-8">
    <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
      <p className="max-w-prose text-sm leading-relaxed text-muted-foreground">
        These models are available through coding agents on this host. Enable the ones you want to use in{" "}
        <Link className="text-foreground underline underline-offset-2" to="/train">Training</Link>.
      </p>
      <Button size="xs" variant="ghost" disabled={saving || checking} onClick={() => void rescan()}>
        <IconRefresh size={14} className={scanning ? "animate-spin" : undefined} />
        {scanning ? "Rescanning…" : "Rescan host"}
      </Button>
    </div>
    {checking && !result?.data && <LoadingState label="Checking local coding agents" />}
    {(result?.error || error) && <p role="alert">{error || result?.error}</p>}
    {result?.data?.providers.map(agent => {
      const name = agentLabel(agent.provider, agent.label)
      const enabled = (model: typeof agent.models[number]) =>
        change?.key === model.key && (saving || checking) ? change.enabled : model.enabled
      return <div key={agent.provider} role="group" aria-label={name}
        className="space-y-2">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <h3 className="inline-flex items-center gap-2 text-base font-semibold tracking-tight"><ProviderLogo provider={agent.provider} />{name}</h3>
          {agent.models.length > 0 && <p className="text-xs text-muted-foreground tabular-nums">
            {agent.models.filter(enabled).length} of {agent.models.length} enabled
          </p>}
        </div>
        {agent.models.length ? <div className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,10.5rem),1fr))] gap-x-2 gap-y-1">
          {agent.models.map(model => <label key={model.key}
            className="flex min-h-9 min-w-0 cursor-pointer items-center gap-2.5 rounded-md px-2 py-1 text-sm hover:bg-muted has-focus-visible:bg-muted">
            <Checkbox checked={enabled(model)} disabled={saving || checking}
              onCheckedChange={value => void toggle(model.key, value === true)} />
            <span className="min-w-0 wrap-anywhere">{modelLabel(agent.provider, model.label)}</span>
          </label>)}
        </div> : <p className="py-1.5 text-sm text-muted-foreground">{agent.status === "Not installed"
          ? "This agent is not installed on the console host."
          : "The host could not confirm this agent’s login or retrieve its model list."}</p>}
      </div>
    })}
  </div>
}

function PolicyReviewSettings() {
  type Settings = { max_review_rounds: number }
  const result = useRead<Settings>("settings/review")
  const [input, setInput] = useState<string>()
  const [saving, setSaving] = useState(false)
  const [feedback, setFeedback] = useState("")
  const [error, setError] = useState("")
  if (result?.error) return <p role="alert">{result.error}</p>
  if (!result?.data) return <LoadingState label="Loading policy review settings" />
  const current = result.data.max_review_rounds
  const value = input ?? String(current)
  const valid = Number.isSafeInteger(Number(value)) && Number(value) > 0
  return <form className="space-y-3" onSubmit={async event => {
    event.preventDefault()
    if (!valid || saving) return
    setSaving(true)
    setError("")
    try {
      const saved = await request<Settings>("settings/review", { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({max_review_rounds: Number(value)}) })
      seedReadCache("settings/review", saved)
      setInput(undefined)
      setFeedback("Saved for new policy reviews.")
    } catch (cause) { setError(String(cause)) }
    finally { setSaving(false) }
  }}>
    <div>
      <label htmlFor="review-rounds" className="text-sm font-semibold">Maximum review rounds</label>
      <p id="review-rounds-hint" className="mt-1 max-w-prose text-sm text-muted-foreground">Applies to new author–reviewer runs across this host account’s SIRA workspaces. Review ends earlier when both agents agree or the time budget runs out.</p>
    </div>
    <div className="flex items-center gap-2">
      <Input id="review-rounds" aria-describedby="review-rounds-hint" type="number" min={1} step={1} required
        className="w-24" value={value} disabled={saving} onChange={e => {setInput(e.target.value); setFeedback(""); setError("")}} />
      <Button size="sm" type="submit" disabled={!valid || saving || Number(value) === current}>{saving ? "Saving…" : "Save"}</Button>
    </div>
    {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
    <p role="status" className="text-xs text-muted-foreground">{feedback}</p>
  </form>
}

function AppearanceSettings() {
  const { theme } = useWorkspace()
  const { open, setOpen } = useSidebar()
  const name = useId()
  return <div className="space-y-8">
    <fieldset className="min-w-0">
      <legend className="text-sm font-semibold">Color mode</legend>
      <p className="mt-1 text-sm text-muted-foreground">System follows your device’s light or dark preference.</p>
      <div className="mt-3 flex gap-3">
        {(["system", "light", "dark"] as const).map(mode => (
          <label key={mode} className="min-w-0 w-32 cursor-pointer">
            <input className="peer sr-only" type="radio" name={name} value={mode} checked={theme.mode === mode}
              onChange={() => theme.chooseTheme(mode)} />
            <span aria-hidden="true" className="relative block h-16 overflow-hidden rounded-md bg-muted ring-1 ring-inset ring-border peer-checked:ring-2 peer-checked:ring-primary peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-ring">
              {(mode === "system" ? ["light", "dark"] : [mode]).map(tone =>
                <span key={tone} className={`pointer-events-none absolute inset-[3px] flex overflow-hidden rounded-sm ${tone === "dark" ? "bg-[#101416] text-[#4dddf1]" : "bg-[#fcfdfd] text-[#00758b]"} ${mode === "system" && tone === "dark" ? "[clip-path:polygon(75%_0,100%_0,100%_100%,25%_100%)]" : ""}`}>
                  <span className={`flex w-1/4 flex-col gap-1 p-1.5 ${tone === "dark" ? "bg-[#242c30]" : "bg-[#e6ebed]"}`}>
                    <span className="mb-1 size-2 rounded-xs bg-current" />
                    <span className="h-0.5 bg-current opacity-35" /><span className="h-0.5 bg-current opacity-35" />
                  </span>
                  <span className="flex flex-1 flex-col gap-1.5 p-2">
                    <span className="h-1 w-3/5 rounded-full bg-current" />
                    <span className="h-0.5 rounded-full bg-current opacity-25" />
                    <span className="h-0.5 w-4/5 rounded-full bg-current opacity-25" />
                  </span>
                </span>
              )}
            </span>
            <span className="mt-2 flex items-center justify-between text-sm capitalize">
              {mode}{theme.mode === mode && <IconCheck size={14} className="text-primary" aria-hidden />}
            </span>
          </label>
        ))}
      </div>
    </fieldset>
    <div>
      <h3 className="mb-2 text-sm font-semibold">Desktop navigation</h3>
      <label className="flex w-fit cursor-pointer items-center gap-2 text-sm">
        <Checkbox checked={open} onCheckedChange={value => setOpen(value === true)} />
        Show sidebar labels
      </label>
      <p className="mt-1 pl-6 text-sm text-muted-foreground">Collapse to icons to give the workspace more room.</p>
    </div>
    <Button variant="ghost" size="sm" disabled={theme.mode === "system" && open} onClick={() => {
      theme.chooseTheme("system")
      setOpen(true)
      try { localStorage.removeItem("sira.sidebar.open") } catch {}
      document.cookie = "sidebar_state=; path=/; max-age=0"
    }}>Reset appearance</Button>
  </div>
}

const BIBTEX_CITATION = `@article{tiwater2026sira,
  title   = {{SIRA}: Verifier-Guided Self-Improvement for Robot Agents},
  author  = {{Tiwater}},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://tiwater.github.io/sira/}
}`

const ARCHITECTURE_PLANES = [
  {
    step: "Plane 01",
    title: "Perception Owner",
    summary: "EvidenceScene reconstructs spatial snapshots, monotonic cursors, and observability gates without fabricating unobserved scene state.",
  },
  {
    step: "Plane 02",
    title: "Policy Synthesis & Repair",
    summary: "Closed-loop physical probing, four-layer failure attribution, and selective AST repair compile zero-online-LLM Python skills.",
  },
  {
    step: "Plane 03",
    title: "Governance Kernel",
    summary: "Pure Python stdlib AST sandbox, pre-dispatch SQLite WAL intent journal, and operator-in-the-loop takeover reconciliation.",
  },
  {
    step: "Plane 04",
    title: "Host Actuation",
    summary: "Hot-swappable MuJoCo, HTTP, and physical ROS 2 + Zenoh MCP drivers with explicit evidence-scope separation.",
  },
] as const

function AboutSettings() {
  const { host, evo } = useWorkspace()
  const [copied, setCopied] = useState(false)

  async function copyBibtex() {
    try {
      await navigator.clipboard.writeText(BIBTEX_CITATION)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {}
  }

  return (
    <div className="mx-auto max-w-3xl space-y-8 py-4 sm:py-8">
      <header className="space-y-3 text-center">
        <SiraLogo className="mx-auto size-14" />
        <p className="mx-auto w-fit rounded-full border bg-muted/60 px-3 py-0.5 font-mono text-2xs tracking-wide text-muted-foreground">
          v0.4 · Verifier-Guided Robot Agent System
        </p>
        <div className="space-y-1.5">
          <h2 className="text-2xl font-semibold tracking-tight text-foreground sm:text-3xl">
            SIRA
          </h2>
          <p className="mx-auto max-w-xl text-sm font-medium text-foreground/85 sm:text-base">
            Verifier-Guided Self-Improvement for Robot Agents
          </p>
        </div>
        <p className="text-xs text-muted-foreground">
          Maintained by <strong className="font-medium text-foreground">Tiwater</strong> ·{" "}
          <a href="mailto:research@tiwater.com" className="hover:text-foreground hover:underline">
            research@tiwater.com
          </a>{" "}
          · Apache 2.0 License
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2 pt-1.5">
          <Button asChild size="sm" className="rounded-full px-4">
            <a href="https://tiwater.github.io/sira/" target="_blank" rel="noopener noreferrer">
              Project site
              <IconExternalLink size={14} />
            </a>
          </Button>
          <Button asChild size="sm" variant="outline" className="rounded-full px-4">
            <a href="https://github.com/tiwater/sira" target="_blank" rel="noopener noreferrer">
              <IconBrandGithub size={15} />
              Source code
            </a>
          </Button>
          <Button asChild size="sm" variant="outline" className="rounded-full px-4">
            <a href="https://github.com/tiwater/sira/tree/main/docs" target="_blank" rel="noopener noreferrer">
              <IconBook2 size={15} />
              Documentation
            </a>
          </Button>
        </div>
      </header>

      <p className="mx-auto max-w-2xl border-y py-4 text-center text-sm leading-relaxed text-muted-foreground">
        SIRA studies verifier-guided self-improvement for robot agents—preserving strict separation between
        independent spatial perception, governed policy synthesis, and physical or simulated host actuation while
        compiling auditable, zero-online-LLM executable skills.
      </p>

      <section aria-label="Architecture planes" className="grid gap-3 sm:grid-cols-2">
        {ARCHITECTURE_PLANES.map((plane) => (
          <div key={plane.step} className="rounded-lg border bg-card p-3.5 space-y-1">
            <p className="font-mono text-2xs uppercase tracking-wider text-primary">{plane.step}</p>
            <h3 className="text-sm font-semibold text-foreground">{plane.title}</h3>
            <p className="text-xs leading-relaxed text-muted-foreground">{plane.summary}</p>
          </div>
        ))}
      </section>

      <section aria-label="Active workspace status" className="flex flex-wrap items-center justify-center gap-x-5 gap-y-2 rounded-lg border bg-muted/40 px-4 py-2.5 text-xs text-muted-foreground">
        <span>
          Active host:{" "}
          <strong className="font-medium text-foreground">
            {host?.active_embodiment?.label || host?.driver || "Unconnected"}
          </strong>
        </span>
        {host?.evidence_source && (
          <span className="inline-flex items-center gap-1.5">
            Evidence scope: <EvidenceBadge source={host.evidence_source} compact />
          </span>
        )}
        {evo?.kb_branch && (
          <span>
            KB branch: <code className="font-mono text-foreground">{evo.kb_branch}</code>
          </span>
        )}
      </section>

      <section aria-label="Citation" className="space-y-2 rounded-lg border bg-card p-3.5">
        <div className="flex items-center justify-between gap-2">
          <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            BibTeX Citation
          </h3>
          <Button type="button" size="xs" variant="ghost" onClick={() => void copyBibtex()}>
            {copied ? <IconCheck size={13} className="text-success" /> : <IconCopy size={13} />}
            {copied ? "Copied" : "Copy BibTeX"}
          </Button>
        </div>
        <pre className="overflow-x-auto rounded-md bg-muted/60 p-3 font-mono text-xs leading-relaxed text-foreground">
          {BIBTEX_CITATION}
        </pre>
      </section>
    </div>
  )
}

export function WorkspaceSettings() {
  const { section } = useParams()
  const current = sections.find(item => item.id === section)
  useEffect(() => {
    if (current) writeStoredValue("sira.settings.section", current.id)
  }, [current])
  if (section === "host") return <Navigate replace to="/benchmarks?view=hosts" />
  if (!current) {
    const savedSection = readStoredValue("sira.settings.section", "scenario", (v) =>
      typeof v === "string" && sections.some((s) => s.id === v) ? v : undefined
    )
    return <Navigate replace to={"/settings/" + savedSection} />
  }
  return <div className="grid w-full min-w-0 flex-1 content-start md:content-stretch md:grid-cols-[10rem_minmax(0,1fr)] lg:grid-cols-[12rem_minmax(0,1fr)]">
      <nav aria-label="Settings sections" className="flex flex-wrap items-start gap-1 bg-muted p-2 md:flex-col">
        {sections.map(({ id, label, icon: Icon }) => <NavLink key={id} to={'/settings/' + id}
          className="flex items-center gap-2 rounded-md px-2.5 py-2 text-sm text-muted-foreground hover:bg-muted aria-[current=page]:bg-sidebar-accent aria-[current=page]:font-medium aria-[current=page]:text-foreground md:w-full">
          <Icon size={15} aria-hidden />{label}
        </NavLink>)}
      </nav>
      <section aria-label={current.label} className="min-w-0 space-y-5 p-3 lg:p-5">
        {section === "scenario" ? <ScenarioSettings /> : section === "models" ? <ModelSettings /> : section === "review" ? <PolicyReviewSettings /> : section === "appearance" ? <AppearanceSettings /> : <AboutSettings />}
      </section>
  </div>
}
