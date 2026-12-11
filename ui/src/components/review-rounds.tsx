import { useSearchParams } from "react-router"
import { IconCheck, IconClock, IconGitBranch, IconMessageQuestion } from "@tabler/icons-react"
import frozen from "../../../tests/fixtures/rax-comparison/reviewer-transfer-v2/frozen.json"
import summary from "../../../tests/fixtures/rax-comparison/reviewer-transfer-v2/summary.json"
import extensions from "../../../tests/fixtures/rax-comparison/reviewer-round-limit-5/extensions.json"
import limitResults from "../../../tests/fixtures/rax-comparison/reviewer-round-limit-5/summary.json"
import { ItemSwitcher } from "./item-switcher"
import { Button } from "./ui/button"

type Arm = "astra" | "carbon"
type Policy = Record<string, number>
type Vote = { decision: string; reason: string }
type Check = { case: string; passed: boolean }
type Round = {
  round: number
  author?: Vote & { policy?: Policy | null }
  reviewer?: Vote
  author_signoff?: Vote
  policy_sha256?: string
  candidate_checks?: Check[]
  gains?: string[]
  losses?: string[]
}
type Trace = {
  replicate: number
  arm: string
  policy?: Policy
  calls: { text: string }[]
  rounds?: Round[]
  attempts: { status: string; role: string; timeout_s: number }[]
  selection?: string
  error?: string
  probe_checks?: Partial<Record<string, Check[]>>
}

const traces: Trace[] = frozen
const continued: Trace[] = extensions
const reviewers: Arm[] = ["astra", "carbon"]
const names = { astra: "Astra", carbon: "Carbon" }
const draftScores = summary.systems.direct.replicates
const experimentOptions = [
  { value: "original", label: "Original two-round pilot" },
  { value: "5", label: "Two vs. five rounds" },
]
type PairedScore = (typeof limitResults.systems.direct)[number]

function policyChange(original: Policy, candidate: Policy) {
  const changes = Object.entries(candidate).filter(([key, value]) => value !== original[key])
  return changes.length ? changes.map(([key, value]) => `${key} ${original[key]} → ${value}`).join(" · ") : "Keep original coefficients"
}

function Prose({ text }: { text: string }) {
  return <p className="text-pretty text-sm leading-relaxed text-muted-foreground [overflow-wrap:anywhere]">
    {text.split(/(`[^`]+`)/g).map((s, i) => s.startsWith("`") && s.endsWith("`")
      ? <code key={i} className="text-[0.92em]">{s.slice(1, -1)}</code> : s)}
  </p>
}

function probePrediction(trace: Trace): string | undefined {
  const probe = Object.keys(trace.probe_checks ?? {})[0]
  const first = trace.calls[0]
  if (!probe || !first) return
  // The archived first call precedes the structured round records.
  try {
    const vote = JSON.parse(first.text.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, ""))
    if (vote.decision === probe && typeof vote.reason === "string") return vote.reason
  } catch { /* The recorded checks can still be displayed without a parsed prediction. */ }
}

function DevelopmentScreen({ round }: { round: Round }) {
  if (!round.candidate_checks || !round.gains || !round.losses) return null
  const gains = new Set(round.gains)
  const losses = new Set(round.losses)
  const checks = round.candidate_checks
  const passed = checks.filter(c => c.passed).length
  const before = passed - gains.size + losses.size
  const categories = [
    { label: "Still passing", color: "bg-primary/45", size: passed - gains.size },
    { label: "Recovered", color: "bg-success", size: gains.size },
    { label: "Regressed", color: "bg-destructive", size: losses.size },
    { label: "Still failing", color: "bg-muted-foreground/20", size: checks.length - passed - losses.size },
  ]
  return <div className="space-y-1.5">
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 text-xs">
      <span className="text-muted-foreground">Development cases passed</span>
      <span className="font-mono tabular-nums">{before} → <strong>{passed}</strong> / {checks.length}</span>
    </div>
    <div className="flex h-2 overflow-hidden rounded-sm" role="img" aria-label={categories.map(c => `${c.label} ${c.size}`).join(", ")}>
      {categories.filter(c => c.size > 0).map(c => <span key={c.label} title={`${c.size} · ${c.label}`}
        className={c.color} style={{flex: c.size}} />)}
    </div>
    <div className="flex flex-wrap gap-x-3 text-xs tabular-nums">
      <span className={gains.size ? "font-medium text-success" : "text-muted-foreground"}>{gains.size} recovered</span>
      <span className={losses.size ? "font-medium text-destructive" : "text-muted-foreground"}>{losses.size} regressed</span>
    </div>
  </div>
}

function RoundStep({ round, original, arm, matchingRound }: {
  round: Round; original: Policy; arm: Arm; matchingRound?: number
}) {
  const author = round.author
  const candidate = author?.decision === "keep" ? original : author?.policy
  const review = round.reviewer
  const other = arm === "astra" ? "Carbon" : "Astra"
  const challenge = review?.decision === "challenge"
  const rows = [
    { label: "Astra · author proposal", vote: author },
    { label: `${names[arm]} · reviewer vote`, vote: review },
    { label: "Astra · author signoff", vote: round.author_signoff },
  ]
  return <li className="relative ps-6 pb-5 last:pb-0">
    <span aria-hidden className="absolute start-0 top-1 flex size-3 items-center justify-center rounded-full bg-background ring-2 ring-primary/55" />
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
        <h4 className="text-sm font-semibold">Round {round.round}</h4>
        {candidate && <span className="font-mono text-xs">{policyChange(original, candidate)}</span>}
      </div>
      {matchingRound !== undefined && <p className="text-xs text-primary">Same candidate as {other} round {matchingRound}</p>}
      <DevelopmentScreen round={round} />
      <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-sm">
        {review ? <>
          {challenge ? <IconMessageQuestion className="size-4 text-warning" aria-hidden /> : <IconCheck className="size-4 text-success" aria-hidden />}
          <span>{names[arm]} {challenge ? "challenged" : "agreed"}</span>
          {round.author_signoff && <span>· Author {round.author_signoff.decision === "agree" ? "signed" : "challenged"}</span>}
        </> : <span className="text-muted-foreground">{author ? "Reviewer vote missing" : "Author response missing"}</span>}
      </div>
      {author && <details>
        <summary className="w-fit cursor-pointer text-xs font-medium text-primary">Read exchange</summary>
        <div className="mt-2 space-y-3 rounded-md bg-muted/60 p-3">
          {rows.map(({ label, vote }) => vote && <div key={label}>
            <p className="mb-1 text-xs font-semibold">{label}</p><Prose text={vote.reason} />
          </div>)}
          {!!round.gains?.length && <p className="break-words text-xs">Recovered cases · {round.gains.join(", ")}</p>}
          {!!round.losses?.length && <p className="break-words text-xs">Regressed cases · {round.losses.join(", ")}</p>}
          {round.policy_sha256 && <p className="break-all font-mono text-2xs text-muted-foreground">Policy SHA-256 · {round.policy_sha256}</p>}
        </div>
      </details>}
    </div>
  </li>
}

function ReviewLane({ arm, trace, peer, original, paired, extended }: {
  arm: Arm; trace: Trace; peer?: Trace; original: Policy; paired?: PairedScore; extended: boolean
}) {
  const score = summary.systems[arm].replicates.find(r => r.replicate === trace.replicate)
  const accepted = trace.selection === "accepted_after_screen"
  const timeout = trace.attempts.find(a => a.status === "timeout")
  const rounds = trace.rounds ?? []
  const probe = Object.keys(trace.probe_checks ?? {})[0]
  const prediction = probePrediction(trace)
  const probeLabel = probe === "goal_change" ? "Goal changes" : probe === "stationary" ? "Stationary holds" : probe
  const outcomes: Record<string, string> = {
    accepted_after_screen: "Both agents signed the revision.",
    agreed_to_keep: "Both agents agreed to keep the original.",
    incumbent_unresolved: "Round limit reached without agreement.",
    incumbent_after_error: trace.error || "Review ended with an error.",
    review_unavailable: trace.error || "Review unavailable.",
  }
  const name = names[arm]
  const heldOutPassed = paired?.new_passed ?? score?.passed
  const assigned = paired?.assigned ?? score?.assigned
  return <section aria-label={`${name} reviewer`} className="min-w-0 space-y-4">
    <div>
      <h3 className="text-base font-semibold">{name} reviewer</h3>
      <p className="text-xs text-muted-foreground">Astra author · {arm === "astra" ? "Astra medium" : "Carbon low"} review</p>
      {paired && <p className="mt-1 text-xs text-muted-foreground">{extended
        ? "The saved dialogue continues from round 3."
        : "This dialogue ended before an extra round could start."}</p>}
    </div>
    {probeLabel && <details>
      <summary className="w-fit cursor-pointer text-xs text-muted-foreground">Opening probe · {probeLabel}</summary>
      <div className="mt-2">{prediction && <Prose text={prediction} />}</div>
    </details>}
    {rounds.length > 0 && <ol className="relative ms-1 before:absolute before:inset-y-2 before:start-[5px] before:w-px before:bg-border">
      {rounds.map(r => <RoundStep key={r.round} round={r} arm={arm} original={original}
        matchingRound={peer?.rounds?.find(p => r.policy_sha256 && p.policy_sha256 === r.policy_sha256)?.round} />)}
    </ol>}
    <div className="space-y-1 rounded-md bg-muted px-3 py-2.5">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        {timeout ? <IconClock className="size-4 text-warning" aria-hidden /> : <IconGitBranch className="size-4 text-primary" aria-hidden />}
        <strong className="text-sm">{accepted ? "Revised policy selected" : trace.policy ? "Original policy retained" : "No policy selected"}</strong>
      </div>
      <p className="text-xs text-muted-foreground">{outcomes[trace.selection ?? ""] ?? "Selection unavailable"}</p>
      {paired ? <div className="space-y-1 text-sm">
        <p>Two-round limit <b className="ms-1 font-mono">{paired.old_passed}/{paired.assigned}</b></p>
        <p>Five-round limit <b className="ms-1 font-mono">{paired.new_passed}/{paired.assigned}</b></p>
        <p className="text-xs text-muted-foreground">{paired.wins} newly passed · {paired.losses} newly failed on matched layouts</p>
      </div> : score && <p className="text-sm"><b className="font-mono">{score.passed}/{score.assigned}</b> held-out layouts passed</p>}
      {assigned !== undefined && heldOutPassed !== undefined && <p className="text-xs font-medium">
        {heldOutPassed === assigned && assigned > 0 ? "All-layout requirement met" :
          `All-layout requirement missed · ${assigned - heldOutPassed} failed`}
      </p>}
    </div>
  </section>
}

export default function ReviewRounds() {
  const [params, setParams] = useSearchParams()
  const compare = params.get("cap") === "5"
  const selected = draftScores.find(r => String(r.replicate + 1) === params.get("draft")) ?? draftScores[0]
  const group = traces.filter(t => t.replicate === selected.replicate).map(t => {
    if (!compare) return t
    return continued.find(c => c.replicate === t.replicate && c.arm === t.arm) ?? t
  })
  const original = group.find(t => t.arm === "direct")?.policy
  const originalScore = compare ? limitResults.systems.direct.find(s => s.replicate === selected.replicate) : undefined
  return <div className="space-y-5 py-1">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <ItemSwitcher label="Review experiment" value={compare ? "5" : "original"} options={experimentOptions} fitContent
          onValueChange={value => setParams(current => {
            const next = new URLSearchParams(current)
            if (value === "5") next.set("cap", value)
            else next.delete("cap")
            return next
          })} />
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Shared policy draft">
          {draftScores.map(s => <Button key={s.replicate} size="sm" variant={s === selected ? "secondary" : "ghost"}
            aria-pressed={s === selected} onClick={() => setParams(current => {
              const next = new URLSearchParams(current)
              next.set("draft", String(s.replicate + 1))
              return next
            })}>Draft {s.replicate + 1}</Button>)}
        </div>
      </div>
      <span className="text-xs text-muted-foreground">Archived experiment · Planar MuJoCo</span>
    </div>
    <section aria-label="Original draft" className="space-y-1">
      <h2 className="text-sm font-semibold">Shared Astra draft <span className="ms-2 font-mono">{originalScore?.old_passed ?? selected.passed}/{originalScore?.assigned ?? selected.assigned}</span>
        <span className="ms-1 text-xs font-normal text-muted-foreground">held-out layouts passed</span></h2>
      <p className="text-sm text-muted-foreground">{compare
        ? "Only dialogues that reached the two-round limit could continue. Both limits used the same model time allowance. The scores below compare their selected policies on the same fresh layouts."
        : "Each reviewer started with this controller. They saw development cases during review. Held-out layouts were scored after policy selection."}</p>
      {original && <details>
        <summary className="w-fit cursor-pointer text-xs text-primary">Original coefficients</summary>
        <p className="mt-1 font-mono text-xs">{Object.entries(original).map(([k,v]) => `${k} ${v}`).join(" · ")}</p>
      </details>}
    </section>
    <div key={`${selected.replicate}-${compare}`} className="grid gap-x-8 gap-y-6 md:grid-cols-2">
      {reviewers.map(arm => {
        const trace = group.find(t => t.arm === arm)
        return trace && original && <ReviewLane key={arm} arm={arm} trace={trace} original={original}
          paired={compare ? limitResults.systems[arm].find(s => s.replicate === selected.replicate) : undefined}
          extended={continued.includes(trace)}
          peer={group.find(t => t.arm !== arm && t.arm !== "direct")} />
      })}
    </div>
  </div>
}
