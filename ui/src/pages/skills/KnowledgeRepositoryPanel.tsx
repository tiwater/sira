import { useState } from "react"
import { Link, useSearchParams } from "react-router"
import { IconAlertTriangle, IconGitBranch, IconRefresh, IconTag } from "@tabler/icons-react"
import {
  BenchmarkEvalLogTable,
  Gate2StatusBadge,
  PolicySemverBadge,
  RuntimeCalibrationStrip,
  SandboxMountedBadge,
} from "../../components/cap-governance-widgets"
import { CodeView } from "../../components/code-view"
import { EmptyState } from "../../components/empty-state"
import { ItemSwitcher } from "../../components/item-switcher"
import { LoadingState } from "../../components/loading-state"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "../../components/ui/alert-dialog"
import { Button } from "../../components/ui/button"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../../components/ui/hover-card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../../components/ui/tabs"
import { SimpleTooltip } from "../../components/ui/tooltip"
import { useRead, type Knowledge as Repository } from "../../lib/api"
import { useStoredState } from "../../lib/storage"
import { useWorkspace } from "../../workspace"
import { FileContent } from "./SkillsCatalogPanel"

function renderCodeSpans(text: string) {
  return text.split(/(`[^`]+`)/g).map((part, idx) =>
    part.startsWith("`") && part.endsWith("`") ? (
      <code key={idx} className="rounded bg-muted px-1 py-0.5 font-mono text-xs font-normal text-foreground">
        {part.slice(1, -1)}
      </code>
    ) : (
      <span key={idx}>{part}</span>
    )
  )
}

function renderInlineMarkdown(text: string) {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, idx) =>
    part.startsWith("**") && part.endsWith("**") ? (
      <strong key={idx} className="font-semibold text-foreground">
        {renderCodeSpans(part.slice(2, -2))}
      </strong>
    ) : (
      <span key={idx}>{renderCodeSpans(part)}</span>
    )
  )
}

function MarkdownDoc({ content }: { content: string }) {
  const [raw, setRaw] = useStoredState("sira.kb.rawMarkdown", false, (v) => (typeof v === "boolean" ? v : undefined))
  const lines = content.split("\n")
  return (
    <div className="space-y-1.5">
      <div className="flex justify-end">
        <Button size="xs" variant="ghost" onClick={() => setRaw((v) => !v)}>
          {raw ? "Formatted" : "Raw markdown"}
        </Button>
      </div>
      {raw ? (
        <pre tabIndex={0} className="max-h-[calc(100dvh-10rem)] whitespace-pre-wrap break-words">
          {content}
        </pre>
      ) : (
        <article className="max-h-[calc(100dvh-10rem)] space-y-1.5 overflow-y-auto rounded-lg border bg-card p-4 text-xs leading-relaxed text-foreground">
          {lines.map((line, idx) => {
            const trimmed = line.trim()
            if (!trimmed) return <div key={idx} className="h-1" />
            if (trimmed.startsWith("# ")) {
              return (
                <h2 key={idx} className="text-sm font-semibold text-foreground">
                  {renderInlineMarkdown(trimmed.slice(2))}
                </h2>
              )
            }
            if (trimmed.startsWith("## ")) {
              return (
                <h3 key={idx} className="border-t pt-2 text-xs font-semibold text-foreground first:border-t-0 first:pt-0">
                  {renderInlineMarkdown(trimmed.slice(3))}
                </h3>
              )
            }
            if (trimmed.startsWith("> ")) {
              return (
                <p key={idx} className="border-l-2 border-primary/40 pl-2.5 text-xs text-muted-foreground">
                  {renderInlineMarkdown(trimmed.slice(2))}
                </p>
              )
            }
            if (trimmed.startsWith("- ")) {
              const indent = line.match(/^\s*/)?.[0].length ?? 0
              return (
                <div
                  key={idx}
                  className={`flex items-baseline gap-1.5 break-words ${indent >= 2 ? "pl-4 text-xs text-muted-foreground" : ""}`}
                >
                  <span aria-hidden className="text-muted-foreground">•</span>
                  <span className="min-w-0 flex-1">{renderInlineMarkdown(trimmed.slice(2))}</span>
                </div>
              )
            }
            return (
              <p key={idx} className="break-words text-muted-foreground">
                {renderInlineMarkdown(trimmed)}
              </p>
            )
          })}
        </article>
      )}
    </div>
  )
}

export function KnowledgeRepositoryPanel() {
  const { command, pending, evo, revision: commandRevision, wsRoute } = useWorkspace()
  const [revision, refresh] = useState(0)
  const [showRawEvalLog, setShowRawEvalLog] = useState(false)
  const result = useRead<Repository>("kb/state", revision + commandRevision, 0, undefined, { staleTime: 20_000 })
  const kb = result?.data
  const [params, setParams] = useSearchParams()

  const rawView = params.get("view") || ""
  const path = params.get("file") || ""
  const sha = params.get("commit") || ""

  const tab =
    rawView === "skills" ||
    rawView === "history" ||
    rawView === "forbidden" ||
    rawView === "facts" ||
    rawView === "eval_log"
      ? rawView
      : path === "FORBIDDEN.md"
        ? "forbidden"
        : path === "BENCHMARK_LOG.md"
          ? "eval_log"
          : "facts"

  const skill = kb?.skills.find((item) => item.skill_py_path === path || item.skill_md_path === path) ?? kb?.skills[0]
  const activeSkillPath =
    path && (path === skill?.skill_py_path || path === skill?.skill_md_path) ? path : skill?.skill_py_path || ""
  const stats = kb?.workspace_stats
  const commit = kb?.git_log.find((item) => item.sha === sha) ?? kb?.git_log[0]
  const activeSha = commit?.sha || ""
  const diff = useRead<{ diff: string }>(
    tab === "history" && activeSha ? "kb/diff?" + new URLSearchParams({ sha: activeSha }) : null,
    revision,
    0,
    undefined,
    { staleTime: 600_000, keepPrevious: true }
  )

  return (
    <>
      <h1 className="sr-only">Knowledge</h1>
      <section className="min-w-0 space-y-2">
        {result?.error ? (
          <p role="alert">{result.error}</p>
        ) : !kb ? (
          <LoadingState label="Loading knowledge repository" />
        ) : (
          <Tabs
            value={tab}
            onValueChange={(value) => {
              if (value === "facts") setParams({ section: "kb", view: "facts" })
              else if (value === "eval_log") setParams({ section: "kb", view: "eval_log" })
              else if (value === "forbidden") setParams({ section: "kb", view: "forbidden" })
              else if (value === "skills")
                setParams({ section: "kb", view: "skills", ...(activeSkillPath ? { file: activeSkillPath } : {}) })
              else setParams({ section: "kb", view: "history", ...(activeSha ? { commit: activeSha } : {}) })
            }}
          >
            <div className="flex flex-wrap items-center gap-1.5">
              <TabsList className="h-7">
                <TabsTrigger value="facts" className="text-xs">FACTS.md</TabsTrigger>
                <TabsTrigger value="eval_log" className="text-xs">
                  Eval Log{kb.benchmark_log_entries?.length ? ` (${kb.benchmark_log_entries.length})` : ""}
                </TabsTrigger>
                <TabsTrigger value="forbidden" className="text-xs">FORBIDDEN.md</TabsTrigger>
                <TabsTrigger value="skills" className="text-xs">
                  Skills{kb.skills.length ? ` (${kb.skills.length})` : ""}
                </TabsTrigger>
                <TabsTrigger value="history" className="text-xs">
                  History{kb.git_log.length ? ` (${kb.git_log.length})` : ""}
                </TabsTrigger>
              </TabsList>
              <div className="ml-auto flex flex-wrap items-center gap-1.5 text-2xs text-muted-foreground tabular-nums">
                <span className="tag">
                  <IconGitBranch size={12} />
                  {kb.branch || "—"}
                </span>

                <HoverCard>
                  <HoverCardTrigger asChild>
                    <button
                      type="button"
                      className="inline-flex items-center gap-1 rounded border bg-card px-1.5 py-0.5 font-mono text-foreground transition-colors hover:bg-muted"
                    >
                      <IconTag size={11} className="text-primary" aria-hidden />
                      {kb.latest_policy_version || `next ${kb.next_policy_semver || "policy/v0.1.0"}`}
                    </button>
                  </HoverCardTrigger>
                  <HoverCardContent align="end" className="w-72 space-y-1.5 text-2xs">
                    <div className="font-semibold text-foreground">Workspace Policy SemVer Tags</div>
                    <div className="text-muted-foreground">
                      Next promotion tag:{" "}
                      <span className="font-mono text-foreground">{kb.next_policy_semver || "policy/v0.1.0"}</span>
                    </div>
                    {kb.policy_semver_tags?.length ? (
                      <div className="flex flex-wrap gap-1 pt-0.5 font-mono">
                        {kb.policy_semver_tags.map((t) => (
                          <span key={t} className="rounded bg-primary/15 px-1.5 py-0.5 text-primary">
                            {t}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <div className="text-muted-foreground">No frozen policy/v* tags minted yet.</div>
                    )}
                  </HoverCardContent>
                </HoverCard>

                {kb.gate2_summary && (kb.gate2_summary.active_mounted_count > 0 || kb.gate2_summary.blocked_regression_count > 0) && (
                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <button
                        type="button"
                        className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono transition-colors ${
                          kb.gate2_summary.blocked_regression_count > 0
                            ? "border-destructive/40 bg-destructive/10 text-destructive"
                            : "bg-card text-foreground hover:bg-muted"
                        }`}
                      >
                        {kb.gate2_summary.blocked_regression_count > 0 && <IconAlertTriangle size={11} aria-hidden />}
                        {kb.gate2_summary.active_mounted_count} mounted
                        {kb.gate2_summary.blocked_regression_count > 0
                          ? ` · ${kb.gate2_summary.blocked_regression_count} blocked`
                          : ""}
                      </button>
                    </HoverCardTrigger>
                    <HoverCardContent align="end" className="w-80 space-y-2 text-2xs">
                      <div className="font-semibold text-foreground">Gate-2 &amp; Sandbox Mounts</div>
                      <div>
                        <div className="text-muted-foreground">Mounted for skills.invoke():</div>
                        {kb.gate2_summary.mounted_skills?.length ? (
                          <div className="mt-1 flex flex-wrap gap-1 font-mono">
                            {kb.gate2_summary.mounted_skills.map((name) => (
                              <span key={name} className="rounded bg-secondary px-1.5 py-0.5 text-secondary-foreground">
                                {name}
                              </span>
                            ))}
                          </div>
                        ) : (
                          <div className="text-muted-foreground">None</div>
                        )}
                      </div>
                      {(kb.gate2_summary.blocked_skills?.length ?? 0) > 0 && (
                        <div className="border-t pt-1.5 space-y-1">
                          <div className="font-medium text-destructive">Blocked by Gate-2 Regression:</div>
                          {kb.gate2_summary.blocked_skills.map((b) => (
                            <div key={b.skill_name} className="rounded bg-destructive/10 px-2 py-1 font-mono">
                              <div className="font-semibold text-destructive">
                                {b.skill_name}
                                {b.regression_summary ? ` (${b.regression_summary.passed}/${b.regression_summary.total})` : ""}
                              </div>
                              {b.regressed_tasks.length > 0 && (
                                <div className="text-muted-foreground">
                                  regressed: {b.regressed_tasks.join(", ")}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </HoverCardContent>
                  </HoverCard>
                )}
                <HoverCard>
                  <HoverCardTrigger asChild>
                    <button
                      type="button"
                      className="rounded border bg-card px-1.5 py-0.5 font-mono transition-colors hover:bg-muted hover:text-foreground"
                    >
                      {kb.tags?.length ?? 0} tags · {stats?.recordings_count ?? 0} rec
                    </button>
                  </HoverCardTrigger>
                  <HoverCardContent align="end" className="w-76 space-y-2 tabular-nums">
                    <div className="grid grid-cols-2 gap-1.5 text-2xs text-muted-foreground">
                      <span>Commits <strong className="font-mono text-foreground">{kb.git_log.length}</strong></span>
                      <span>Ledgers <strong className="font-mono text-foreground">{stats?.sqlite_ledgers?.length ?? "—"}</strong></span>
                      <span>Traces <strong className="font-mono text-foreground">{stats?.llm_calls_logged ?? "—"} / {stats?.mcp_wire_logged ?? "—"}</strong></span>
                      <span>Recordings <strong className="font-mono text-foreground">{stats?.recordings_count ?? "—"}</strong></span>
                    </div>
                    {Boolean(kb.tags?.length) && (
                      <ul className="max-h-28 space-y-0.5 overflow-auto border-t pt-1.5 font-mono text-2xs break-all text-muted-foreground">
                        {kb.tags.map((tag) => (
                          <li key={tag}>{tag}</li>
                        ))}
                      </ul>
                    )}
                  </HoverCardContent>
                </HoverCard>
                <SimpleTooltip content="Refresh repository">
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    aria-label="Refresh repository"
                    onClick={() => refresh((r) => r + 1)}
                  >
                    <IconRefresh size={13} />
                  </Button>
                </SimpleTooltip>
              </div>
            </div>

            <TabsContent value="facts" className="mt-2 space-y-2.5">
              {Boolean(kb.facts_calibration?.length) && (
                <RuntimeCalibrationStrip items={kb.facts_calibration!} />
              )}
              {kb.facts_md ? <MarkdownDoc content={kb.facts_md} /> : <EmptyState message="No facts recorded." />}
            </TabsContent>

            <TabsContent value="eval_log" className="mt-2 space-y-2">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="text-2xs text-muted-foreground">
                  Stage-2 frozen policy evaluations (<code className="font-mono">BENCHMARK_LOG.md</code>)
                </span>
                {Boolean(kb.benchmark_log_md) && (
                  <Button size="xs" variant="ghost" onClick={() => setShowRawEvalLog((v) => !v)}>
                    {showRawEvalLog ? "Structured table" : "Raw markdown"}
                  </Button>
                )}
              </div>
              {showRawEvalLog && kb.benchmark_log_md ? (
                <pre tabIndex={0} className="max-h-[calc(100dvh-11rem)] overflow-auto rounded-lg border bg-card p-3 font-mono text-xs whitespace-pre">
                  {kb.benchmark_log_md}
                </pre>
              ) : (
                <BenchmarkEvalLogTable entries={kb.benchmark_log_entries || []} />
              )}
            </TabsContent>

            <TabsContent value="forbidden" className="mt-2">
              {kb.forbidden_md ? <MarkdownDoc content={kb.forbidden_md} /> : <EmptyState message="No forbidden patterns recorded." />}
            </TabsContent>

            <TabsContent value="skills" className="mt-2 space-y-2">
              {kb.skills.length ? (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <ItemSwitcher
                      value={activeSkillPath}
                      onValueChange={(file) => setParams({ section: "kb", view: "skills", file })}
                      label="Skill file"
                      className="h-7 min-w-52 flex-1 font-mono text-xs"
                      placeholder="Skill file"
                      options={kb.skills
                        .flatMap((item) => [item.skill_py_path, item.skill_md_path])
                        .filter(Boolean)
                        .map((file) => ({ value: file, label: file }))}
                    />
                    {skill && (
                      <Button size="xs" variant="outline" asChild>
                        <Link to={wsRoute("/skills/" + encodeURIComponent(skill.skill_py_path))}>Open in Skills</Link>
                      </Button>
                    )}
                  </div>
                  {skill && (
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <PolicySemverBadge version={skill.policy_version} />
                      <Gate2StatusBadge
                        stage={skill.promotion_stage || skill.status}
                        regression={skill.regression_summary}
                        regressedTasks={skill.regressed_tasks}
                      />
                      <SandboxMountedBadge skillName={skill.skill_name} mounted={skill.mounted_in_sandbox} />
                      <p className="muted truncate" title={skill.verify_detail || ""}>
                        {[skill.status, skill.evidence_source, skill.embodiment_id, skill.mcp_tools_sha256?.slice(0, 10), skill.verify_detail]
                          .filter(Boolean)
                          .join(" · ")}
                      </p>
                    </div>
                  )}
                  {activeSkillPath && (
                    <FileContent path={activeSkillPath} revision={revision + commandRevision} className="max-h-[calc(100dvh-12rem)]" />
                  )}
                </>
              ) : (
                <EmptyState message="No skill files yet." />
              )}
            </TabsContent>

            <TabsContent value="history" className="mt-2 space-y-2">
              {kb.git_log.length ? (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <ItemSwitcher
                      value={activeSha}
                      onValueChange={(nextSha) => setParams({ section: "kb", view: "history", commit: nextSha })}
                      label="Commit"
                      className="h-7 min-w-52 flex-1 font-mono text-xs"
                      placeholder="Commit"
                      options={kb.git_log.map((item) => ({
                        value: item.sha,
                        label: `${item.short_sha} · ${item.subject}`,
                      }))}
                    />
                    {commit && (
                      <>
                        <span className="muted shrink-0 tabular-nums">{commit.date}</span>
                        <AlertDialog>
                          <AlertDialogTrigger asChild>
                            <Button size="xs" variant="outline" disabled={pending || evo?.busy}>
                              Restore draft
                            </Button>
                          </AlertDialogTrigger>
                          <AlertDialogContent>
                            <AlertDialogHeader>
                              <AlertDialogTitle>Restore policy from {commit.short_sha}?</AlertDialogTitle>
                              <AlertDialogDescription>
                                Creates a draft revision that requires verification before reuse.
                              </AlertDialogDescription>
                            </AlertDialogHeader>
                            <AlertDialogFooter>
                              <AlertDialogCancel>Cancel</AlertDialogCancel>
                              <AlertDialogAction onClick={() => command("kb/rollback", { sha: activeSha })}>
                                Restore draft
                              </AlertDialogAction>
                            </AlertDialogFooter>
                          </AlertDialogContent>
                        </AlertDialog>
                      </>
                    )}
                  </div>
                  {commit &&
                    (diff?.error ? (
                      <p role="alert">{diff.error}</p>
                    ) : !diff?.data ? (
                      <LoadingState label="Loading patch" />
                    ) : diff.data.diff ? (
                      <CodeView code={diff.data.diff} lang="diff" className="max-h-[calc(100dvh-11rem)]" />
                    ) : (
                      <EmptyState message="This patch is empty." />
                    ))}
                </>
              ) : (
                <EmptyState message="No commits yet." />
              )}
            </TabsContent>
          </Tabs>
        )}
      </section>
    </>
  )
}
