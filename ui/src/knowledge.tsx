import { EmptyState } from "./components/empty-state"
import { LoadingState } from "./components/loading-state"
import { CodeView } from "./components/code-view"
import { useState } from "react"
import { IconGitBranch, IconRefresh } from "@tabler/icons-react"
import { Link, useSearchParams } from "react-router"
import { Button } from "./components/ui/button"
import { ItemSwitcher } from "./components/item-switcher"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs"
import { useRead, type Knowledge as Repository } from "./lib/api"
import { useStoredState } from "./lib/storage"
import { FileContent } from "./skills"
import { useWorkspace } from "./workspace"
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
} from "./components/ui/alert-dialog"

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
  const parts = text.split(/(\*\*[^*]+\*\*)/g)
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={idx} className="font-semibold text-foreground">
          {renderCodeSpans(part.slice(2, -2))}
        </strong>
      )
    }
    return <span key={idx}>{renderCodeSpans(part)}</span>
  })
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
        <pre tabIndex={0} className="max-h-[calc(100dvh-8.5rem)] whitespace-pre-wrap break-words">
          {content}
        </pre>
      ) : (
        <article className="max-h-[calc(100dvh-8.5rem)] space-y-1.5 overflow-y-auto rounded-lg border bg-card p-4 text-xs leading-relaxed text-foreground">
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
                <h3 key={idx} className="pt-2 text-xs font-semibold text-foreground border-t first:border-t-0 first:pt-0">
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

export function Knowledge() {
  const { command, pending, evo, revision: commandRevision } = useWorkspace()
  const [revision, refresh] = useState(0)
  const [showMeta, setShowMeta] = useState(false)
  const result = useRead<Repository>("kb/state", revision + commandRevision, 0, undefined, { staleTime: 20_000 })
  const kb = result?.data
  const [params, setParams] = useSearchParams()

  const rawView = params.get("view") || ""
  const path = params.get("file") || ""
  const sha = params.get("commit") || ""

  const tab =
    rawView === "skills" || rawView === "history" || rawView === "forbidden" || rawView === "facts"
      ? rawView
      : path === "FORBIDDEN.md"
        ? "forbidden"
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
              if (value === "facts") setParams({ view: "facts" })
              else if (value === "forbidden") setParams({ view: "forbidden" })
              else if (value === "skills") setParams({ view: "skills", ...(activeSkillPath ? { file: activeSkillPath } : {}) })
              else setParams({ view: "history", ...(activeSha ? { commit: activeSha } : {}) })
            }}
          >
            <div className="flex flex-wrap items-center gap-1.5">
              <TabsList className="h-7">
                <TabsTrigger value="facts" className="text-xs">
                  FACTS.md
                </TabsTrigger>
                <TabsTrigger value="forbidden" className="text-xs">
                  FORBIDDEN.md
                </TabsTrigger>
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
                <button
                  type="button"
                  onClick={() => setShowMeta((v) => !v)}
                  className="rounded px-1.5 py-0.5 transition-colors hover:bg-muted"
                  title="Verified tags and workspace counters"
                >
                  {kb.tags?.length ?? 0} tags · {stats?.recordings_count ?? 0} rec
                </button>
                <Button
                  variant="ghost"
                  size="icon-xs"
                  aria-label="Refresh repository"
                  title="Refresh"
                  onClick={() => refresh((r) => r + 1)}
                >
                  <IconRefresh size={13} />
                </Button>
              </div>
            </div>

            {showMeta && (
              <div className="mt-1.5 py-2 text-xs space-y-1.5 tabular-nums">
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
                  <span>Commits <strong className="text-foreground">{kb.git_log.length}</strong></span>
                  <span>Ledgers <strong className="text-foreground">{stats?.sqlite_ledgers?.length ?? "—"}</strong></span>
                  <span>Traces <strong className="text-foreground">{stats?.llm_calls_logged ?? "—"} / {stats?.mcp_wire_logged ?? "—"}</strong></span>
                  <span>Recordings <strong className="text-foreground">{stats?.recordings_count ?? "—"}</strong></span>
                </div>
                {Boolean(kb.tags?.length) && (
                  <ul className="max-h-28 overflow-auto break-all font-mono text-2xs space-y-0.5 border-t pt-1.5">
                    {kb.tags.map((tag) => (
                      <li key={tag}>{tag}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            <TabsContent value="facts" className="mt-2">
              {kb.facts_md ? <MarkdownDoc content={kb.facts_md} /> : <EmptyState message="No facts recorded." />}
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
                      onValueChange={(file) => setParams({ view: "skills", file })}
                      label="Skill file" className="h-7 min-w-52 flex-1 font-mono text-xs" placeholder="Skill file"
                      options={kb.skills.flatMap(item => [item.skill_py_path, item.skill_md_path]).filter(Boolean).map(file => ({ value: file, label: file }))}
                    />
                    {skill && (
                      <Button size="xs" variant="outline" asChild>
                        <Link to={"/skills/" + encodeURIComponent(skill.skill_py_path)}>Open in Skills</Link>
                      </Button>
                    )}
                  </div>
                  {skill && (
                    <p className="muted truncate" title={skill.verify_detail || ""}>
                      {[skill.status, skill.evidence_source, skill.embodiment_id, skill.mcp_tools_sha256?.slice(0, 10), skill.verify_detail]
                        .filter(Boolean)
                        .join(" · ")}
                    </p>
                  )}
                  {activeSkillPath && (
                    <FileContent
                      path={activeSkillPath}
                      revision={revision + commandRevision}
                      className="max-h-[calc(100dvh-10rem)]"
                    />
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
                      onValueChange={(nextSha) => setParams({ view: "history", commit: nextSha })}
                      label="Commit" className="h-7 min-w-52 flex-1 font-mono text-xs" placeholder="Commit"
                      options={kb.git_log.map(item => ({ value: item.sha, label: `${item.short_sha} · ${item.subject}` }))}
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
                  {commit && (diff?.error ? <p role="alert">{diff.error}</p> : !diff?.data ? <LoadingState label="Loading patch" /> : (
                    diff.data.diff ? <CodeView code={diff.data.diff} lang="diff" className="max-h-[calc(100dvh-9rem)]" /> : <EmptyState message="This patch is empty." />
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
