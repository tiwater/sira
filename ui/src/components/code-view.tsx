import { memo, useMemo, type ReactNode } from "react"
import { cn } from "@/lib/utils"

export type CodeLanguage = "python" | "json" | "diff" | "fenced" | "plain"

const PY_KEYWORDS = new Set([
  "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
  "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in",
  "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
  "with", "yield", "match", "case",
])

const PY_CONSTANTS = new Set(["True", "False", "None"])

const PY_BUILTINS = new Set([
  "abs", "all", "any", "bool", "bytes", "callable", "dict", "enumerate", "Exception",
  "filter", "float", "getattr", "hasattr", "int", "isinstance", "KeyError", "len", "list",
  "map", "max", "min", "object", "open", "print", "range", "repr", "reversed", "round",
  "RuntimeError", "set", "setattr", "slice", "sorted", "str", "sum", "super", "tuple",
  "type", "TypeError", "ValueError", "zip",
])

type TokenSpan = { cls: string | null; text: string }

function tokenizePython(code: string): TokenSpan[] {
  const tokens: TokenSpan[] = []
  const n = code.length
  let i = 0
  let expectDefName = false

  const push = (cls: string | null, text: string) => {
    if (!text) return
    const last = tokens[tokens.length - 1]
    if (last && last.cls === cls) last.text += text
    else tokens.push({ cls, text })
  }

  while (i < n) {
    const ch = code[i]

    // Comments
    if (ch === "#") {
      let end = code.indexOf("\n", i)
      if (end === -1) end = n
      push("syn-comment", code.slice(i, end))
      i = end
      continue
    }

    // String prefixes (f, r, b, u and 2-char combos) followed by quote
    if (
      (ch === "f" || ch === "F" || ch === "r" || ch === "R" || ch === "b" || ch === "B" || ch === "u" || ch === "U") &&
      (code[i + 1] === '"' ||
        code[i + 1] === "'" ||
        ((code[i + 1] === "r" || code[i + 1] === "R" || code[i + 1] === "f" || code[i + 1] === "F" || code[i + 1] === "b" || code[i + 1] === "B") &&
          (code[i + 2] === '"' || code[i + 2] === "'")))
    ) {
      const prefixLen = code[i + 1] === '"' || code[i + 1] === "'" ? 1 : 2
      const quoteStart = i + prefixLen
      const q = code[quoteStart]
      const isTriple = code[quoteStart + 1] === q && code[quoteStart + 2] === q
      let j = quoteStart + (isTriple ? 3 : 1)
      while (j < n) {
        if (code[j] === "\\") {
          j += 2
          continue
        }
        if (isTriple) {
          if (code[j] === q && code[j + 1] === q && code[j + 2] === q) {
            j += 3
            break
          }
        } else {
          if (code[j] === q || code[j] === "\n") {
            if (code[j] === q) j += 1
            break
          }
        }
        j += 1
      }
      push("syn-string", code.slice(i, j))
      i = j
      expectDefName = false
      continue
    }

    // Quoted strings (single, double, triple)
    if (ch === '"' || ch === "'") {
      const isTriple = code[i + 1] === ch && code[i + 2] === ch
      let j = i + (isTriple ? 3 : 1)
      while (j < n) {
        if (code[j] === "\\") {
          j += 2
          continue
        }
        if (isTriple) {
          if (code[j] === ch && code[j + 1] === ch && code[j + 2] === ch) {
            j += 3
            break
          }
        } else {
          if (code[j] === ch || code[j] === "\n") {
            if (code[j] === ch) j += 1
            break
          }
        }
        j += 1
      }
      push("syn-string", code.slice(i, j))
      i = j
      expectDefName = false
      continue
    }

    // Decorators
    if (ch === "@" && (i === 0 || code[i - 1] === "\n" || code[i - 1] === " " || code[i - 1] === "\t")) {
      let j = i + 1
      while (j < n && /[A-Za-z0-9_.]/.test(code[j])) j += 1
      if (j > i + 1) {
        push("syn-builtin", code.slice(i, j))
        i = j
        continue
      }
    }

    // Numbers
    if (
      (ch >= "0" && ch <= "9") ||
      (ch === "." && i + 1 < n && code[i + 1] >= "0" && code[i + 1] <= "9")
    ) {
      const m = code.slice(i).match(/^(?:0[xXoObB][0-9a-fA-F_]+|\d[\d_]*(?:\.[\d_]*)?(?:[eE][+-]?\d[\d_]*)?|\.\d[\d_]*(?:[eE][+-]?\d[\d_]*)?)/)
      if (m) {
        push("syn-number", m[0])
        i += m[0].length
        expectDefName = false
        continue
      }
    }

    // Identifiers, keywords, builtins, calls
    if (/[A-Za-z_]/.test(ch)) {
      let j = i + 1
      while (j < n && /[A-Za-z0-9_]/.test(code[j])) j += 1
      const word = code.slice(i, j)
      if (expectDefName) {
        push("syn-func", word)
        expectDefName = false
      } else if (PY_KEYWORDS.has(word)) {
        push("syn-keyword", word)
        if (word === "def" || word === "class") expectDefName = true
      } else if (PY_CONSTANTS.has(word)) {
        push("syn-builtin", word)
      } else if (PY_BUILTINS.has(word)) {
        push("syn-builtin", word)
      } else if (code[j] === "(") {
        push("syn-func", word)
      } else {
        push(null, word)
      }
      i = j
      continue
    }

    // Punctuation
    if (/[()[\]{}:.,]/.test(ch)) {
      push("syn-punct", ch)
      i += 1
      continue
    }

    // Whitespace or operators
    if (ch !== " " && ch !== "\t") expectDefName = false
    push(null, ch)
    i += 1
  }

  return tokens
}

function tokenizeJson(code: string): TokenSpan[] {
  const tokens: TokenSpan[] = []
  const n = code.length
  let i = 0

  const push = (cls: string | null, text: string) => {
    if (!text) return
    const last = tokens[tokens.length - 1]
    if (last && last.cls === cls) last.text += text
    else tokens.push({ cls, text })
  }

  while (i < n) {
    const ch = code[i]

    if (ch === '"') {
      let j = i + 1
      while (j < n) {
        if (code[j] === "\\") {
          j += 2
          continue
        }
        if (code[j] === '"') {
          j += 1
          break
        }
        if (code[j] === "\n") break
        j += 1
      }
      // Look ahead past whitespace to distinguish property key vs string value
      let k = j
      while (k < n && (code[k] === " " || code[k] === "\t")) k += 1
      push(code[k] === ":" ? "syn-key" : "syn-string", code.slice(i, j))
      i = j
      continue
    }

    if (ch === "-" || (ch >= "0" && ch <= "9")) {
      const m = code.slice(i).match(/^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/)
      if (m) {
        push("syn-number", m[0])
        i += m[0].length
        continue
      }
    }

    if (ch === "t" && code.startsWith("true", i) && !/[A-Za-z0-9_]/.test(code[i + 4] ?? "")) {
      push("syn-builtin", "true")
      i += 4
      continue
    }
    if (ch === "f" && code.startsWith("false", i) && !/[A-Za-z0-9_]/.test(code[i + 5] ?? "")) {
      push("syn-builtin", "false")
      i += 5
      continue
    }
    if (ch === "n" && code.startsWith("null", i) && !/[A-Za-z0-9_]/.test(code[i + 4] ?? "")) {
      push("syn-builtin", "null")
      i += 4
      continue
    }

    if (/[{}[\]:,]/.test(ch)) {
      push("syn-punct", ch)
      i += 1
      continue
    }

    push(null, ch)
    i += 1
  }

  return tokens
}

function renderTokens(tokens: TokenSpan[]): ReactNode[] {
  return tokens.map((tok, idx) =>
    tok.cls ? (
      <span key={idx} className={tok.cls}>
        {tok.text}
      </span>
    ) : (
      tok.text
    )
  )
}

function renderInlineCode(line: string, lang: "python" | "json" | "plain"): ReactNode {
  if (lang === "python") return renderTokens(tokenizePython(line))
  if (lang === "json") return renderTokens(tokenizeJson(line))
  return line
}

function renderStatLine(line: string): ReactNode {
  const m = line.match(/^(.*\|\s*\d+\s+)([+-]+)$/)
  if (!m) return line
  const [, prefix, bar] = m
  const plusCount = bar.indexOf("-") === -1 ? bar.length : bar.indexOf("-")
  const plus = bar.slice(0, plusCount)
  const minus = bar.slice(plusCount)
  return (
    <>
      <span>{prefix}</span>
      {plus && <span className="diff-stat-add">{plus}</span>}
      {minus && <span className="diff-stat-del">{minus}</span>}
    </>
  )
}

function renderDiff(diff: string): ReactNode {
  const lines = diff.split("\n")
  let currentLang: "python" | "json" | "plain" = "python"
  let inHunk = false

  return lines.map((line, idx) => {
    if (line.startsWith("diff --git ") || line.startsWith("--- ") || line.startsWith("+++ ")) {
      inHunk = false
      if (line.endsWith(".py") || line.includes(".py ")) currentLang = "python"
      else if (line.endsWith(".json") || line.includes(".json ")) currentLang = "json"
      else if (line.endsWith(".md") || line.includes(".md ")) currentLang = "plain"
      return (
        <div key={idx} className="diff-line diff-meta">
          {line || " "}
        </div>
      )
    }
    if (
      line.startsWith("commit ") ||
      line.startsWith("Merge:") ||
      line.startsWith("Author:") ||
      line.startsWith("AuthorDate:") ||
      line.startsWith("Commit:") ||
      line.startsWith("CommitDate:") ||
      line.startsWith("index ")
    ) {
      inHunk = false
      return (
        <div key={idx} className="diff-line diff-meta">
          {line}
        </div>
      )
    }
    if (line.startsWith("@@")) {
      inHunk = true
      return (
        <div key={idx} className="diff-line diff-hunk">
          {line}
        </div>
      )
    }
    if (inHunk && line.startsWith("+") && !line.startsWith("+++")) {
      return (
        <div key={idx} className="diff-line diff-add">
          <span className="diff-sign">+</span>
          <span>{renderInlineCode(line.slice(1), currentLang) || " "}</span>
        </div>
      )
    }
    if (inHunk && line.startsWith("-") && !line.startsWith("---")) {
      return (
        <div key={idx} className="diff-line diff-del">
          <span className="diff-sign">-</span>
          <span>{renderInlineCode(line.slice(1), currentLang) || " "}</span>
        </div>
      )
    }
    if (!inHunk && /^\s.+\|\s*\d+\s+[+-]+$/.test(line)) {
      return (
        <div key={idx} className="diff-line diff-ctx">
          {renderStatLine(line)}
        </div>
      )
    }
    if (inHunk && line.startsWith(" ")) {
      return (
        <div key={idx} className="diff-line diff-ctx">
          <span className="diff-sign"> </span>
          <span>{renderInlineCode(line.slice(1), currentLang) || " "}</span>
        </div>
      )
    }
    return (
      <div key={idx} className="diff-line diff-ctx">
        {line || " "}
      </div>
    )
  })
}

export function detectCodeLanguage(path?: string, content?: string): CodeLanguage {
  if (path) {
    const lower = path.toLowerCase()
    if (lower.endsWith(".py")) return "python"
    if (lower.endsWith(".json") || lower.endsWith(".jsonl")) return "json"
    if (lower.endsWith(".diff") || lower.endsWith(".patch")) return "diff"
  }
  if (content) {
    const trimmed = content.trimStart()
    if (trimmed.startsWith("@@") || trimmed.startsWith("--- ") || trimmed.startsWith("diff --git ") || trimmed.startsWith("commit ")) {
      return "diff"
    }
    if ((trimmed.startsWith("{") || trimmed.startsWith("[")) && (trimmed.endsWith("}") || trimmed.endsWith("]"))) {
      return "json"
    }
    if (/^(?:def |class |import |from |# )/.test(trimmed)) return "python"
  }
  return "plain"
}

function renderFenced(text: string): ReactNode {
  const parts: ReactNode[] = []
  const re = /(```[a-zA-Z0-9_-]*\n)([\s\S]*?)(\n```)/g
  let lastIdx = 0
  let match: RegExpExecArray | null
  let key = 0
  while ((match = re.exec(text)) !== null) {
    if (match.index > lastIdx) {
      parts.push(text.slice(lastIdx, match.index))
    }
    const header = match[1]
    const body = match[2]
    const footer = match[3]
    const tag = header.slice(3).trim().toLowerCase()
    const inner =
      tag === "python" || tag === "py"
        ? renderTokens(tokenizePython(body))
        : tag === "json"
          ? renderTokens(tokenizeJson(body))
          : tag === "diff"
            ? renderDiff(body)
            : body
    parts.push(
      <span key={key++} className="syn-comment">
        {header}
      </span>,
      <span key={key++}>{inner}</span>,
      <span key={key++} className="syn-comment">
        {footer}
      </span>
    )
    lastIdx = re.lastIndex
  }
  if (lastIdx < text.length) parts.push(text.slice(lastIdx))
  return parts.length ? parts : text
}

const MAX_HIGHLIGHT_CHARS = 180_000

export const CodeView = memo(function CodeView({
  code,
  lang = "plain",
  className,
}: {
  code: string
  lang?: CodeLanguage
  className?: string
}) {
  const rendered = useMemo(() => {
    if (!code || code.length > MAX_HIGHLIGHT_CHARS || lang === "plain") {
      return code
    }
    if (lang === "diff") {
      return renderDiff(code)
    }
    if (lang === "fenced") {
      return renderFenced(code)
    }
    const tokens = lang === "python" ? tokenizePython(code) : tokenizeJson(code)
    return renderTokens(tokens)
  }, [code, lang])

  return (
    <pre
      tabIndex={0}
      className={cn(lang === "diff" && "code-diff p-0 py-2", className)}
    >
      {rendered}
    </pre>
  )
})
