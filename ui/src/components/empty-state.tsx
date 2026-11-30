import type { ReactNode } from "react"

export function EmptyState({ message, hint, children, compact = false }: {
  message: string
  hint?: string
  children?: ReactNode
  compact?: boolean
}) {
  return (
    <div data-slot="empty-state" className={compact ? "py-2" : "flex flex-1 flex-col items-center justify-center gap-2 px-2 py-8 text-center"}>
      <p className="text-sm text-muted-foreground">{message}</p>
      {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
      {children}
    </div>
  )
}
