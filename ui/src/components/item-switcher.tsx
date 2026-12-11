import { useEffect, useRef, useState, type ReactNode } from "react"
import { IconCheck, IconChevronDown } from "@tabler/icons-react"
import { Button } from "./ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "./ui/dropdown-menu"
import { Input } from "./ui/input"

interface Option { value: string; label: string; disabled?: boolean; icon?: ReactNode; description?: string }

export function ItemSwitcher({ label, value, options, onValueChange, disabled, className, placeholder,
  fitContent = true, caption: triggerCaption, searchLabel, emptyLabel = "No matches.", variant = "outline" }: {
  label: string; value?: string; options: Option[]; onValueChange: (value: string) => void
  fitContent?: boolean; caption?: string; disabled?: boolean; className?: string; placeholder?: string; searchLabel?: string; emptyLabel?: string
  variant?: "outline" | "ghost"
}) {
  const [open, setOpen] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const [query, setQuery] = useState("")
  useEffect(() => {
    if (!open) return
    const frame = requestAnimationFrame(() => input.current?.focus())
    return () => cancelAnimationFrame(frame)
  }, [open])
  const selected = options.find(item => item.value === value)
  const caption = triggerCaption ?? selected?.label ?? placeholder ?? label
  const search = searchLabel ?? (options.length > 6 ? `Search ${label.toLowerCase()}` : "")
  const matches = options.filter(item => [item.label, item.description].join(" ").toLowerCase().includes(query.trim().toLowerCase()))
  const ghost = variant === "ghost"
  return <DropdownMenu open={open && !disabled && !!options.length} onOpenChange={next => { setOpen(next); setQuery("") }}>
    <DropdownMenuTrigger asChild>
      <Button variant={variant} size="xs" disabled={disabled || !options.length} aria-label={`${label}: ${caption}`} aria-description={selected?.description}
        className={`justify-between overflow-hidden ${ghost ? "gap-1 font-normal" : ""} ${className ?? ""}`}>
        <span className={`flex min-w-0 items-center ${ghost ? "gap-1.5" : "gap-2"}`}>{selected?.icon}<span className="truncate">{caption}</span></span>
        <IconChevronDown size={ghost ? 12 : 13} className={ghost ? "shrink-0 opacity-60" : "shrink-0"} aria-hidden />
      </Button>
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start" collisionPadding={8} aria-label={label} className={fitContent
        ? "w-max min-w-(--radix-dropdown-menu-trigger-width) max-w-[min(38rem,var(--radix-dropdown-menu-content-available-width))]"
        : "w-(--radix-dropdown-menu-trigger-width)"}>
      {search && <Input ref={input} type="search" aria-label={search} placeholder={search + "…"} value={query}
        className="mb-1 h-8" onChange={event => setQuery(event.target.value)}
        onKeyDown={event => {
          if (event.key === "ArrowDown") {
            event.preventDefault()
            event.currentTarget.closest('[role="menu"]')?.querySelector<HTMLElement>('[role="menuitem"]:not([data-disabled])')?.focus()
          }
          if (event.key !== "Escape" && event.key !== "Tab") event.stopPropagation()
        }} />}
      {matches.map(item => <DropdownMenuItem key={item.value} disabled={disabled || item.disabled}
        aria-current={item.value === value || undefined} textValue={item.label} aria-description={item.description}
        className="justify-between gap-3 text-xs" onSelect={() => { setOpen(false); setQuery(""); onValueChange(item.value) }}>
        <span className="flex min-w-0 items-center gap-2">{item.icon}<span className="min-w-0 break-words">{item.label}</span></span>{item.value === value && <IconCheck size={14} className="shrink-0" aria-hidden />}
      </DropdownMenuItem>)}
      {!matches.length && <p className="muted p-2">{emptyLabel}</p>}
    </DropdownMenuContent>
  </DropdownMenu>
}
