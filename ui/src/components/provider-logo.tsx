import { IconBrandOpenai } from "@tabler/icons-react"

export function ProviderLogo({ provider }: { provider: string }) {
  if (provider === "codex_cli") return <IconBrandOpenai className="size-4 shrink-0" aria-hidden />
  if (provider === "agy_cli") {
    return (
      <svg viewBox="0 0 24 24" fill="currentColor" className="size-4 shrink-0 text-primary" aria-hidden>
        <path d="M12 2C12.5 7.5 16.5 11.5 22 12C16.5 12.5 12.5 16.5 12 22C11.5 16.5 7.5 12.5 2 12C7.5 11.5 11.5 7.5 12 2Z" />
      </svg>
    )
  }
  if (provider === "dsh_cli") {
    return (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="size-4 shrink-0" aria-hidden>
        <circle cx="12" cy="12" r="8" />
        <path d="M8 12h8M12 8v8" />
      </svg>
    )
  }
  return null
}
