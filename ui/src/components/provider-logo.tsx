import { IconBrandOpenai } from "@tabler/icons-react"
const gemini = new URL("../assets/providers/gemini.svg", import.meta.url).href
const deepseek = new URL("../assets/providers/deepseek.svg", import.meta.url).href

export function ProviderLogo({ provider }: { provider: string }) {
  if (provider === "codex_cli") return <IconBrandOpenai className="size-4 shrink-0" aria-hidden />
  const src = provider === "agy_cli" ? gemini : provider === "dsh_cli" ? deepseek : undefined
  return src ? <img src={src} alt="" className="size-4 shrink-0" /> : null
}
