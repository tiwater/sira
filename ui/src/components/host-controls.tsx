import { useState } from "react"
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
} from "./ui/alert-dialog"
import { Button } from "./ui/button"
import { Input } from "./ui/input"
import { ItemSwitcher } from "./item-switcher"
import { useWorkspace } from "../workspace"

export interface HostPrefill {
  action_type: string
  action_target: string
  platform: string
  evidence_source: string
}

export function HostControls({
  targets,
  active,
  prefill,
  customHostsEnabled,
}: {
  prefill?: HostPrefill
  targets: { id: string; label: string; evidence_source: string; enabled?: boolean }[]
  active: string
  customHostsEnabled: boolean
}) {
  const [selected, select] = useState(prefill?.action_type === "switch" ? prefill.action_target : "")
  const { command, pending, evo } = useWorkspace()
  const [url, setUrl] = useState(prefill?.action_type === "connect_http" ? prefill.action_target : "")
  const [label, setLabel] = useState(prefill?.action_type === "connect_http" ? prefill.platform : "")
  const [evidence, setEvidence] = useState(prefill?.action_type === "connect_http" ? prefill.evidence_source : "")
  const [error, setError] = useState("")
  const [confirm, setConfirm] = useState(false)

  function prepareHost(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    try {
      const address = new URL(url.trim())
      if (!["http:", "https:"].includes(address.protocol) || address.username || address.password || address.search || address.hash) {
        throw new Error()
      }
    } catch {
      setError("Enter a valid HTTP/HTTPS base URL.")
      return
    }
    setError("")
    setConfirm(true)
  }

  const target = targets.find((item) => item.id === selected)
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <ItemSwitcher value={selected || active} onValueChange={select}
          label="Host" className="h-7 min-w-60 max-w-xl flex-1 text-xs" placeholder="Choose host"
          options={targets.map(item => ({ value: item.id, label: `${item.label} · ${item.evidence_source}`, disabled: item.enabled === false }))}
        />
        <AlertDialog>
          <AlertDialogTrigger asChild>
            <Button size="xs" disabled={!target || selected === active || pending || evo?.busy}>
              Switch host
            </Button>
          </AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Switch active host?</AlertDialogTitle>
              <AlertDialogDescription>
                Switch to {target?.label} ({target?.evidence_source.replaceAll("_", " ")}).
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction
                disabled={!target || pending || evo?.busy}
                onClick={() => {
                  if (target) void command("embodiment/switch", { target_id: target.id })
                }}
              >
                Switch
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      </div>

      {customHostsEnabled ? (
        <form id="custom-host" className="space-y-2 border-t pt-3 max-w-xl" onSubmit={prepareHost}>
          <div className="grid gap-1.5 sm:grid-cols-2">
            <Input className="h-7 text-xs" type="url" required placeholder="Host base URL (http://...)" aria-label="Host base URL" value={url} onChange={(e) => setUrl(e.target.value)} />
            <Input className="h-7 text-xs" placeholder="Display label" aria-label="Display label" value={label} onChange={(e) => setLabel(e.target.value)} />
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <ItemSwitcher value={evidence} onValueChange={setEvidence}
              label="Evidence source" className="h-7 w-48 text-xs" placeholder="Evidence source"
              options={[{value: "physical_robot", label: "Physical robot"}, {value: "simulator", label: "Simulator"}, {value: "recorded_data", label: "Recorded data"}]}
            />
            <Button size="xs" type="submit" disabled={!url.trim() || !evidence || pending || evo?.busy}>
              Connect host
            </Button>
          </div>
          {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
        </form>
      ) : (
        <p id="custom-host" className="muted border-t pt-2">
          Custom host connections disabled.
        </p>
      )}

      <AlertDialog open={confirm} onOpenChange={setConfirm}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Connect active host?</AlertDialogTitle>
            <AlertDialogDescription>
              Check capabilities at {url.trim()} ({evidence.replaceAll("_", " ")}).
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              disabled={pending || evo?.busy}
              onClick={() => command("embodiment/switch", { host_url: url.trim(), label: label.trim(), evidence_source: evidence })}
            >
              Connect
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
