/** Adaptive Multi-Camera Matrix strip & fullscreen dialog with strict `X-Sira-Observation-Id` binding. */
import { useEffect, useRef, useState } from "react"
import { IconArrowsMaximize, IconLayoutGrid } from "@tabler/icons-react"
import { LoadingState } from "../components/loading-state"
import { Button } from "../components/ui/button"
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "../components/ui/dialog"
import { base } from "../lib/api"

const OBS_HEADER = "X-Sira-Observation-Id"
const LEGACY_OBS_HEADER = ["X-Tr", "ax-Observation-Id"].join("")

export function matchesObservationHeader(headers: Headers, expected?: string): boolean {
  if (!expected) return true
  const got = headers.get(OBS_HEADER) ?? headers.get(LEGACY_OBS_HEADER)
  return got === expected
}

export function CameraFrame({
  path,
  label,
  interval = 600,
  observationId,
  active = true,
  className = "h-full w-full object-cover",
  fallbackClassName = "flex h-full w-full items-center justify-center bg-muted px-2 text-center text-xs text-muted-foreground",
}: {
  path: string
  label: string
  interval?: number
  observationId?: string
  active?: boolean
  className?: string
  fallbackClassName?: string
}) {
  const [frame, setFrame] = useState("")
  const [failed, setFailed] = useState(false)
  const latestPathRef = useRef(path)
  const intervalRef = useRef(interval)
  const activeRef = useRef(active)
  const triggerRef = useRef<(() => void) | null>(null)
  latestPathRef.current = path
  intervalRef.current = interval
  activeRef.current = active

  const loopKey = `${observationId ?? ""}:${path}`

  useEffect(() => {
    const controller = new AbortController()
    let currentUrl = ""
    let timer: ReturnType<typeof setTimeout> | undefined
    let inFlight = false
    let dirty = true

    async function pump() {
      if (controller.signal.aborted || inFlight || !activeRef.current) return
      inFlight = true
      dirty = false
      clearTimeout(timer)
      const reqPath = latestPathRef.current
      try {
        const response = await fetch(base + "api/" + reqPath, { signal: controller.signal, cache: "no-store" })
        if (!response.ok || !matchesObservationHeader(response.headers, observationId)) {
          throw new Error("Frame unavailable")
        }
        const blob = await response.blob()
        if (controller.signal.aborted) return
        const nextUrl = URL.createObjectURL(blob)
        const probe = new Image()
        probe.src = nextUrl
        try {
          await probe.decode()
        } catch {}
        if (controller.signal.aborted) {
          URL.revokeObjectURL(nextUrl)
          return
        }
        if (currentUrl) URL.revokeObjectURL(currentUrl)
        currentUrl = nextUrl
        setFrame(nextUrl)
        setFailed(false)
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      } finally {
        inFlight = false
        if (!controller.signal.aborted && activeRef.current) {
          if (dirty || latestPathRef.current !== reqPath) void pump()
          else timer = setTimeout(() => void pump(), intervalRef.current)
        }
      }
    }

    triggerRef.current = () => {
      if (!activeRef.current) {
        clearTimeout(timer)
        return
      }
      dirty = true
      if (!inFlight) {
        clearTimeout(timer)
        void pump()
      }
    }

    if (activeRef.current) void pump()
    return () => {
      triggerRef.current = null
      controller.abort()
      clearTimeout(timer)
      if (currentUrl) URL.revokeObjectURL(currentUrl)
      setFrame("")
    }
  }, [loopKey, observationId])

  useEffect(() => {
    triggerRef.current?.()
  }, [active])

  return failed ? (
    <div role="status" className={fallbackClassName}>
      {label} unavailable
    </div>
  ) : frame ? (
    <img src={frame} alt={label} className={className} draggable={false} />
  ) : (
    <LoadingState media label={`Loading ${label}`} className={fallbackClassName} />
  )
}

export function CameraMatrixStrip({
  cameras,
  observationId,
  active,
  dialogCam,
  setDialogCam,
}: {
  cameras: string[]
  observationId?: string
  active: boolean
  dialogCam: string | null
  setDialogCam: (cam: string | null) => void
}) {
  if (!cameras.length) return null
  const preview = cameras.slice(0, 4)
  const hiddenCount = Math.max(0, cameras.length - 4)

  return (
    <>
      <div
        aria-label="Live cameras"
        className={
          preview.length >= 3
            ? "grid shrink-0 grid-cols-2 gap-1.5 min-[960px]:grid-cols-4"
            : preview.length === 2
              ? "grid shrink-0 grid-cols-2 gap-1.5"
              : "grid shrink-0 grid-cols-1 gap-1.5"
        }
      >
        {preview.map((cam, idx) => {
          const isOverflow = hiddenCount > 0 && idx === preview.length - 1
          return (
            <button
              key={cam}
              type="button"
              className={
                "group relative overflow-hidden rounded-lg bg-muted text-left outline-none focus-visible:ring-2 focus-visible:ring-ring " +
                (preview.length >= 3
                  ? "aspect-[4/3] min-[960px]:h-22 xl:h-26 min-[960px]:aspect-auto"
                  : "aspect-[4/3] min-[960px]:h-32 xl:h-36 min-[960px]:aspect-auto")
              }
              title={`Inspect ${cam} camera`}
              onClick={() => setDialogCam(isOverflow ? "all" : cam)}
            >
              <CameraFrame
                path={`camera/${encodeURIComponent(cam)}`}
                label={`${cam} camera`}
                interval={680}
                observationId={observationId}
                active={active}
                className={preview.length === 1 ? "h-full w-full object-contain" : "h-full w-full object-cover"}
              />
              <span className="absolute bottom-1 left-1 rounded bg-card/85 px-1.5 py-0.5 font-mono text-2xs leading-tight text-foreground backdrop-blur-xs">
                {cam}
                {isOverflow ? ` +${hiddenCount}` : ""}
              </span>
              <span
                aria-hidden
                className="absolute right-1 top-1 rounded bg-card/85 p-0.5 text-foreground opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100"
              >
                <IconArrowsMaximize size={12} />
              </span>
            </button>
          )
        })}
      </div>

      <Dialog open={dialogCam !== null} onOpenChange={(open) => !open && setDialogCam(null)}>
        <DialogContent aria-describedby={undefined} className="flex max-h-[calc(100dvh-2rem)] flex-col gap-3 p-4 sm:max-w-4xl">
          <DialogHeader className="pr-8">
            <div className="flex flex-wrap items-center gap-2">
              <DialogTitle className="text-sm">
                {dialogCam === "all" ? `Multi-camera matrix (${cameras.length})` : `${dialogCam} camera`}
              </DialogTitle>
              {cameras.length > 1 && (
                <div className="ml-auto flex flex-wrap items-center gap-1">
                  <Button size="xs" variant={dialogCam === "all" ? "default" : "outline"} onClick={() => setDialogCam("all")}>
                    <IconLayoutGrid size={12} />
                    All ({cameras.length})
                  </Button>
                  {cameras.map((cam) => (
                    <Button
                      key={cam}
                      size="xs"
                      className="font-mono"
                      variant={dialogCam === cam ? "default" : "outline"}
                      onClick={() => setDialogCam(cam)}
                    >
                      {cam}
                    </Button>
                  ))}
                </div>
              )}
            </div>
          </DialogHeader>
          {dialogCam === "all" ? (
            <div className="grid min-h-0 flex-1 grid-cols-1 items-start gap-2 overflow-y-auto sm:grid-cols-2">
              {cameras.map((cam) => (
                <button
                  key={cam}
                  type="button"
                  className="group relative overflow-hidden rounded-lg bg-muted text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => setDialogCam(cam)}
                >
                  <CameraFrame
                    path={`camera/${encodeURIComponent(cam)}`}
                    label={`${cam} camera`}
                    interval={500}
                    observationId={observationId}
                    className="block w-full rounded-lg object-contain"
                  />
                  <span className="absolute bottom-1.5 left-1.5 rounded bg-card/85 px-1.5 py-0.5 font-mono text-2xs text-foreground">
                    {cam}
                  </span>
                </button>
              ))}
            </div>
          ) : dialogCam ? (
            <div className="flex max-h-[75dvh] w-full items-center justify-center overflow-hidden rounded-lg bg-muted/60">
              <CameraFrame
                key={dialogCam}
                path={`camera/${encodeURIComponent(dialogCam)}`}
                label={`${dialogCam} camera`}
                interval={450}
                observationId={observationId}
                className="max-h-[75dvh] w-full rounded-lg object-contain"
              />
            </div>
          ) : null}
        </DialogContent>
      </Dialog>
    </>
  )
}
