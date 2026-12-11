import { useLayoutEffect, useRef, useState } from "react"

const panes = {
  sidebar: { label: "Resize sidebar", controls: "workspace-navigation", variable: "--sidebar-width", unit: "px", initial: 188, min: 148, max: 300, step: 8 },
  context: { label: "Resize live context", controls: "live-context", variable: "--context-width", unit: "%", initial: 48, min: 32, max: 62, step: 2 },
} as const

export function PaneResizer({ pane }: { pane: keyof typeof panes }) {
  const config = panes[pane]
  const key = `sira.layout.${pane}`
  const handle = useRef<HTMLDivElement>(null)
  const drag = useRef<{ id: number; x: number; value: number; scale: number } | null>(null)
  const [value, setValue] = useState<number>(() => {
    try {
      const raw = localStorage.getItem(key)
      const saved = Number(raw)
      if (raw && Number.isFinite(saved) && saved >= config.min && saved <= config.max) return saved
    } catch {}
    return config.initial
  })
  useLayoutEffect(() => {
    handle.current?.closest<HTMLElement>('[data-slot="sidebar-wrapper"]')?.style.setProperty(config.variable, value + config.unit)
  }, [config, value])

  function resize(next: number, save: boolean) {
    const bounded = Math.min(config.max, Math.max(config.min, Math.round(next)))
    setValue(bounded)
    if (save) {
      try { localStorage.setItem(key, String(bounded)) } catch {}
    }
  }

  return <div ref={handle} role="separator" tabIndex={0} aria-orientation="vertical"
    aria-label={config.label} aria-controls={config.controls} aria-valuemin={config.min} aria-valuemax={config.max}
    aria-valuenow={value} aria-valuetext={value + config.unit} title={config.label + " · Double-click to reset"}
    className={`pane-resizer pane-resizer-${pane}`}
    onPointerDown={event => {
      if (event.button !== 0 || drag.current) return
      const node = event.currentTarget
      const scale = pane === "context" ? -100 / node.parentElement!.clientWidth : 1
      drag.current = { id: event.pointerId, x: event.clientX, value, scale }
      node.setPointerCapture(event.pointerId)
      node.dataset.dragging = "true"
      node.focus()
      event.preventDefault()
    }}
    onPointerMove={event => {
      const start = drag.current
      if (start?.id === event.pointerId) resize(start.value + (event.clientX - start.x) * start.scale, false)
    }}
    onPointerUp={event => {
      const start = drag.current
      if (start?.id !== event.pointerId) return
      resize(start.value + (event.clientX - start.x) * start.scale, true)
      drag.current = null
      delete event.currentTarget.dataset.dragging
    }}
    onLostPointerCapture={event => {
      if (drag.current?.id === event.pointerId) {
        resize(drag.current.value, false)
        drag.current = null
        delete event.currentTarget.dataset.dragging
      }
    }}
    onDoubleClick={() => resize(config.initial, true)}
    onKeyDown={event => {
      const step = pane === "context" ? -config.step : config.step
      const next = { ArrowLeft: value - step, ArrowRight: value + step, Home: config.min, End: config.max, Enter: config.initial }
      if (!Object.hasOwn(next, event.key)) return
      event.preventDefault()
      resize(next[event.key as keyof typeof next], true)
    }}
  />
}
