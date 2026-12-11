import { type Dispatch, type SetStateAction, useCallback, useState } from "react"

/** One-time purge of retired legacy storage keys so only `sira.*` namespaces persist. */
export function purgeLegacyStorageKeys(): void {
  const legacyPrefix = ["tr", "ax."].join("")
  for (const store of [globalThis.localStorage, globalThis.sessionStorage]) {
    if (!store) continue
    try {
      const toRemove: string[] = []
      for (let i = 0; i < store.length; i++) {
        const k = store.key(i)
        if (k && k.startsWith(legacyPrefix)) toRemove.push(k)
      }
      for (const k of toRemove) store.removeItem(k)
    } catch {}
  }
}

export function readStoredValue<T>(key: string, fallback: T, validate?: (raw: unknown) => T | undefined): T {
  try {
    const raw = localStorage.getItem(key)
    if (raw === null) return fallback
    const parsed: unknown = JSON.parse(raw)
    if (validate) {
      const checked = validate(parsed)
      return checked !== undefined ? checked : fallback
    }
    return parsed as T
  } catch {
    return fallback
  }
}

export function writeStoredValue<T>(key: string, value: T | undefined): void {
  try {
    if (value === undefined || value === "") {
      localStorage.removeItem(key)
    } else {
      localStorage.setItem(key, JSON.stringify(value))
    }
  } catch {}
}

export function useStoredState<T>(
  key: string,
  fallback: T,
  validate?: (raw: unknown) => T | undefined
): [T, Dispatch<SetStateAction<T>>] {
  const [state, setState] = useState<T>(() => readStoredValue(key, fallback, validate))

  const update: Dispatch<SetStateAction<T>> = useCallback(
    (action) => {
      setState((prev) => {
        const next = typeof action === "function" ? (action as (p: T) => T)(prev) : action
        writeStoredValue(key, next)
        return next
      })
    },
    [key]
  )

  return [state, update]
}
