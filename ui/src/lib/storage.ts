import { type Dispatch, type SetStateAction, useCallback, useState } from "react"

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
