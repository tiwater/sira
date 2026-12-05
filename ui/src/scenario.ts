import type { Evolution } from "./lib/api"
import { useStoredState } from "./lib/storage"

export function useScenario(evo?: Evolution) {
  const [selectedId, selectTask] = useStoredState("sira.train.scenario", "", (v) => (typeof v === "string" ? v : undefined))
  const active = Boolean(evo && (evo.busy || evo.phase !== "idle"))
  const selected =
    evo?.scenarios?.find((item) => item.id === selectedId) ??
    evo?.scenarios?.find((item) => item.id === evo.task_id) ??
    evo?.scenarios?.[0]
  return {
    selectedId,
    selectTask,
    active,
    selected,
    task: active ? evo?.task_id ?? "" : selected?.task_id ?? "",
    instruction: active ? evo?.task_instruction ?? "" : selected?.instruction ?? "",
    rounds: active ? evo?.explore_rounds ?? 2 : selected?.rounds ?? 2,
    reset: () => selectTask(""),
  }
}
