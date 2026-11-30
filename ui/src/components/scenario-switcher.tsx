import { ItemSwitcher } from "./item-switcher"
import type { ScenarioDefinition } from "../lib/api"
export function ScenarioSwitcher({ scenarios, selected, label, disabled, onChange }: {
  scenarios: ScenarioDefinition[]
  selected?: string
  label: string
  disabled: boolean
  onChange: (id: string) => void
}) {
  return <ItemSwitcher label="Scenario" caption={label} value={selected} disabled={disabled}
    className="h-7 min-w-44 flex-1" searchLabel="Search scenarios" emptyLabel="No matching scenarios."
    options={scenarios.map(item => ({ value: item.id, label: item.name.replaceAll("->", "→") }))}
    onValueChange={onChange} />
}
