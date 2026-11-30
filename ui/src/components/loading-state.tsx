import { IconLoader2 } from "@tabler/icons-react"
import { Skeleton } from "./ui/skeleton"

export function LoadingState({ label, media = false, className }: {
  label: string
  media?: boolean
  className?: string
}) {
  return (
    <div role="status" className={className}>
      <span className="sr-only">{label}</span>
      {media ? (
        <IconLoader2 aria-hidden className="size-5 opacity-65 motion-safe:animate-spin" />
      ) : (
        <div aria-hidden className="flex w-full flex-col gap-2.5 py-2">
          <Skeleton className="h-2 w-1/3 rounded-sm motion-reduce:animate-none" />
          <Skeleton className="h-2 w-4/5 rounded-sm motion-reduce:animate-none" />
          <Skeleton className="h-2 w-3/5 rounded-sm motion-reduce:animate-none" />
        </div>
      )}
    </div>
  )
}
