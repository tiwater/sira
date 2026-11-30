import type { SVGProps } from "react"

export function RobotArmIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor"
      strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M3 21h12M6 20l1.5-5m4 0L13 20M8 10.8l5-6m3 1.5 3 3" />
      <circle cx="9" cy="13" r="2.5" />
      <circle cx="14.5" cy="4.5" r="2" />
      <path d="m19 9 2.5.5.5 3-2 1m-1-4.5-1.5 2 1 2.5" />
    </svg>
  )
}
