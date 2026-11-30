export function TraxLogo({ className = "size-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="32" height="32" rx="7" fill="var(--primary)" />
      <path d="M6 7.5H11.75V12H7.75L6 7.5Z" fill="var(--primary-foreground)" fillOpacity="0.58" />
      <path d="M13.5 7.5H26L24.25 12H18.5V23.25L13.5 25.5V7.5Z" fill="var(--primary-foreground)" />
    </svg>
  )
}
