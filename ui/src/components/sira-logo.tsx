export function SiraLogo({ className = "size-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="32" height="32" rx="7" fill="var(--primary)" />
      <path d="M24 8H13a5 5 0 0 0 0 10h6a1 1 0 0 1 0 2H8v4h11a5 5 0 0 0 0-10h-6a1 1 0 0 1 0-2h11Z" fill="var(--primary-foreground)" />
    </svg>
  )
}
