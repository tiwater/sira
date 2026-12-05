export function SiraLogo({ className = "size-6" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <path
        d="M16 2.4L27.78 9.2L23.45 11.7L16 7.4L8.81 11.55V16.4L4.31 13.8V9.2L16 2.4Z"
        fill="var(--primary)"
      />
      <g transform="rotate(180 16 16)">
        <path
          d="M16 2.4L27.78 9.2L23.45 11.7L16 7.4L8.81 11.55V16.4L4.31 13.8V9.2L16 2.4Z"
          fill="var(--primary)"
          fillOpacity="0.74"
        />
      </g>
      <polygon
        points="16,12.1 19.38,14.05 19.38,17.95 16,19.9 12.62,17.95 12.62,14.05"
        fill="var(--primary)"
      />
    </svg>
  )
}
