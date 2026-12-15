import { useId } from "react";

interface LogoMarkProps {
  size?: "sm" | "lg";
  shimmer?: boolean;
}

/**
 * LikelyGold geometric emblem: an anchor dot branching into a glowing gold range cone.
 */
export function LogoMark({ size = "sm", shimmer = false }: LogoMarkProps) {
  const uid = useId().replace(/:/g, "");
  const dim = size === "lg" ? "h-16 w-16 rounded-2xl" : "h-9 w-9 rounded-xl";

  return (
    <span
      aria-hidden="true"
      className={`relative flex shrink-0 items-center justify-center overflow-hidden border border-amber-500/45 bg-gradient-to-br from-stone-900 via-stone-950 to-amber-950 shadow-sm dark:border-[#E5B84B]/45 dark:from-[#151C28] dark:via-[#0D121A] dark:to-[#1F1809] ${dim}`}
    >
      <svg
        viewBox="0 0 40 40"
        className={size === "lg" ? "h-11 w-11" : "h-6 w-6"}
        fill="none"
      >
        <defs>
          <linearGradient id={`lgCone-${uid}`} x1="6" y1="20" x2="34" y2="20" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#F5D076" stopOpacity="0.55" />
            <stop offset="100%" stopColor="#E5B84B" stopOpacity="0.16" />
          </linearGradient>
          <linearGradient id={`lgLine-${uid}`} x1="6" y1="26" x2="34" y2="12" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#FDE68A" />
            <stop offset="100%" stopColor="#E5B84B" />
          </linearGradient>
        </defs>

        {/* Outer uncertainty cone */}
        <path
          d="M8 24 L33 9 L33 30 Z"
          fill={`url(#lgCone-${uid})`}
        />
        {/* Upper and lower range guide hairlines */}
        <path
          d="M8 24 L33 9 M8 24 L33 30"
          stroke="#E5B84B"
          strokeOpacity="0.55"
          strokeWidth="1.2"
          strokeLinecap="round"
        />
        {/* Central likely trajectory */}
        <path
          d="M8 24 Q19 20 33 17"
          stroke={`url(#lgLine-${uid})`}
          strokeWidth="2.4"
          strokeLinecap="round"
        />
        {/* Live parity anchor node */}
        <circle cx="8" cy="24" r="3" fill="#FDE68A" />
        {/* End median node */}
        <circle cx="33" cy="17" r="2.2" fill="#E5B84B" />
      </svg>

      {shimmer && (
        <span className="animate-bullion-shimmer absolute inset-y-0 w-10 -skew-x-12 bg-amber-200/30 blur-[2px]" />
      )}
    </span>
  );
}
