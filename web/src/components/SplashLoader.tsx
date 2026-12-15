import { LogoMark } from "./LogoMark";

interface SplashLoaderProps {
  visible: boolean;
  isExiting: boolean;
}

export function SplashLoader({ visible, isExiting }: SplashLoaderProps) {
  if (!visible) {
    return null;
  }

  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Loading LikelyGold"
      className={`fixed inset-0 z-50 flex flex-col items-center justify-center bg-stone-50 px-6 transition-all duration-500 ease-out dark:bg-[#07090D] ${
        isExiting ? "pointer-events-none scale-[1.02] opacity-0" : "opacity-100"
      }`}
    >
      {/* Subtle radial bullion glow */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute h-72 w-72 rounded-full bg-amber-400/15 blur-3xl dark:bg-[#E5B84B]/12"
      />

      <div className="relative flex flex-col items-center text-center">
        <LogoMark size="lg" shimmer />

        <h1 className="mt-5 text-xl font-bold tracking-tight text-stone-900 dark:text-zinc-100 sm:text-2xl">
          Likely<span className="text-amber-600 dark:text-[#E5B84B]">Gold</span>
        </h1>
        <p className="mt-1 text-xs font-medium tracking-wide text-stone-500 dark:text-zinc-400">
          Syncing live Indian gold parity &amp; range outlook
        </p>

        {/* Precision sweep progress bar */}
        <div className="mt-6 h-1 w-48 overflow-hidden rounded-full bg-stone-200 dark:bg-white/10">
          <div className="animate-splash-progress h-full w-full rounded-full bg-gradient-to-r from-amber-500 via-amber-400 to-amber-300 dark:from-[#C89328] dark:via-[#E5B84B] dark:to-[#F7DA88]" />
        </div>
      </div>
    </div>
  );
}
