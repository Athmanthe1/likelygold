import { useEffect, useRef, useState } from "react";

/**
 * Smoothly tweens numeric values (e.g., rupee price or probability %) on change.
 */
export function useAnimatedNumber(target: number, durationMs = 420): number {
  const [display, setDisplay] = useState<number>(target);
  const currentRef = useRef<number>(target);

  useEffect(() => {
    if (!Number.isFinite(target)) {
      return;
    }

    const startValue = currentRef.current;
    if (Math.abs(target - startValue) < 0.01) {
      currentRef.current = target;
      setDisplay(target);
      return;
    }

    if (
      typeof window === "undefined" ||
      typeof window.requestAnimationFrame !== "function" ||
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
    ) {
      currentRef.current = target;
      setDisplay(target);
      return;
    }

    let frameId = 0;
    let startTime: number | null = null;

    const step = (ts: number) => {
      if (startTime === null) {
        startTime = ts;
      }
      const elapsed = Math.max(0, ts - startTime);
      const t = Math.min(1, elapsed / durationMs);
      // Cubic ease-out
      const eased = 1 - Math.pow(1 - t, 3);
      const next = startValue + (target - startValue) * eased;
      currentRef.current = next;
      setDisplay(next);

      if (t < 1) {
        frameId = window.requestAnimationFrame(step);
      } else {
        currentRef.current = target;
        setDisplay(target);
      }
    };

    frameId = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(frameId);
  }, [target, durationMs]);

  return display;
}
