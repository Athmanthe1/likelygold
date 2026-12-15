import { useCallback, useEffect, useState } from "react";

export type ThemeMode = "dark" | "light";

const STORAGE_KEY = "india-gold-theme";

function getInitialTheme(): ThemeMode {
  if (typeof window === "undefined") {
    return "dark";
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "light" || saved === "dark") {
      return saved;
    }
  } catch {
    // Ignore storage errors
  }
  return "dark";
}

function applyThemeClass(mode: ThemeMode): void {
  if (typeof document === "undefined") {
    return;
  }
  const root = document.documentElement;
  if (mode === "dark") {
    root.classList.add("dark");
  } else {
    root.classList.remove("dark");
  }
}

export function useTheme() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);

  useEffect(() => {
    applyThemeClass(theme);
    try {
      window.localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  const toggleTheme = useCallback(
    (origin?: { clientX: number; clientY: number }) => {
      const next: ThemeMode = theme === "dark" ? "light" : "dark";
      const root = document.documentElement;

      if (origin && typeof window !== "undefined") {
        const maxX = Math.max(origin.clientX, window.innerWidth - origin.clientX);
        const maxY = Math.max(origin.clientY, window.innerHeight - origin.clientY);
        const radius = Math.hypot(maxX, maxY);
        root.style.setProperty("--theme-x", `${origin.clientX}px`);
        root.style.setProperty("--theme-y", `${origin.clientY}px`);
        root.style.setProperty("--theme-r", `${Math.ceil(radius)}px`);
      }

      const startVT = (
        document as Document & {
          startViewTransition?: (cb: () => void) => { finished: Promise<void> };
        }
      ).startViewTransition;

      if (
        typeof startVT === "function" &&
        !window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ) {
        startVT.call(document, () => {
          applyThemeClass(next);
          setTheme(next);
        });
      } else {
        setTheme(next);
      }
    },
    [theme]
  );

  return { theme, toggleTheme };
}
