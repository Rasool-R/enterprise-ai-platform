import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

export type TextDirection = "ltr" | "rtl";

interface DirectionContextValue {
  direction: TextDirection;
  toggleDirection: () => void;
  setDirection: (dir: TextDirection) => void;
}

const DIRECTION_STORAGE_KEY = "enterprise_ai_dir_v1";

const DirectionContext = createContext<DirectionContextValue | undefined>(undefined);

export function DirectionProvider({ children }: { children: ReactNode }) {
  const [direction, setDirectionState] = useState<TextDirection>(() => {
    const stored = window.localStorage.getItem(DIRECTION_STORAGE_KEY);
    return stored === "rtl" ? "rtl" : "ltr";
  });

  useEffect(() => {
    document.documentElement.dir = direction;
    document.documentElement.lang = direction === "rtl" ? "fa" : "en";
    window.localStorage.setItem(DIRECTION_STORAGE_KEY, direction);
  }, [direction]);

  const setDirection = (dir: TextDirection) => setDirectionState(dir);
  const toggleDirection = () => setDirectionState((prev) => (prev === "ltr" ? "rtl" : "ltr"));

  return (
    <DirectionContext.Provider value={{ direction, toggleDirection, setDirection }}>
      {children}
    </DirectionContext.Provider>
  );
}

export function useDirection(): DirectionContextValue {
  const ctx = useContext(DirectionContext);
  if (!ctx) {
    throw new Error("useDirection must be used within DirectionProvider.");
  }
  return ctx;
}
