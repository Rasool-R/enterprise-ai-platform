import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";

import {
  apiClient,
  clearStoredSession,
  loadStoredSession,
  registerSessionListener,
  saveStoredSession,
  toStoredSession,
  type StoredSession,
} from "../api/client";
import type { LoginRequest, RegisterRequest } from "../types/api";

interface AuthContextValue {
  session: StoredSession | null;
  login: (payload: LoginRequest) => Promise<void>;
  register: (payload: RegisterRequest) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<StoredSession | null>(() => loadStoredSession());

  useEffect(() => {
    registerSessionListener((updated) => setSession(updated));
    return () => registerSessionListener(null);
  }, []);

  const login = useCallback(async (payload: LoginRequest) => {
    const auth = await apiClient.login(payload);
    const stored = toStoredSession(auth);
    saveStoredSession(stored);
    setSession(stored);
  }, []);

  const register = useCallback(async (payload: RegisterRequest) => {
    const auth = await apiClient.register(payload);
    const stored = toStoredSession(auth);
    saveStoredSession(stored);
    setSession(stored);
  }, []);

  const logout = useCallback(() => {
    clearStoredSession();
    setSession(null);
  }, []);

  return (
    <AuthContext.Provider value={{ session, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within AuthProvider.");
  }
  return ctx;
}
