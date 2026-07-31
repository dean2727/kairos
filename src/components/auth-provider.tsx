"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

import type { AuthUser } from "@/lib/generated/AuthUser";
import {
  clearAccessToken,
  fetchMe,
  readAccessToken,
  signInWithGoogle,
  storeAccessToken,
} from "@/lib/auth";
import { ApiError, setUnauthorizedHandler } from "@/lib/http";

/**
 * `restoring` covers the first paint, while the stored token is still being
 * checked — rendering the sign-in screen during it would flash at every reload.
 */
export type AuthStatus = "restoring" | "signed-in" | "signed-out";

export interface Auth {
  status: AuthStatus;
  user: AuthUser | null;
  /** The bearer token for API calls, or null when signed out. */
  token: string | null;
  error: string | null;
  /** Hand over a Google ID token to exchange for a Kairos session. */
  signIn: (googleCredential: string) => Promise<void>;
  signOut: () => void;
}

const AuthContext = createContext<Auth | null>(null);

function message(cause: unknown): string {
  return cause instanceof ApiError ? cause.message : "Could not sign you in.";
}

/** Owns the session token and the signed-in account for the whole app. */
export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>("restoring");
  const [user, setUser] = useState<AuthUser | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const signOut = useCallback(() => {
    clearAccessToken();
    setToken(null);
    setUser(null);
    setStatus("signed-out");
    // Without this, the button keeps auto-selecting the last account and
    // signing the user straight back in.
    window.google?.accounts.id.disableAutoSelect();
  }, []);

  // A 401 from anywhere in the app means the token died; treat it as sign-out.
  useEffect(() => {
    setUnauthorizedHandler(signOut);
    return () => setUnauthorizedHandler(null);
  }, [signOut]);

  useEffect(() => {
    const stored = readAccessToken();
    if (!stored) {
      setStatus("signed-out");
      return;
    }
    let cancelled = false;
    fetchMe(stored)
      .then((account) => {
        if (cancelled) return;
        setToken(stored);
        setUser(account);
        setStatus("signed-in");
      })
      .catch(() => {
        if (cancelled) return;
        clearAccessToken();
        setStatus("signed-out");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const signIn = useCallback(async (googleCredential: string) => {
    setError(null);
    try {
      const session = await signInWithGoogle(googleCredential);
      storeAccessToken(session.access_token);
      setToken(session.access_token);
      setUser(session.user);
      setStatus("signed-in");
    } catch (cause) {
      setError(message(cause));
      setStatus("signed-out");
    }
  }, []);

  const value = useMemo<Auth>(
    () => ({ status, user, token, error, signIn, signOut }),
    [status, user, token, error, signIn, signOut],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

/**
 * Read the session.
 *
 * @throws Error when called outside AuthProvider (a wiring mistake).
 */
export function useAuth(): Auth {
  const context = useContext(AuthContext);
  if (context === null) throw new Error("useAuth must be used inside AuthProvider");
  return context;
}
