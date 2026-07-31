"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { useAuth } from "@/components/auth-provider";

const GOOGLE_CLIENT_ID = process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID ?? "";

/** How often to look for the Google script before giving up. */
const POLL_MS = 100;
const POLL_LIMIT = 100;

/**
 * The gate: Google is the only way in, so this is what an unauthenticated
 * visitor sees instead of the app.
 *
 * The button is rendered by Google rather than styled here — their branding
 * terms require their own button, and it is what carries the ID token back.
 */
export function SignInScreen() {
  const { signIn, error } = useAuth();
  const buttonRef = useRef<HTMLDivElement | null>(null);
  const [scriptFailed, setScriptFailed] = useState(false);

  const handleCredential = useCallback(
    (response: google.accounts.id.CredentialResponse) => {
      void signIn(response.credential);
    },
    [signIn],
  );

  useEffect(() => {
    if (!GOOGLE_CLIENT_ID) return;
    let attempts = 0;
    let timer: ReturnType<typeof setInterval> | null = null;

    const render = (): boolean => {
      const target = buttonRef.current;
      if (!window.google || !target) return false;
      window.google.accounts.id.initialize({
        client_id: GOOGLE_CLIENT_ID,
        callback: handleCredential,
      });
      window.google.accounts.id.renderButton(target, {
        type: "standard",
        theme: "filled_black",
        size: "large",
        shape: "pill",
        text: "continue_with",
      });
      return true;
    };

    if (!render()) {
      timer = setInterval(() => {
        attempts += 1;
        if (render() || attempts >= POLL_LIMIT) {
          if (attempts >= POLL_LIMIT) setScriptFailed(true);
          if (timer) clearInterval(timer);
        }
      }, POLL_MS);
    }
    return () => {
      if (timer) clearInterval(timer);
    };
  }, [handleCredential]);

  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-8 bg-neutral-950 px-6 text-neutral-100">
      <header className="max-w-sm text-center">
        <h1 className="font-heading text-2xl tracking-tight">Kairos</h1>
        <p className="mt-2 text-sm text-neutral-400">
          A spoken companion that sharpens your judgment instead of replacing it.
          Sign in to pick up where you left off.
        </p>
      </header>

      <div className="flex min-h-[44px] flex-col items-center gap-3">
        <div ref={buttonRef} />
        {!GOOGLE_CLIENT_ID ? (
          <p className="max-w-sm text-center text-xs text-amber-300">
            NEXT_PUBLIC_GOOGLE_CLIENT_ID is not set, so sign-in cannot load.
          </p>
        ) : null}
        {scriptFailed ? (
          <p className="max-w-sm text-center text-xs text-amber-300">
            Google sign-in could not load. Check your connection or any content blocker.
          </p>
        ) : null}
        {error ? <p className="max-w-sm text-center text-xs text-rose-300">{error}</p> : null}
      </div>
    </main>
  );
}
