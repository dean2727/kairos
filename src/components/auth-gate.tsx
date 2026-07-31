"use client";

import { useAuth } from "@/components/auth-provider";
import { SignInScreen } from "@/components/sign-in-screen";

/**
 * Renders its children only for a signed-in user. Google is the only way in,
 * so every page sits behind this.
 */
export function AuthGate({ children }: { children: React.ReactNode }) {
  const { status } = useAuth();

  if (status === "restoring") {
    return (
      <main
        className="flex min-h-screen items-center justify-center bg-neutral-950 text-sm text-neutral-500"
        aria-live="polite"
      >
        Loading…
      </main>
    );
  }
  if (status === "signed-out") return <SignInScreen />;
  return <>{children}</>;
}
