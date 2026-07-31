"use client";

import { useAuth } from "@/components/auth-provider";
import { Button } from "@/components/ui/button";

/** Who you are signed in as, and the way out. */
export function AccountMenu() {
  const { user, signOut } = useAuth();
  if (!user) return null;

  return (
    <div className="fixed right-4 top-4 flex items-center gap-3 text-xs text-neutral-500">
      <span className="max-w-[14rem] truncate" title={user.email ?? undefined}>
        {user.display_name ?? user.email}
      </span>
      <Button
        variant="ghost"
        size="sm"
        className="h-auto px-2 py-1 text-xs text-neutral-500 hover:text-neutral-100"
        onClick={signOut}
      >
        Sign out
      </Button>
    </div>
  );
}
