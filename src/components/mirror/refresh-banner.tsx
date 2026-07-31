"use client";

import { Button } from "@/components/ui/button";
import type { MirrorRefresh } from "@/hooks/use-mirror-refresh";

/**
 * The user-controlled refresh, in one strip: a button when new conversations
 * are waiting to be woven in, a processing note while the digest runs, and
 * nothing at all when memory is already caught up with the tape.
 */
export function RefreshBanner({ refresh }: { refresh: MirrorRefresh }) {
  if (refresh.running) {
    return (
      <div className="flex items-center gap-3 rounded-lg border border-neutral-800 bg-neutral-900/60 px-4 py-3">
        <span className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-amber-400" />
        <p className="text-sm text-neutral-300">
          I&apos;m processing your latest chats with Kairos, check back here in a bit for an
          updated view…
        </p>
      </div>
    );
  }

  if (!refresh.available) {
    return null;
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-4 rounded-lg border border-neutral-800 bg-neutral-900/60 px-4 py-3">
        <p className="text-sm text-neutral-300">
          You&apos;ve talked since the last refresh — the Mirror can catch up.
        </p>
        <Button variant="outline" onClick={() => void refresh.start()}>
          Refresh the Mirror
        </Button>
      </div>
      {refresh.error ? <p className="text-xs text-rose-300">{refresh.error}</p> : null}
    </div>
  );
}
