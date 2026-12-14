"use client";

import { Mic, MicOff } from "lucide-react";
import { useCallback } from "react";

import { useSpaceKey } from "@/hooks/use-space-key";
import { cn } from "@/lib/utils";

interface MuteButtonProps {
  muted: boolean;
  onToggle: () => void | Promise<void>;
}

/**
 * Mute for a hands-free conversation: pointer or spacebar. Muted, the mic is
 * off in the browser, so nothing reaches Kairos until it is pressed again.
 */
export function MuteButton({ muted, onToggle }: MuteButtonProps) {
  const toggle = useCallback(() => {
    void onToggle();
  }, [onToggle]);
  useSpaceKey(toggle);

  return (
    <button
      type="button"
      aria-pressed={muted}
      aria-label={muted ? "Unmute" : "Mute"}
      onClick={toggle}
      onContextMenu={(event) => event.preventDefault()}
      className={cn(
        "flex h-16 w-16 select-none items-center justify-center rounded-full border transition-all",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2",
        "focus-visible:ring-offset-background focus-visible:ring-ring",
        muted
          ? "border-rose-300/60 bg-rose-400/20 text-rose-100 hover:bg-rose-400/30"
          : "border-emerald-300/60 bg-emerald-400/20 text-emerald-100 hover:bg-emerald-400/30",
      )}
    >
      {muted ? <MicOff className="h-6 w-6" /> : <Mic className="h-6 w-6" />}
    </button>
  );
}
