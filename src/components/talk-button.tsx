"use client";

import { Mic, MicOff } from "lucide-react";

import { cn } from "@/lib/utils";

interface TalkButtonProps {
  enabled: boolean;
  muted: boolean;
  onToggle: () => void | Promise<void>;
}

/**
 * Persistent transport-level microphone mute for a hands-free conversation.
 */
export function TalkButton({ enabled, muted, onToggle }: TalkButtonProps) {
  const Icon = muted ? MicOff : Mic;
  return (
    <button
      type="button"
      disabled={!enabled}
      aria-pressed={muted}
      aria-label={muted ? "Unmute microphone" : "Mute microphone"}
      onClick={() => void onToggle()}
      onContextMenu={(event) => event.preventDefault()}
      className={cn(
        "flex h-16 w-16 select-none items-center justify-center rounded-full border transition-all",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2",
        "focus-visible:ring-offset-background focus-visible:ring-ring",
        enabled
          ? "border-white/20 bg-white/10 text-white hover:bg-white/20"
          : "cursor-not-allowed border-white/5 bg-white/5 text-white/30",
        muted && "scale-95 border-rose-300/60 bg-rose-400/20 text-rose-100",
      )}
    >
      <Icon className="h-6 w-6" />
    </button>
  );
}
