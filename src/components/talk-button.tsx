"use client";

import { Mic } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { cn } from "@/lib/utils";

interface TalkButtonProps {
  enabled: boolean;
  onStart: () => void | Promise<void>;
  onEnd: () => void | Promise<void>;
}

/**
 * Toggle to talk: pointer or spacebar, press to open the mic, press again to
 * close it. Explicit turn boundaries without requiring a held gesture.
 */
export function TalkButton({ enabled, onStart, onEnd }: TalkButtonProps) {
  const [open, setOpen] = useState(false);
  const openRef = useRef(false);
  const togglingRef = useRef(false);

  const closeMic = useCallback(() => {
    if (!openRef.current) return;
    openRef.current = false;
    setOpen(false);
    void onEnd();
  }, [onEnd]);

  const toggle = useCallback(() => {
    if (!enabled || togglingRef.current) return;
    togglingRef.current = true;
    try {
      if (openRef.current) {
        openRef.current = false;
        setOpen(false);
        void onEnd();
      } else {
        openRef.current = true;
        setOpen(true);
        void onStart();
      }
    } finally {
      // Ignore a second click that arrives in the same frame as the first.
      queueMicrotask(() => {
        togglingRef.current = false;
      });
    }
  }, [enabled, onEnd, onStart]);

  useEffect(() => {
    // Skip elements space already operates (buttons, links, inputs): letting
    // both the native activation and this handler fire would toggle twice.
    const spaceBelongsTo = (target: EventTarget | null): boolean =>
      target instanceof HTMLElement &&
      (target.isContentEditable ||
        ["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A"].includes(target.tagName));

    const down = (event: KeyboardEvent) => {
      if (event.code !== "Space" || event.repeat || spaceBelongsTo(event.target)) return;
      event.preventDefault();
      toggle();
    };

    window.addEventListener("keydown", down);
    return () => {
      window.removeEventListener("keydown", down);
    };
  }, [toggle]);

  // If the session drops the control (error / disconnect), close a live mic.
  useEffect(() => {
    if (!enabled) closeMic();
  }, [closeMic, enabled]);

  return (
    <button
      type="button"
      disabled={!enabled}
      aria-pressed={open}
      aria-label={open ? "Stop talking" : "Start talking"}
      onClick={toggle}
      onContextMenu={(event) => event.preventDefault()}
      className={cn(
        "flex h-16 w-16 select-none items-center justify-center rounded-full border transition-all",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2",
        "focus-visible:ring-offset-background focus-visible:ring-ring",
        enabled
          ? "border-white/20 bg-white/10 text-white hover:bg-white/20"
          : "cursor-not-allowed border-white/5 bg-white/5 text-white/30",
        open && "scale-95 border-emerald-300/60 bg-emerald-400/20 text-emerald-100",
      )}
    >
      <Mic className="h-6 w-6" />
    </button>
  );
}
