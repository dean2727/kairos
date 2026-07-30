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
 * Hold to talk: pointer or spacebar, press and release, no toggling.
 *
 * A held button is an explicit turn boundary, which is the point — the agent
 * never has to guess whether a pause meant "still thinking" or "your turn".
 */
export function TalkButton({ enabled, onStart, onEnd }: TalkButtonProps) {
  const [held, setHeld] = useState(false);
  const heldRef = useRef(false);

  const press = useCallback(() => {
    if (!enabled || heldRef.current) return;
    heldRef.current = true;
    setHeld(true);
    void onStart();
  }, [enabled, onStart]);

  const release = useCallback(() => {
    if (!heldRef.current) return;
    heldRef.current = false;
    setHeld(false);
    void onEnd();
  }, [onEnd]);

  useEffect(() => {
    const isTyping = (target: EventTarget | null): boolean =>
      target instanceof HTMLElement &&
      (target.isContentEditable || ["INPUT", "TEXTAREA"].includes(target.tagName));

    const down = (event: KeyboardEvent) => {
      if (event.code !== "Space" || event.repeat || isTyping(event.target)) return;
      event.preventDefault();
      press();
    };
    const up = (event: KeyboardEvent) => {
      if (event.code !== "Space") return;
      event.preventDefault();
      release();
    };
    // A tab-away mid-turn should end the turn, not leave the mic open.
    const blur = () => release();

    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, [press, release]);

  useEffect(() => {
    if (!enabled) release();
  }, [enabled, release]);

  return (
    <button
      type="button"
      disabled={!enabled}
      aria-pressed={held}
      aria-label="Hold to talk"
      onPointerDown={press}
      onPointerUp={release}
      onPointerCancel={release}
      onPointerLeave={release}
      onContextMenu={(event) => event.preventDefault()}
      className={cn(
        "flex h-16 w-16 select-none items-center justify-center rounded-full border transition-all",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2",
        "focus-visible:ring-offset-background focus-visible:ring-ring",
        enabled
          ? "border-white/20 bg-white/10 text-white hover:bg-white/20"
          : "cursor-not-allowed border-white/5 bg-white/5 text-white/30",
        held && "scale-95 border-emerald-300/60 bg-emerald-400/20 text-emerald-100",
      )}
    >
      <Mic className="h-6 w-6" />
    </button>
  );
}
