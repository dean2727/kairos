"use client";

import { useEffect } from "react";

/**
 * Elements space already operates (buttons, links, inputs): letting both the
 * native activation and a page-wide handler fire would act twice.
 */
function spaceBelongsTo(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.isContentEditable ||
      ["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A"].includes(target.tagName))
  );
}

/** Run `onPress` when the spacebar is pressed anywhere it has no other job. */
export function useSpaceKey(onPress: () => void): void {
  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      if (event.code !== "Space" || event.repeat || spaceBelongsTo(event.target)) return;
      event.preventDefault();
      onPress();
    };
    window.addEventListener("keydown", down);
    return () => {
      window.removeEventListener("keydown", down);
    };
  }, [onPress]);
}
