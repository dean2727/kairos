"use client";

import { useCallback, useSyncExternalStore } from "react";

const STORAGE_KEY = "kairos.pushToTalk";
const CHANGE_EVENT = "kairos:push-to-talk";

function subscribe(onChange: () => void): () => void {
  window.addEventListener("storage", onChange);
  window.addEventListener(CHANGE_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(CHANGE_EVENT, onChange);
  };
}

function read(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "on";
  } catch {
    // Storage can be blocked (private mode): fall back to the default.
    return false;
  }
}

/**
 * Whether conversations on this device use push-to-talk.
 *
 * Off by default: the mic stays on and Kairos works out when you start and
 * finish. Kept in this browser, so a phone and a desk can differ.
 */
export function usePushToTalk(): [boolean, (on: boolean) => void] {
  const pushToTalk = useSyncExternalStore(subscribe, read, () => false);
  const setPushToTalk = useCallback((on: boolean) => {
    try {
      window.localStorage.setItem(STORAGE_KEY, on ? "on" : "off");
    } catch {
      // Not saved; the choice still holds until the page reloads.
    }
    window.dispatchEvent(new Event(CHANGE_EVENT));
  }, []);
  return [pushToTalk, setPushToTalk];
}
