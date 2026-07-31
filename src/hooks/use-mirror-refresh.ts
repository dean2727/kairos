"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { useAuth } from "@/components/auth-provider";
import type { MirrorRefreshState } from "@/lib/generated/MirrorRefreshState";
import { fetchRefreshState, startRefresh } from "@/lib/mirror-api";

/** How often to ask the API whether a running refresh has finished. */
const POLL_MS = 5000;

export interface MirrorRefresh {
  /** A digest is in flight — show the processing note. */
  running: boolean;
  /** The tape has grown past the last run — show the button. */
  available: boolean;
  error: string | null;
  start: () => Promise<void>;
}

/**
 * Owns the user-controlled refresh: fetches its state, starts a run, polls
 * while one is in flight, and fires `onComplete` when it lands so the page
 * can reload the Mirror in place.
 */
export function useMirrorRefresh(onComplete: () => void): MirrorRefresh {
  const [state, setState] = useState<MirrorRefreshState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { token } = useAuth();
  // Ref so the poll effect never re-subscribes because a callback identity moved.
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  useEffect(() => {
    if (!token) return;
    let cancelled = false;
    fetchRefreshState(token)
      .then((next) => {
        if (!cancelled) setState(next);
      })
      .catch(() => {
        // The banner simply stays hidden if the state cannot be read.
      });
    return () => {
      cancelled = true;
    };
  }, [token]);

  useEffect(() => {
    if (!token || !state?.running) return;
    const interval = setInterval(() => {
      fetchRefreshState(token)
        .then((next) => {
          setState(next);
          if (!next.running) onCompleteRef.current();
        })
        .catch(() => {
          // Transient poll failure: keep polling; the next tick retries.
        });
    }, POLL_MS);
    return () => clearInterval(interval);
  }, [token, state?.running]);

  const start = useCallback(async () => {
    if (!token) return;
    setError(null);
    try {
      setState(await startRefresh(token));
    } catch {
      setError("Couldn't start the refresh — try again in a moment.");
      // Re-read: a 409 means a run is already going and the note should show.
      try {
        setState(await fetchRefreshState(token));
      } catch {
        // Keep the prior state; the error line already tells the user.
      }
    }
  }, [token]);

  return {
    running: state?.running ?? false,
    available: state?.available ?? false,
    error,
    start,
  };
}
