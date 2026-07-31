"use client";

import { useCallback, useEffect, useState } from "react";

import { useAuth } from "@/components/auth-provider";
import type { MirrorFact } from "@/lib/generated/MirrorFact";
import type { MirrorResponse } from "@/lib/generated/MirrorResponse";
import type { MirrorTrait } from "@/lib/generated/MirrorTrait";
import {
  annotateTrait,
  confirmFact,
  contestFact,
  fetchMirror,
  MirrorRequestError,
} from "@/lib/mirror-api";

export type MirrorStatus = "loading" | "ready" | "error";

export interface Mirror {
  status: MirrorStatus;
  data: MirrorResponse | null;
  error: string | null;
  /** Fact/trait ids with a write in flight, so buttons can settle down. */
  pendingIds: ReadonlySet<string>;
  /** The bearer token the Mirror's own writes go out with. */
  token: string | null;
  confirm: (factId: string) => Promise<void>;
  contest: (factId: string) => Promise<void>;
  annotate: (traitId: string, text: string) => Promise<void>;
  reload: () => void;
}

function message(cause: unknown): string {
  return cause instanceof MirrorRequestError
    ? cause.message
    : "Something went wrong talking to Kairos.";
}

/**
 * Owns the Mirror page's data: one fetch on mount, then in-place swaps as
 * confirm/contest/annotate responses come back, so precision moves on screen
 * without a full reload.
 */
export function useMirror(): Mirror {
  const [status, setStatus] = useState<MirrorStatus>("loading");
  const [data, setData] = useState<MirrorResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pendingIds, setPendingIds] = useState<ReadonlySet<string>>(new Set());
  const [loadCount, setLoadCount] = useState(0);
  const { token } = useAuth();

  useEffect(() => {
    if (!token) return;
    let cancelled = false;
    setStatus("loading");
    fetchMirror(token)
      .then((response) => {
        if (cancelled) return;
        setData(response);
        setStatus("ready");
      })
      .catch((cause: unknown) => {
        if (cancelled) return;
        setError(message(cause));
        setStatus("error");
      });
    return () => {
      cancelled = true;
    };
  }, [loadCount, token]);

  const reload = useCallback(() => setLoadCount((count) => count + 1), []);

  const track = useCallback(async (id: string, work: () => Promise<void>) => {
    setPendingIds((ids) => new Set(ids).add(id));
    try {
      await work();
    } finally {
      setPendingIds((ids) => {
        const next = new Set(ids);
        next.delete(id);
        return next;
      });
    }
  }, []);

  const swapFact = useCallback((updated: MirrorFact) => {
    setData((current) =>
      current
        ? {
            ...current,
            facts: (current.facts ?? []).map((fact) => (fact.id === updated.id ? updated : fact)),
          }
        : current,
    );
  }, []);

  const swapTrait = useCallback((updated: MirrorTrait) => {
    setData((current) =>
      current
        ? {
            ...current,
            traits: (current.traits ?? []).map((trait) =>
              trait.id === updated.id ? updated : trait,
            ),
          }
        : current,
    );
  }, []);

  const confirm = useCallback(
    async (factId: string) => {
      if (!token) return;
      await track(factId, async () => swapFact(await confirmFact(token, factId)));
    },
    [token, track, swapFact],
  );

  const contest = useCallback(
    async (factId: string) => {
      if (!token) return;
      await track(factId, async () => swapFact(await contestFact(token, factId)));
    },
    [token, track, swapFact],
  );

  const annotate = useCallback(
    async (traitId: string, text: string) => {
      if (!token) return;
      await track(traitId, async () => swapTrait(await annotateTrait(token, traitId, text)));
    },
    [token, track, swapTrait],
  );

  return { status, data, error, pendingIds, token, confirm, contest, annotate, reload };
}
