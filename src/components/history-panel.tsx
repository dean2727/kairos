"use client";

import { ArrowLeftIcon, HistoryIcon } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { useAuth } from "@/components/auth-provider";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import type { ConversationDetail } from "@/lib/generated/ConversationDetail";
import type { ConversationItem } from "@/lib/generated/ConversationList";
import { fetchConversation, fetchConversations } from "@/lib/history-api";

interface HistoryPanelProps {
  /** A conversation is live or starting, so another cannot be continued yet. */
  connected: boolean;
  /** Continue the given past conversation by voice. */
  onContinue: (sessionId: string) => void;
}

type Loadable<T> =
  | { status: "loading" }
  | { status: "failed"; message: string }
  | { status: "ready"; data: T };

const LOADING = { status: "loading" } as const;

function when(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function failure(cause: unknown): string {
  return cause instanceof Error ? cause.message : "Could not load it.";
}

/**
 * A side panel of past conversations. Opening one shows its dialogue, and it
 * can be picked up again by voice from where it stopped.
 */
export function HistoryPanel({ connected, onContinue }: HistoryPanelProps) {
  const { token } = useAuth();
  const [open, setOpen] = useState(false);
  const [list, setList] = useState<Loadable<ConversationItem[]>>(LOADING);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<Loadable<ConversationDetail>>(LOADING);

  // The list is fetched each time the panel opens, so a conversation that just
  // ended is there without a reload.
  useEffect(() => {
    if (!open) return;
    let stale = false;
    fetchConversations(token)
      .then((data) => {
        if (!stale) setList({ status: "ready", data: data.conversations });
      })
      .catch((cause: unknown) => {
        if (!stale) setList({ status: "failed", message: failure(cause) });
      });
    return () => {
      stale = true;
    };
  }, [open, token]);

  useEffect(() => {
    if (!open || !selected) return;
    let stale = false;
    fetchConversation(token, selected)
      .then((data) => {
        if (!stale) setDetail({ status: "ready", data });
      })
      .catch((cause: unknown) => {
        if (!stale) setDetail({ status: "failed", message: failure(cause) });
      });
    return () => {
      stale = true;
    };
  }, [open, selected, token]);

  const changeOpen = useCallback((next: boolean) => {
    setOpen(next);
    if (next) {
      setList(LOADING);
    } else {
      setSelected(null);
    }
  }, []);

  const openConversation = useCallback((sessionId: string) => {
    setDetail(LOADING);
    setSelected(sessionId);
  }, []);

  const continueSelected = useCallback(() => {
    if (!selected) return;
    changeOpen(false);
    onContinue(selected);
  }, [changeOpen, onContinue, selected]);

  const live = detail.status === "ready" && detail.data.live;

  return (
    <Sheet open={open} onOpenChange={changeOpen}>
      <SheetTrigger
        render={
          <Button
            variant="ghost"
            size="sm"
            className="fixed top-4 left-4 text-neutral-400 hover:text-neutral-100"
          />
        }
      >
        <HistoryIcon />
        History
      </SheetTrigger>
      <SheetContent side="left" className="bg-neutral-950 text-neutral-100">
        {selected ? (
          <>
            <SheetHeader>
              <Button
                variant="ghost"
                size="sm"
                className="-ml-2 w-fit text-neutral-400 hover:text-neutral-100"
                onClick={() => setSelected(null)}
              >
                <ArrowLeftIcon />
                All conversations
              </Button>
              <SheetTitle>Conversation</SheetTitle>
              <SheetDescription>What was said, oldest first.</SheetDescription>
            </SheetHeader>
            <div className="-mx-4 flex-1 overflow-y-auto px-4">
              {detail.status === "loading" ? (
                <p className="text-xs text-neutral-500">Loading…</p>
              ) : null}
              {detail.status === "failed" ? (
                <p className="text-xs text-rose-300">{detail.message}</p>
              ) : null}
              {detail.status === "ready" ? (
                <ol className="flex flex-col gap-3">
                  {detail.data.turns.map((turn) => (
                    <li key={`${turn.at}-${turn.kind}`} className="flex flex-col gap-1.5">
                      {turn.said ? (
                        <p className="ml-6 rounded-lg bg-neutral-800 px-3 py-2 text-neutral-100">
                          {turn.said}
                        </p>
                      ) : null}
                      {turn.reply ? (
                        <p className="mr-6 rounded-lg bg-neutral-900 px-3 py-2 text-neutral-300 ring-1 ring-neutral-800">
                          {turn.kind === "async_result" ? (
                            <span className="mb-1 block text-[0.7rem] text-neutral-500">
                              Reported a lookup
                            </span>
                          ) : null}
                          {turn.reply}
                        </p>
                      ) : null}
                      <time className="text-[0.7rem] text-neutral-600">{when(turn.at)}</time>
                    </li>
                  ))}
                </ol>
              ) : null}
            </div>
            <div className="flex flex-col gap-1.5 border-t border-neutral-800 pt-3">
              <Button onClick={continueSelected} disabled={connected || live}>
                Continue by voice
              </Button>
              {connected || live ? (
                <p className="text-xs text-neutral-500">
                  {live
                    ? "This conversation is running right now."
                    : "End the current conversation first."}
                </p>
              ) : null}
            </div>
          </>
        ) : (
          <>
            <SheetHeader>
              <SheetTitle>History</SheetTitle>
              <SheetDescription>Your past conversations, newest first.</SheetDescription>
            </SheetHeader>
            <div className="-mx-4 flex-1 overflow-y-auto px-2">
              {list.status === "loading" ? (
                <p className="px-2 text-xs text-neutral-500">Loading…</p>
              ) : null}
              {list.status === "failed" ? (
                <p className="px-2 text-xs text-rose-300">{list.message}</p>
              ) : null}
              {list.status === "ready" && list.data.length === 0 ? (
                <p className="px-2 text-xs text-neutral-500">No conversations yet.</p>
              ) : null}
              {list.status === "ready" ? (
                <ul className="flex flex-col">
                  {list.data.map((item) => (
                    <li key={item.session_id}>
                      <button
                        type="button"
                        onClick={() => openConversation(item.session_id)}
                        className="flex w-full flex-col gap-1 rounded-lg px-2 py-2.5 text-left hover:bg-neutral-900 focus-visible:bg-neutral-900 focus-visible:outline-none"
                      >
                        <span className="line-clamp-2 text-neutral-100">
                          {item.opening || "(nothing was said)"}
                        </span>
                        <span className="text-xs text-neutral-500">
                          {when(item.last_at)} · {item.turns} {item.turns === 1 ? "turn" : "turns"}
                          {item.live ? " · live now" : ""}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          </>
        )}
      </SheetContent>
    </Sheet>
  );
}
