"use client";

import { useState } from "react";
import { motion } from "motion/react";

import { PrecisionBars, ProvenanceBadges } from "@/components/mirror/provenance";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import type { MirrorFact } from "@/lib/generated/MirrorFact";
import type { TapeResponse } from "@/lib/generated/TapeResponse";
import { fetchFactTape, MirrorRequestError } from "@/lib/mirror-api";

const COMMITMENT_STYLE: Record<string, string> = {
  kept: "border-emerald-400/40 text-emerald-300",
  broken: "border-rose-400/40 text-rose-300",
  open: "border-amber-400/40 text-amber-300",
};

/** The tape excerpts behind the claim, fetched when the dialog opens. */
function TapeDialog({ userToken, fact }: { userToken: string; fact: MirrorFact }) {
  const [tape, setTape] = useState<TapeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async (open: boolean) => {
    if (!open || tape) return;
    try {
      setTape(await fetchFactTape(userToken, fact.id));
    } catch (cause) {
      setError(
        cause instanceof MirrorRequestError ? cause.message : "Could not load the tape.",
      );
    }
  };

  return (
    <Dialog onOpenChange={(open) => void load(open)}>
      <DialogTrigger
        render={
          <Button variant="ghost" size="sm" className="text-neutral-400 hover:text-neutral-100" />
        }
      >
        Show me the tape
      </DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>The tape behind this claim</DialogTitle>
          <DialogDescription>&ldquo;{fact.text}&rdquo;</DialogDescription>
        </DialogHeader>
        <div className="flex max-h-80 flex-col gap-3 overflow-y-auto">
          {error ? <p className="text-sm text-rose-300">{error}</p> : null}
          {tape && tape.excerpts?.length === 0 ? (
            <p className="text-sm text-neutral-500">
              No verbatim turns are attached to this claim.
            </p>
          ) : null}
          {(tape?.excerpts ?? []).map((excerpt, index) => (
            <div key={index} className="rounded-lg bg-neutral-900 p-3">
              <p className="text-[10px] text-neutral-500">
                {new Date(excerpt.created_at).toLocaleString(undefined, {
                  month: "short",
                  day: "numeric",
                  hour: "numeric",
                  minute: "2-digit",
                })}
              </p>
              <p className="mt-1 text-sm text-neutral-200">You: {excerpt.transcript}</p>
              {excerpt.response ? (
                <p className="mt-1 text-sm text-neutral-400">Kairos: {excerpt.response}</p>
              ) : null}
            </div>
          ))}
          {!tape && !error ? <p className="text-sm text-neutral-500">Loading…</p> : null}
        </div>
      </DialogContent>
    </Dialog>
  );
}

export function FactCard({
  fact,
  userToken,
  pending,
  onConfirm,
  onContest,
}: {
  fact: MirrorFact;
  userToken: string;
  pending: boolean;
  onConfirm: () => void;
  onContest: () => void;
}) {
  return (
    <motion.div layout initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
      <Card
        size="sm"
        className={`bg-neutral-950/60 transition-opacity ${fact.disputed ? "opacity-60" : ""}`}
      >
        <CardHeader>
          <CardTitle className="text-sm font-normal leading-snug text-neutral-100">
            {fact.text}
          </CardTitle>
          <div className="flex flex-wrap items-center gap-1 pt-1">
            <ProvenanceBadges precision={fact.precision} />
            {fact.verifiable_by_tape ? (
              <Badge variant="outline" className="border-neutral-700 text-neutral-400">
                tape-checkable
              </Badge>
            ) : null}
            {fact.commitment_status ? (
              <Badge
                variant="outline"
                className={COMMITMENT_STYLE[fact.commitment_status] ?? "border-neutral-700"}
              >
                commitment: {fact.commitment_status}
              </Badge>
            ) : null}
            {fact.disputed ? (
              <Badge variant="destructive" className="font-normal">
                disputed
              </Badge>
            ) : null}
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <PrecisionBars precision={fact.precision} />
          {fact.tension ? (
            <div className="rounded-lg border border-amber-400/30 bg-amber-400/5 p-3">
              <p className="text-xs font-medium text-amber-300">Worth sitting with</p>
              <p className="mt-1 text-xs leading-relaxed text-amber-200/80">{fact.tension}</p>
            </div>
          ) : null}
        </CardContent>
        <CardFooter className="justify-between gap-2">
          <div className="flex gap-2">
            <Button variant="outline" size="sm" disabled={pending} onClick={onConfirm}>
              Confirm
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className="text-neutral-400 hover:text-rose-300"
              disabled={pending || fact.disputed}
              onClick={onContest}
            >
              {fact.disputed ? "Contested" : "Contest"}
            </Button>
          </div>
          <TapeDialog userToken={userToken} fact={fact} />
        </CardFooter>
      </Card>
    </motion.div>
  );
}
