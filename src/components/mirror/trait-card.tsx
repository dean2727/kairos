"use client";

import { useState } from "react";
import { motion } from "motion/react";

import { PrecisionBars, ProvenanceBadges } from "@/components/mirror/provenance";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import type { MirrorTrait } from "@/lib/generated/MirrorTrait";
import { MirrorRequestError } from "@/lib/mirror-api";

/** Free text in, if-then hypothesis out — the annotation half of negotiation. */
function AnnotateForm({
  pending,
  onAnnotate,
}: {
  pending: boolean;
  onAnnotate: (text: string) => Promise<void>;
}) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);

  if (!open) {
    return (
      <Button
        variant="ghost"
        size="sm"
        className="text-neutral-400 hover:text-neutral-100"
        onClick={() => setOpen(true)}
      >
        Annotate
      </Button>
    );
  }

  const submit = async () => {
    if (!text.trim()) return;
    setError(null);
    try {
      await onAnnotate(text.trim());
      setText("");
      setOpen(false);
    } catch (cause) {
      setError(
        cause instanceof MirrorRequestError
          ? cause.message
          : "Could not save the annotation.",
      );
    }
  };

  return (
    <div className="flex w-full flex-col gap-2">
      <Textarea
        value={text}
        onChange={(event) => setText(event.target.value)}
        maxLength={500}
        placeholder='In your own words, e.g. "when it&apos;s about money, go easier on me"'
        className="text-sm"
      />
      {error ? <p className="text-xs text-rose-300">{error}</p> : null}
      <div className="flex gap-2">
        <Button size="sm" disabled={pending || !text.trim()} onClick={() => void submit()}>
          {pending ? "Parsing…" : "Add as a hypothesis"}
        </Button>
        <Button variant="ghost" size="sm" disabled={pending} onClick={() => setOpen(false)}>
          Cancel
        </Button>
      </div>
      <p className="text-[10px] text-neutral-500">
        Your note becomes an if-then exception the tape then tests — confirmed by behavior it
        strengthens, contradicted it surfaces.
      </p>
    </div>
  );
}

export function TraitCard({
  trait,
  pending,
  onAnnotate,
}: {
  trait: MirrorTrait;
  pending: boolean;
  onAnnotate: (text: string) => Promise<void>;
}) {
  const exceptions = trait.exceptions ?? [];
  const scope = trait.evidence_scope ?? [];
  return (
    <motion.div layout initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
      <Card size="sm" className="bg-neutral-950/60">
        <CardHeader>
          <CardTitle className="text-sm capitalize text-neutral-100">
            {trait.dimension.replaceAll("_", " ")}
          </CardTitle>
          <p className="text-sm leading-snug text-neutral-300">{trait.base_tendency}</p>
          <div className="pt-1">
            <ProvenanceBadges precision={trait.precision} />
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          {exceptions.length > 0 ? (
            <ul className="flex flex-col gap-1.5">
              {exceptions.map((exception, index) => (
                <li
                  key={index}
                  className="rounded-lg border border-neutral-800 bg-neutral-900/60 px-3 py-2 text-xs leading-relaxed text-neutral-300"
                >
                  <span className="font-medium text-neutral-200">
                    except: {exception.context}
                  </span>{" "}
                  — {exception.direction}
                  {exception.user_attested ? (
                    <span className="ml-1 text-violet-300/80">
                      (your note — the tape is testing this)
                    </span>
                  ) : null}
                </li>
              ))}
            </ul>
          ) : null}
          {scope.length > 0 ? (
            <div className="flex flex-wrap items-center gap-1">
              <span className="text-[10px] text-neutral-500">seen in:</span>
              {scope.map((context) => (
                <Badge
                  key={context}
                  variant="outline"
                  className="border-neutral-800 font-normal text-neutral-400"
                >
                  {context}
                </Badge>
              ))}
            </div>
          ) : null}
          <PrecisionBars precision={trait.precision} />
        </CardContent>
        <CardFooter>
          <AnnotateForm pending={pending} onAnnotate={onAnnotate} />
        </CardFooter>
      </Card>
    </motion.div>
  );
}
