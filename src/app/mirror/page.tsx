"use client";

import Link from "next/link";

import { DiceBoard } from "@/components/mirror/dice-board";
import { FactCard } from "@/components/mirror/fact-card";
import { NarrativePanel } from "@/components/mirror/narrative-panel";
import { TraitCard } from "@/components/mirror/trait-card";
import { Button } from "@/components/ui/button";
import { useMirror } from "@/hooks/use-mirror";

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <main className="min-h-screen bg-neutral-950 px-6 py-10 text-neutral-100">
      <div className="mx-auto flex max-w-3xl flex-col gap-8">
        <header className="flex items-baseline justify-between">
          <div>
            <h1 className="font-heading text-2xl tracking-tight">The Mirror</h1>
            <p className="mt-1 text-sm text-neutral-400">
              What Kairos has learned about you — every claim badged by where it came from,
              weighted by how sure it is, and traceable to the tape. Yours to correct.
            </p>
          </div>
          <Link href="/" className="shrink-0 text-sm text-neutral-400 hover:text-neutral-100">
            ← talk
          </Link>
        </header>
        {children}
      </div>
    </main>
  );
}

function Centered({ children }: { children: React.ReactNode }) {
  return <div className="flex flex-col items-center gap-4 py-20 text-center">{children}</div>;
}

export default function MirrorPage() {
  const mirror = useMirror();

  if (mirror.status === "loading") {
    return (
      <Shell>
        <Centered>
          <p className="text-sm text-neutral-500">Looking in the mirror…</p>
        </Centered>
      </Shell>
    );
  }

  if (mirror.status === "no-identity") {
    return (
      <Shell>
        <Centered>
          <p className="max-w-sm text-sm text-neutral-400">
            Kairos doesn&apos;t know you yet — the Mirror fills in after your first
            conversation.
          </p>
          <Button render={<Link href="/" />} nativeButton={false}>
            Start talking
          </Button>
        </Centered>
      </Shell>
    );
  }

  if (mirror.status === "error" || !mirror.data || !mirror.userToken) {
    return (
      <Shell>
        <Centered>
          <p className="max-w-sm text-sm text-rose-300">{mirror.error ?? "Something broke."}</p>
          <Button variant="outline" onClick={mirror.reload}>
            Try again
          </Button>
        </Centered>
      </Shell>
    );
  }

  const userToken = mirror.userToken;
  const { facts = [], traits = [], narrative = null, dice = [] } = mirror.data;
  const empty = facts.length === 0 && traits.length === 0 && !narrative && dice.length === 0;

  if (empty) {
    return (
      <Shell>
        <Centered>
          <p className="max-w-sm text-sm text-neutral-400">
            Nothing derived yet. Have a conversation, then run the digest — the Mirror grows
            from there.
          </p>
          <Button render={<Link href="/" />} nativeButton={false}>
            Start talking
          </Button>
        </Centered>
      </Shell>
    );
  }

  return (
    <Shell>
      {narrative ? <NarrativePanel narrative={narrative} /> : null}

      <DiceBoard dice={dice} />

      {traits.length > 0 ? (
        <section className="flex flex-col gap-3">
          <div>
            <h2 className="font-heading text-lg">Tendencies</h2>
            <p className="text-sm text-neutral-500">
              Base tendencies with their carve-outs — contradictions become visible exceptions,
              never averaged away.
            </p>
          </div>
          {traits.map((trait) => (
            <TraitCard
              key={trait.id}
              trait={trait}
              pending={mirror.pendingIds.has(trait.id)}
              onAnnotate={(text) => mirror.annotate(trait.id, text)}
            />
          ))}
        </section>
      ) : null}

      {facts.length > 0 ? (
        <section className="flex flex-col gap-3">
          <div>
            <h2 className="font-heading text-lg">On the record</h2>
            <p className="text-sm text-neutral-500">
              Atomic claims from the tape. Confirming adds your word as its own channel;
              contesting widens the uncertainty — the tape itself is never deleted.
            </p>
          </div>
          {facts.map((fact) => (
            <FactCard
              key={fact.id}
              fact={fact}
              userToken={userToken}
              pending={mirror.pendingIds.has(fact.id)}
              onConfirm={() => void mirror.confirm(fact.id)}
              onContest={() => void mirror.contest(fact.id)}
            />
          ))}
        </section>
      ) : null}
    </Shell>
  );
}
