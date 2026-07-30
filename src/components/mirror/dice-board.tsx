"use client";

import { motion } from "motion/react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { MirrorDie } from "@/lib/generated/MirrorResponse";

/**
 * One horizontal interval bar per move: posterior mean as a dot, ±1 stdev as
 * the band. Narrowing is the visible proof of learning, so the band animates
 * whenever the numbers move.
 */

function armLabel(arm: string): string {
  return arm.replaceAll("_", " ");
}

interface Domain {
  min: number;
  span: number;
}

function domainOf(dice: MirrorDie[]): Domain {
  const lows = dice.map((die) => die.mean - die.stdev);
  const highs = dice.map((die) => die.mean + die.stdev);
  const min = Math.min(0, ...lows);
  const max = Math.max(0, ...highs);
  const pad = (max - min || 1) * 0.1;
  return { min: min - pad, span: max - min + 2 * pad };
}

function percent(value: number, domain: Domain): number {
  return ((value - domain.min) / domain.span) * 100;
}

function DieRow({ die, domain }: { die: MirrorDie; domain: Domain }) {
  const left = percent(die.mean - die.stdev, domain);
  const width = percent(die.mean + die.stdev, domain) - left;
  const dot = percent(die.mean, domain);
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between">
        <span className="text-sm capitalize text-neutral-200">{armLabel(die.arm)}</span>
        <span className="font-mono text-[10px] text-neutral-500">
          {die.mean.toFixed(2)} ± {die.stdev.toFixed(2)} · {die.observation_count}{" "}
          {die.observation_count === 1 ? "outcome" : "outcomes"}
        </span>
      </div>
      <div className="relative h-3 rounded-full bg-neutral-900">
        {/* zero line, so "worth its friction" vs not is readable at a glance */}
        <div
          className="absolute inset-y-0 w-px bg-neutral-700"
          style={{ left: `${percent(0, domain)}%` }}
        />
        <motion.div
          className="absolute inset-y-1 rounded-full bg-sky-400/25"
          initial={false}
          animate={{ left: `${left}%`, width: `${width}%` }}
          transition={{ type: "spring", stiffness: 120, damping: 20 }}
        />
        <motion.div
          className="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-sky-300"
          initial={false}
          animate={{ left: `${dot}%` }}
          transition={{ type: "spring", stiffness: 120, damping: 20 }}
        />
      </div>
    </div>
  );
}

export function DiceBoard({ dice }: { dice: MirrorDie[] }) {
  if (dice.length === 0) return null;
  const domain = domainOf(dice);
  return (
    <Card className="bg-neutral-950/60">
      <CardHeader>
        <CardTitle>The dice</CardTitle>
        <CardDescription>
          What each move has earned so far. The dot is the current estimate, the band is the
          honest uncertainty — it narrows only on demonstrated outcomes.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {dice.map((die) => (
          <DieRow key={die.arm} die={die} domain={domain} />
        ))}
      </CardContent>
    </Card>
  );
}
