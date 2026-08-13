"use client";

import { motion } from "motion/react";

import type { Phase } from "@/lib/turn-machine";
import { cn } from "@/lib/utils";

/**
 * Per-phase motion. Idle breathes slowly, listening opens up, deciding tightens
 * into a fast flicker, responding rolls as the answer forms, speaking swells.
 * The orb is the only status display that can be read without looking away
 * from nothing in particular.
 */
const ORB_MOTION: Record<Phase, { scale: number[]; opacity: number[]; duration: number }> = {
  offline: { scale: [1], opacity: [0.25], duration: 0 },
  connecting: { scale: [0.96, 1.02, 0.96], opacity: [0.4, 0.7, 0.4], duration: 1.4 },
  idle: { scale: [1, 1.04, 1], opacity: [0.55, 0.75, 0.55], duration: 4.5 },
  muted: { scale: [1], opacity: [0.35], duration: 0 },
  listening: { scale: [1.06, 1.14, 1.06], opacity: [0.85, 1, 0.85], duration: 1.8 },
  holding: { scale: [1, 1.025, 1], opacity: [0.5, 0.65, 0.5], duration: 6 },
  deciding: { scale: [1.02, 1.05, 1.02], opacity: [0.7, 0.95, 0.7], duration: 0.55 },
  responding: { scale: [1.03, 1.09, 1.03], opacity: [0.75, 0.95, 0.75], duration: 0.85 },
  speaking: { scale: [1.05, 1.18, 1.05], opacity: [0.9, 1, 0.9], duration: 1.1 },
  error: { scale: [1], opacity: [0.3], duration: 0 },
};

const ORB_TINT: Record<Phase, string> = {
  offline: "from-slate-700 to-slate-900",
  connecting: "from-slate-500 to-slate-800",
  idle: "from-sky-500 to-indigo-800",
  muted: "from-slate-600 to-slate-900",
  listening: "from-emerald-400 to-teal-700",
  holding: "from-cyan-500 to-sky-800",
  deciding: "from-amber-400 to-orange-700",
  responding: "from-fuchsia-400 to-purple-700",
  speaking: "from-violet-400 to-indigo-700",
  error: "from-rose-500 to-rose-900",
};

export function Orb({ phase }: { phase: Phase }) {
  const animation = ORB_MOTION[phase];
  const still = animation.duration === 0;

  return (
    <div className="relative flex h-64 w-64 items-center justify-center" aria-hidden>
      <motion.div
        className={cn(
          "absolute h-52 w-52 rounded-full bg-gradient-to-br blur-2xl",
          ORB_TINT[phase],
        )}
        animate={{ scale: animation.scale, opacity: animation.opacity.map((o) => o * 0.6) }}
        transition={
          still
            ? { duration: 0.4 }
            : { duration: animation.duration, repeat: Infinity, ease: "easeInOut" }
        }
      />
      <motion.div
        className={cn("h-40 w-40 rounded-full bg-gradient-to-br shadow-2xl", ORB_TINT[phase])}
        animate={{ scale: animation.scale, opacity: animation.opacity }}
        transition={
          still
            ? { duration: 0.4 }
            : { duration: animation.duration, repeat: Infinity, ease: "easeInOut" }
        }
      />
    </div>
  );
}
