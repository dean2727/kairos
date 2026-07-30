import { Badge } from "@/components/ui/badge";
import type { MirrorPrecision } from "@/lib/generated/MirrorResponse";

/**
 * The two laws of the Mirror live here: nothing renders without a provenance
 * badge and a confidence weight, and channels are shown side by side — never
 * merged into one number.
 */

const CHANNELS = [
  { key: "behavioral", label: "behavioral", bar: "bg-emerald-400/80", strong: true },
  { key: "stated", label: "stated", bar: "bg-sky-400/60", strong: false },
  { key: "user_confirmed", label: "you confirmed", bar: "bg-violet-400/60", strong: false },
] as const;

export function PrecisionBars({ precision }: { precision: MirrorPrecision }) {
  return (
    <div className="flex flex-col gap-1">
      {CHANNELS.map(({ key, label, bar }) => {
        const value = precision[key];
        return (
          <div key={key} className="flex items-center gap-2">
            <span className="w-24 shrink-0 text-right text-[10px] text-neutral-500">{label}</span>
            <div className="h-1 flex-1 rounded-full bg-neutral-800">
              <div
                className={`h-1 rounded-full ${bar} transition-all duration-500`}
                style={{ width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%` }}
              />
            </div>
            <span className="w-8 shrink-0 font-mono text-[10px] text-neutral-500">
              {value.toFixed(2)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function ProvenanceBadges({ precision }: { precision: MirrorPrecision }) {
  return (
    <span className="inline-flex gap-1">
      {CHANNELS.filter(({ key }) => precision[key] > 0).map(({ key, label, strong }) => (
        <Badge
          key={key}
          variant="outline"
          className={
            strong
              ? "border-emerald-400/40 font-semibold text-emerald-300"
              : "border-neutral-700 font-normal text-neutral-400"
          }
        >
          {label}
        </Badge>
      ))}
    </span>
  );
}
