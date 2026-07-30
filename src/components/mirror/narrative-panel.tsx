import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { MirrorNarrative } from "@/lib/generated/MirrorResponse";

export function NarrativePanel({ narrative }: { narrative: MirrorNarrative }) {
  const derived = new Date(narrative.created_at).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
  });
  return (
    <Card className="bg-neutral-950/60">
      <CardHeader>
        <CardTitle>In Kairos&apos;s words</CardTitle>
        <CardDescription>
          Version {narrative.version}, derived {derived}. This text shapes how Kairos speaks to
          you — it never feeds what Kairos perceives.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <p className="text-sm leading-relaxed text-neutral-300">{narrative.text}</p>
      </CardContent>
    </Card>
  );
}
