# Annotation parse — v1

A user is correcting what Kairos has learned about them. Their annotation, in
their own words, targets this trait:

Dimension: {dimension}
Base tendency: {base_tendency}

Annotation:

{annotation}

Parse the annotation into one structured if-then exception:

- `context`: the situation the annotation carves out (short noun phrase, e.g.
  "money decisions", "late-night conversations"). If the annotation names no
  situation, use "in general".
- `direction`: how the tendency should adjust in that context, phrased as a
  short imperative-free description (e.g. "wants a softer tone", "prefers to
  be challenged anyway").

Stay strictly inside what the annotation says — do not infer beyond its words.
Return JSON matching the provided schema.
