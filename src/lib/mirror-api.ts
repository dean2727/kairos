import type { MirrorResponse } from "@/lib/generated/MirrorResponse";
import type { MirrorFact } from "@/lib/generated/MirrorFact";
import type { MirrorTrait } from "@/lib/generated/MirrorTrait";
import type { AnnotateRequest } from "@/lib/generated/AnnotateRequest";
import type { TapeResponse } from "@/lib/generated/TapeResponse";

const API_BASE = process.env.NEXT_PUBLIC_KAIROS_API_URL ?? "http://localhost:8000";

export class MirrorRequestError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "MirrorRequestError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch (cause) {
    throw new MirrorRequestError(
      `Could not reach Kairos at ${API_BASE}. Is the session service running?`,
      { cause },
    );
  }
  if (!response.ok) {
    throw new MirrorRequestError(
      `The Mirror request failed (${response.status} ${response.statusText}).`,
    );
  }
  return (await response.json()) as T;
}

/** Everything the Mirror renders for this identity. */
export async function fetchMirror(userToken: string): Promise<MirrorResponse> {
  return request<MirrorResponse>(`/mirror/${userToken}`);
}

/** Confirm a fact (user-confirmed channel; tape-capped on checkable claims). */
export async function confirmFact(userToken: string, factId: string): Promise<MirrorFact> {
  return request<MirrorFact>(`/mirror/${userToken}/facts/${factId}/confirm`, { method: "POST" });
}

/** Contest a fact (precision re-widens; the fact is marked disputed). */
export async function contestFact(userToken: string, factId: string): Promise<MirrorFact> {
  return request<MirrorFact>(`/mirror/${userToken}/facts/${factId}/contest`, { method: "POST" });
}

/** Annotate a trait: free text, parsed into an if-then hypothesis at ingest. */
export async function annotateTrait(
  userToken: string,
  traitId: string,
  text: string,
): Promise<MirrorTrait> {
  const body: AnnotateRequest = { text };
  return request<MirrorTrait>(`/mirror/${userToken}/traits/${traitId}/annotate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

/** The tape excerpts behind one claim. */
export async function fetchFactTape(userToken: string, factId: string): Promise<TapeResponse> {
  return request<TapeResponse>(`/mirror/${userToken}/facts/${factId}/tape`);
}
