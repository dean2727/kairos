import type { MirrorResponse } from "@/lib/generated/MirrorResponse";
import type { MirrorFact } from "@/lib/generated/MirrorFact";
import type { MirrorTrait } from "@/lib/generated/MirrorTrait";
import type { AnnotateRequest } from "@/lib/generated/AnnotateRequest";
import type { TapeResponse } from "@/lib/generated/TapeResponse";
import type { MirrorRefreshState } from "@/lib/generated/MirrorRefreshState";
import { ApiError, apiRequest } from "@/lib/http";

export class MirrorRequestError extends ApiError {
  constructor(message: string, status: number | null = null, options?: ErrorOptions) {
    super(message, status, options);
    this.name = "MirrorRequestError";
  }
}

const mirrorError = (
  message: string,
  status: number | null,
  options?: ErrorOptions,
): MirrorRequestError => new MirrorRequestError(message, status, options);

function request<T>(path: string, token: string | null, init?: RequestInit): Promise<T> {
  return apiRequest<T>(path, mirrorError, { authenticated: true, token, init });
}

/** Everything the Mirror renders for the signed-in user. */
export async function fetchMirror(token: string | null): Promise<MirrorResponse> {
  return request<MirrorResponse>("/mirror", token);
}

/** Confirm a fact (user-confirmed channel; tape-capped on checkable claims). */
export async function confirmFact(token: string | null, factId: string): Promise<MirrorFact> {
  return request<MirrorFact>(`/mirror/facts/${factId}/confirm`, token, { method: "POST" });
}

/** Contest a fact (precision re-widens; the fact is marked disputed). */
export async function contestFact(token: string | null, factId: string): Promise<MirrorFact> {
  return request<MirrorFact>(`/mirror/facts/${factId}/contest`, token, { method: "POST" });
}

/** Annotate a trait: free text, parsed into an if-then hypothesis at ingest. */
export async function annotateTrait(
  token: string | null,
  traitId: string,
  text: string,
): Promise<MirrorTrait> {
  const body: AnnotateRequest = { text };
  return request<MirrorTrait>(`/mirror/traits/${traitId}/annotate`, token, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

/** The tape excerpts behind one claim. */
export async function fetchFactTape(token: string | null, factId: string): Promise<TapeResponse> {
  return request<TapeResponse>(`/mirror/facts/${factId}/tape`, token);
}

/** Where the user-controlled refresh stands (button / processing / last run). */
export async function fetchRefreshState(token: string | null): Promise<MirrorRefreshState> {
  return request<MirrorRefreshState>("/mirror/refresh", token);
}

/** Kick off a digest run for the signed-in user. */
export async function startRefresh(token: string | null): Promise<MirrorRefreshState> {
  return request<MirrorRefreshState>("/mirror/refresh", token, { method: "POST" });
}
