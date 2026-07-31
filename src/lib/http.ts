/**
 * The one place a request to the Kairos API is built.
 *
 * The API lives on a different origin than this app, so the session cannot ride
 * a cookie: every authenticated call carries the bearer token explicitly.
 */

/** The session service. Set NEXT_PUBLIC_KAIROS_API_URL to point at a deployment. */
export const API_BASE = process.env.NEXT_PUBLIC_KAIROS_API_URL ?? "http://localhost:8000";

/** A failed call to the API. `status` is null when the request never landed. */
export class ApiError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null = null, options?: ErrorOptions) {
    super(message, options);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Builds the module-specific error type from a failed request. */
export type ErrorFactory = (
  message: string,
  status: number | null,
  options?: ErrorOptions,
) => ApiError;

type UnauthorizedHandler = () => void;

let onUnauthorized: UnauthorizedHandler | null = null;

/**
 * Register what happens when the API rejects our token, so an expired session
 * drops the user back to the sign-in screen instead of failing silently.
 */
export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  onUnauthorized = handler;
}

export interface RequestOptions {
  /** Attach the bearer token, and treat a 401 as the session ending. */
  authenticated?: boolean;
  init?: RequestInit;
  /** Bearer token to send; omitted means the request goes out unauthenticated. */
  token?: string | null;
}

/**
 * Call the API and parse the JSON response.
 *
 * @throws The error `error` builds, when the API is unreachable or refuses.
 */
export async function apiRequest<T>(
  path: string,
  error: ErrorFactory,
  { authenticated = false, init, token }: RequestOptions = {},
): Promise<T> {
  const headers = new Headers(init?.headers);
  if (authenticated && token) headers.set("authorization", `Bearer ${token}`);

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch (cause) {
    throw error(`Could not reach Kairos at ${API_BASE}. Is the session service running?`, null, {
      cause,
    });
  }

  if (response.status === 401 && authenticated) {
    onUnauthorized?.();
    throw error("Your session has expired. Sign in again to continue.", 401);
  }
  if (!response.ok) {
    throw error(`Kairos refused the request (${response.status} ${response.statusText}).`, response.status);
  }
  return (await response.json()) as T;
}
