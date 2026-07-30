import type { SessionRequest } from "@/lib/generated/SessionRequest";
import type { SessionResponse } from "@/lib/generated/SessionResponse";

/**
 * The session service. Set NEXT_PUBLIC_KAIROS_API_URL to point at a deployment.
 */
const API_BASE = process.env.NEXT_PUBLIC_KAIROS_API_URL ?? "http://localhost:8000";

/**
 * Where the identity token lives between visits. This token is the whole of
 * who Kairos thinks you are, so losing it starts the relationship over.
 */
export const USER_TOKEN_KEY = "kairos.user_token";

export class SessionRequestError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "SessionRequestError";
  }
}

/** Read the stored identity token, or null on a first visit. */
export function readUserToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(USER_TOKEN_KEY);
}

/** Remember the identity token the service handed back. */
export function storeUserToken(token: string): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(USER_TOKEN_KEY, token);
}

/**
 * Ask for a room to talk in, identifying as whoever this browser was last time.
 *
 * @throws SessionRequestError when the service is unreachable or refuses.
 */
export async function createSession(userToken: string | null): Promise<SessionResponse> {
  const body: SessionRequest = userToken ? { user_token: userToken } : {};
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/sessions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (cause) {
    throw new SessionRequestError(
      `Could not reach Kairos at ${API_BASE}. Is the session service running?`,
      { cause },
    );
  }
  if (!response.ok) {
    throw new SessionRequestError(
      `Kairos could not start a session (${response.status} ${response.statusText}).`,
    );
  }
  return (await response.json()) as SessionResponse;
}
