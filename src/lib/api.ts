import type { SessionRequest } from "@/lib/generated/SessionRequest";
import type { SessionResponse } from "@/lib/generated/SessionResponse";
import { ApiError, apiRequest } from "@/lib/http";

export class SessionRequestError extends ApiError {
  constructor(message: string, status: number | null = null, options?: ErrorOptions) {
    super(message, status, options);
    this.name = "SessionRequestError";
  }
}

const sessionError = (
  message: string,
  status: number | null,
  options?: ErrorOptions,
): SessionRequestError => new SessionRequestError(message, status, options);

/**
 * Ask for a room to talk in. Identity comes from the bearer token, so the
 * request itself carries nothing about who is calling.
 *
 * @param resumeSessionId A past conversation to continue; omitted, a new one starts.
 * @throws SessionRequestError when the service is unreachable or refuses.
 */
export async function createSession(
  token: string | null,
  resumeSessionId?: string,
): Promise<SessionResponse> {
  const body: SessionRequest = resumeSessionId ? { resume_session_id: resumeSessionId } : {};
  return apiRequest<SessionResponse>("/sessions", sessionError, {
    authenticated: true,
    token,
    init: {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    },
  });
}
