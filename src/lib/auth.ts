/**
 * Google sign-in and the Kairos session token.
 *
 * Google Identity Services hands the browser an ID token; the API verifies it
 * and returns a Kairos bearer token, which is the whole of who Kairos thinks
 * you are for every later call.
 */

import type { AuthUser } from "@/lib/generated/AuthUser";
import type { GoogleSignInRequest } from "@/lib/generated/GoogleSignInRequest";
import type { SignInResponse } from "@/lib/generated/SignInResponse";
import { ApiError, apiRequest } from "@/lib/http";

/** Where the session token lives between visits. */
export const ACCESS_TOKEN_KEY = "kairos.access_token";

/** The pre-SSO anonymous identity, cleared on sign-in so it cannot be reused. */
const LEGACY_USER_TOKEN_KEY = "kairos.user_token";

export class AuthError extends ApiError {
  constructor(message: string, status: number | null = null, options?: ErrorOptions) {
    super(message, status, options);
    this.name = "AuthError";
  }
}

const authError = (message: string, status: number | null, options?: ErrorOptions): AuthError =>
  new AuthError(message, status, options);

/** Read the stored session token, or null when signed out. */
export function readAccessToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(ACCESS_TOKEN_KEY);
}

/** Remember the session token the API handed back. */
export function storeAccessToken(token: string): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(ACCESS_TOKEN_KEY, token);
  window.localStorage.removeItem(LEGACY_USER_TOKEN_KEY);
}

/** Forget the session token. */
export function clearAccessToken(): void {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(ACCESS_TOKEN_KEY);
}

/**
 * Trade Google's ID token for a Kairos session.
 *
 * @throws AuthError when the API is unreachable or rejects the credential.
 */
export async function signInWithGoogle(credential: string): Promise<SignInResponse> {
  const body: GoogleSignInRequest = { credential };
  return apiRequest<SignInResponse>("/auth/google", authError, {
    init: {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    },
  });
}

/**
 * Ask the API who the stored token speaks for, to restore a session on load.
 *
 * @throws AuthError when the API is unreachable or the token is no longer good.
 */
export async function fetchMe(token: string): Promise<AuthUser> {
  return apiRequest<AuthUser>("/auth/me", authError, { authenticated: true, token });
}
