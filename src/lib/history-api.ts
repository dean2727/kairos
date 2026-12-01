import type { ConversationDetail } from "@/lib/generated/ConversationDetail";
import type { ConversationList } from "@/lib/generated/ConversationList";
import { ApiError, apiRequest } from "@/lib/http";

export class HistoryRequestError extends ApiError {
  constructor(message: string, status: number | null = null, options?: ErrorOptions) {
    super(message, status, options);
    this.name = "HistoryRequestError";
  }
}

const historyError = (
  message: string,
  status: number | null,
  options?: ErrorOptions,
): HistoryRequestError => new HistoryRequestError(message, status, options);

/** The signed-in user's past conversations, most recently active first. */
export async function fetchConversations(token: string | null): Promise<ConversationList> {
  return apiRequest<ConversationList>("/conversations", historyError, {
    authenticated: true,
    token,
  });
}

/** One conversation's dialogue, oldest turn first. */
export async function fetchConversation(
  token: string | null,
  sessionId: string,
): Promise<ConversationDetail> {
  return apiRequest<ConversationDetail>(`/conversations/${sessionId}`, historyError, {
    authenticated: true,
    token,
  });
}
