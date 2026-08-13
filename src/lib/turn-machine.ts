import type { TurnState } from "@/lib/generated/AgentStateMessage";

/**
 * Where the conversation is from the browser's point of view.
 *
 * The five conversational phases mirror the agent's own states; the other three
 * are about the connection. "deciding" and "responding" are shown rather than
 * hidden because that gap is the decision layer and the answer being generated,
 * and pretending it is silence would misrepresent what the system does.
 */
export type Phase =
  | "offline"
  | "connecting"
  | "idle"
  | "muted"
  | "listening"
  | "holding"
  | "deciding"
  | "responding"
  | "speaking"
  | "error";

export type TurnAction =
  | { kind: "connecting" }
  | { kind: "connected" }
  | { kind: "agent"; state: TurnState }
  | { kind: "muted" }
  | { kind: "unmuted"; state: TurnState }
  | { kind: "left" }
  | { kind: "failed"; message: string };

export interface TurnMachineState {
  phase: Phase;
  /** Why we are in the error phase; null otherwise. */
  message: string | null;
}

export const initialTurnState: TurnMachineState = { phase: "offline", message: null };

/** Whether a session is live, whatever the conversation is doing. */
export function isConnected(state: TurnMachineState): boolean {
  return state.phase !== "offline" && state.phase !== "connecting" && state.phase !== "error";
}

/**
 * Advance the turn machine.
 *
 * The agent is the authority on what it is doing, with one exception: while the
 * mic is open (listening), the person is speaking no matter what the agent last
 * said, so an agent update cannot pull the UI out of "listening".
 */
export function turnReducer(state: TurnMachineState, action: TurnAction): TurnMachineState {
  switch (action.kind) {
    case "connecting":
      return { phase: "connecting", message: null };
    case "connected":
      return { phase: "idle", message: null };
    case "muted":
      return isConnected(state) ? { phase: "muted", message: null } : state;
    case "unmuted":
      return state.phase === "muted" ? { phase: action.state, message: null } : state;
    case "agent":
      if (!isConnected(state)) return state;
      if (state.phase === "muted") return state;
      return { phase: action.state, message: null };
    case "left":
      return { phase: "offline", message: null };
    case "failed":
      return { phase: "error", message: action.message };
  }
}

const PHASE_LABELS: Record<Phase, string> = {
  offline: "Not connected",
  connecting: "Connecting",
  idle: "Listening for you to start",
  muted: "Microphone muted",
  listening: "Hearing you out",
  holding: "Giving you space to think",
  deciding: "Choosing how to answer",
  responding: "Putting it into words",
  speaking: "Speaking",
  error: "Something went wrong",
};

/** A short, honest description of the current phase. */
export function phaseLabel(state: TurnMachineState): string {
  return state.phase === "error" ? (state.message ?? PHASE_LABELS.error) : PHASE_LABELS[state.phase];
}
