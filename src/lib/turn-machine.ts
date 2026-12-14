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
  | "listening"
  | "deciding"
  | "responding"
  | "speaking"
  | "error";

export type TurnAction =
  | { kind: "connecting" }
  | { kind: "connected"; handsFree: boolean }
  | { kind: "agent"; state: TurnState }
  | { kind: "talk-start" }
  | { kind: "talk-end" }
  | { kind: "left" }
  | { kind: "ended"; message: string }
  | { kind: "failed"; message: string };

export interface TurnMachineState {
  phase: Phase;
  /** Why we are in the error phase, or why the agent ended the session; null otherwise. */
  message: string | null;
  /** The mic stays on and Kairos opens and ends the turns; false under push-to-talk. */
  handsFree: boolean;
}

export const initialTurnState: TurnMachineState = {
  phase: "offline",
  message: null,
  handsFree: false,
};

/** Phases in which pressing the talk toggle means something. */
const TALKABLE: ReadonlySet<Phase> = new Set<Phase>([
  "idle",
  "deciding",
  "responding",
  "speaking",
]);

/** Whether the person can start a turn right now (speaking over Kairos included). */
export function canTalk(state: TurnMachineState): boolean {
  return TALKABLE.has(state.phase);
}

/**
 * Whether the talk control should stay interactive.
 *
 * Listening is included so an open mic is not disabled mid-turn (which would
 * force-close it via the button's "close when disabled" path).
 */
export function isTalkControlEnabled(state: TurnMachineState): boolean {
  return canTalk(state) || state.phase === "listening";
}

/** Whether a session is live, whatever the conversation is doing. */
export function isConnected(state: TurnMachineState): boolean {
  return state.phase !== "offline" && state.phase !== "connecting" && state.phase !== "error";
}

/**
 * Advance the turn machine.
 *
 * The agent is the authority on what it is doing, with one exception under
 * push-to-talk: while the mic is open (listening), the person is speaking no
 * matter what the agent last said, so an agent update cannot pull the UI out of
 * "listening". Hands-free, the agent owns the turn's edges too, so it is
 * followed everywhere.
 */
export function turnReducer(state: TurnMachineState, action: TurnAction): TurnMachineState {
  switch (action.kind) {
    case "connecting":
      return { phase: "connecting", message: null, handsFree: false };
    case "connected":
      return { phase: "idle", message: null, handsFree: action.handsFree };
    case "talk-start":
      return canTalk(state) ? { ...state, phase: "listening", message: null } : state;
    case "talk-end":
      return state.phase === "listening" ? { ...state, phase: "deciding", message: null } : state;
    case "agent":
      if (!isConnected(state)) return state;
      if (!state.handsFree && state.phase === "listening" && action.state !== "speaking") {
        return state;
      }
      return { ...state, phase: action.state, message: null };
    case "left":
      return { phase: "offline", message: null, handsFree: false };
    case "ended":
      // The agent left on its own. Not an error, but the person should know why.
      return { phase: "offline", message: action.message, handsFree: false };
    case "failed":
      return { phase: "error", message: action.message, handsFree: false };
  }
}

const PHASE_LABELS: Record<Phase, string> = {
  offline: "Not connected",
  connecting: "Connecting",
  idle: "Listening for you to start",
  listening: "Hearing you out",
  deciding: "Choosing how to answer",
  responding: "Putting it into words",
  speaking: "Speaking",
  error: "Something went wrong",
};

/** A short, honest description of the current phase. */
export function phaseLabel(state: TurnMachineState): string {
  return state.phase === "error" ? (state.message ?? PHASE_LABELS.error) : PHASE_LABELS[state.phase];
}
