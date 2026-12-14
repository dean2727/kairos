"use client";

import Daily, {
  type DailyCall,
  type DailyEventObjectAppMessage,
  type DailyEventObjectFatalError,
  type DailyEventObjectParticipantLeft,
  type DailyEventObjectTrack,
} from "@daily-co/daily-js";
import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import { useAuth } from "@/components/auth-provider";
import { createSession, SessionRequestError } from "@/lib/api";
import type { AgentStateMessage, TurnState } from "@/lib/generated/AgentStateMessage";
import type { PushToTalkMessage } from "@/lib/generated/PushToTalkMessage";
import type { SessionResponse } from "@/lib/generated/SessionResponse";
import { initialTurnState, turnReducer, type TurnMachineState } from "@/lib/turn-machine";

/**
 * How long the microphone stays open after the talk toggle closes, so the tail
 * of the last word reaches the transcriber before the track goes quiet.
 */
const MIC_CLOSE_DELAY_MS = 250;

const AGENT_STATES: ReadonlySet<string> = new Set<TurnState>([
  "idle",
  "listening",
  "deciding",
  "responding",
  "speaking",
]);

function isAgentStateMessage(data: unknown): data is AgentStateMessage {
  if (typeof data !== "object" || data === null) return false;
  const record = data as Record<string, unknown>;
  return (
    record.type === "kairos.state" &&
    typeof record.state === "string" &&
    AGENT_STATES.has(record.state)
  );
}

/** Why the mic is off in a hands-free conversation: the person, or a long quiet. */
type MuteCause = "you" | "quiet";

export interface KairosSession extends TurnMachineState {
  session: SessionResponse | null;
  /** Attach this to an <audio> element so Kairos can be heard. */
  audioRef: React.RefObject<HTMLAudioElement | null>;
  /** Start a conversation, or continue the past one whose id is given. */
  connect: (resumeSessionId?: string) => Promise<void>;
  disconnect: () => Promise<void>;
  /** Push-to-talk only: open and close the turn. */
  startTalking: () => Promise<void>;
  stopTalking: () => Promise<void>;
  /** Hands-free only: whether the mic is off, so Kairos hears nothing. */
  muted: boolean;
  /** Whether it was muted for it, after a long quiet, instead of by the person. */
  mutedForQuiet: boolean;
  toggleMute: () => Promise<void>;
}

interface KairosSessionOptions {
  /** The person's setting when a conversation starts; it holds until that one ends. */
  pushToTalk: boolean;
}

/**
 * Owns the Daily call, the microphone, and the turn machine.
 *
 * Under push-to-talk the microphone is closed except while a turn is open, and
 * each edge is sent to the agent as an app message. Hands-free, the microphone
 * stays on and the agent finds the turns in what it hears; the only control is
 * mute, which turns the microphone off here so nothing leaves the browser.
 */
/** Shown when the agent leaves on its own (its process stopped, or an idle timeout is set). */
const AGENT_LEFT_MESSAGE =
  "Kairos left the conversation. Start a new one, or continue this one from History.";

export function useKairosSession({ pushToTalk }: KairosSessionOptions): KairosSession {
  const [state, dispatch] = useReducer(turnReducer, initialTurnState);
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [muteCause, setMuteCause] = useState<MuteCause | null>(null);
  const { token } = useAuth();
  const callRef = useRef<DailyCall | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const micCloseTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const teardown = useCallback(async () => {
    if (micCloseTimer.current) clearTimeout(micCloseTimer.current);
    micCloseTimer.current = null;
    const call = callRef.current;
    callRef.current = null;
    setMuteCause(null);
    if (!call) return;
    await call.leave();
    await call.destroy();
  }, []);

  useEffect(() => {
    return () => {
      void teardown();
    };
  }, [teardown]);

  const connect = useCallback(async (resumeSessionId?: string) => {
    if (callRef.current) return;
    dispatch({ kind: "connecting" });
    const handsFree = !pushToTalk;
    try {
      const created = await createSession(
        token,
        resumeSessionId,
        handsFree ? "open_mic" : "push_to_talk",
      );
      setSession(created);

      const call = Daily.createCallObject({
        subscribeToTracksAutomatically: true,
        startVideoOff: true,
      });
      callRef.current = call;

      call.on("app-message", (event?: DailyEventObjectAppMessage) => {
        if (event && isAgentStateMessage(event.data)) {
          dispatch({ kind: "agent", state: event.data.state });
        }
      });
      call.on("track-started", (event?: DailyEventObjectTrack) => {
        if (!event || event.track.kind !== "audio" || event.participant?.local !== false) return;
        const element = audioRef.current;
        if (!element) return;
        element.srcObject = new MediaStream([event.track]);
        void element.play();
      });
      call.on("left-meeting", () => dispatch({ kind: "left" }));
      call.on("participant-left", (event?: DailyEventObjectParticipantLeft) => {
        if (!event || event.participant.local) return;
        // The agent is the only other participant. Once it is gone nothing will
        // answer, so a turn started now would wait on "deciding" forever.
        void teardown().then(() => {
          setSession(null);
          dispatch({ kind: "ended", message: AGENT_LEFT_MESSAGE });
        });
      });
      call.on("error", (event?: DailyEventObjectFatalError) => {
        dispatch({ kind: "failed", message: event?.errorMsg ?? "The call dropped." });
      });

      await call.join({ url: created.room_url, token: created.token });
      // The mic is acquired at join. Hands-free it stays on; under push-to-talk it
      // is closed until the first press, so Kairos hears nothing until invited.
      await call.setLocalAudio(handsFree);
      dispatch({ kind: "connected", handsFree });
    } catch (cause) {
      await teardown();
      const message =
        cause instanceof SessionRequestError
          ? cause.message
          : "Could not join the room. Check microphone permissions.";
      dispatch({ kind: "failed", message });
    }
  }, [pushToTalk, teardown, token]);

  const disconnect = useCallback(async () => {
    await teardown();
    setSession(null);
    dispatch({ kind: "left" });
  }, [teardown]);

  const sendPushToTalk = useCallback((next: PushToTalkMessage["state"]) => {
    const message: PushToTalkMessage = { type: "kairos.ptt", state: next };
    callRef.current?.sendAppMessage(message, "*");
  }, []);

  const startTalking = useCallback(async () => {
    const call = callRef.current;
    if (!call) return;
    if (micCloseTimer.current) {
      clearTimeout(micCloseTimer.current);
      micCloseTimer.current = null;
    }
    dispatch({ kind: "talk-start" });
    try {
      await call.setLocalAudio(true);
      sendPushToTalk("down");
    } catch (cause) {
      const message =
        cause instanceof Error ? cause.message : "Could not open the microphone.";
      dispatch({ kind: "failed", message });
      await teardown();
    }
  }, [sendPushToTalk, teardown]);

  const stopTalking = useCallback(async () => {
    const call = callRef.current;
    if (!call) return;
    dispatch({ kind: "talk-end" });
    try {
      sendPushToTalk("up");
      micCloseTimer.current = setTimeout(() => {
        void call.setLocalAudio(false);
        micCloseTimer.current = null;
      }, MIC_CLOSE_DELAY_MS);
    } catch (cause) {
      const message =
        cause instanceof Error ? cause.message : "The call dropped while talking.";
      dispatch({ kind: "failed", message });
      await teardown();
    }
  }, [sendPushToTalk, teardown]);

  const setMuted = useCallback(
    async (next: MuteCause | null) => {
      const call = callRef.current;
      if (!call) return;
      try {
        if (next) {
          // Ends a turn left open, so it is answered instead of waiting on a mic that went quiet.
          sendPushToTalk("up");
        }
        await call.setLocalAudio(next === null);
        setMuteCause(next);
      } catch (cause) {
        const message =
          cause instanceof Error ? cause.message : "Could not switch the microphone.";
        dispatch({ kind: "failed", message });
        await teardown();
      }
    },
    [sendPushToTalk, teardown],
  );

  const toggleMute = useCallback(
    () => setMuted(muteCause ? null : "you"),
    [muteCause, setMuted],
  );

  // A conversation never ends on its own, so an open mic left alone has to close itself.
  const autoMuteAfterS = session?.auto_mute_after_s ?? 0;
  useEffect(() => {
    if (!state.handsFree || muteCause || state.phase !== "idle" || autoMuteAfterS <= 0) return;
    const timer = setTimeout(() => void setMuted("quiet"), autoMuteAfterS * 1000);
    return () => clearTimeout(timer);
  }, [autoMuteAfterS, muteCause, setMuted, state.handsFree, state.phase]);

  return {
    ...state,
    session,
    audioRef,
    connect,
    disconnect,
    startTalking,
    stopTalking,
    muted: muteCause !== null,
    mutedForQuiet: muteCause === "quiet",
    toggleMute,
  };
}
