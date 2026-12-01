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

export interface KairosSession extends TurnMachineState {
  session: SessionResponse | null;
  /** Attach this to an <audio> element so Kairos can be heard. */
  audioRef: React.RefObject<HTMLAudioElement | null>;
  /** Start a conversation, or continue the past one whose id is given. */
  connect: (resumeSessionId?: string) => Promise<void>;
  disconnect: () => Promise<void>;
  startTalking: () => Promise<void>;
  stopTalking: () => Promise<void>;
}

/**
 * Owns the Daily call, the push-to-talk microphone, and the turn machine.
 *
 * Turn boundaries are explicit: the microphone is closed except while a turn
 * is open, and each edge is sent to the agent as an app message, which is what
 * makes endpointing deterministic on the server.
 */
/** Shown when the agent leaves on its own (its process stopped, or an idle timeout is set). */
const AGENT_LEFT_MESSAGE =
  "Kairos left the conversation. Start a new one, or continue this one from History.";

export function useKairosSession(): KairosSession {
  const [state, dispatch] = useReducer(turnReducer, initialTurnState);
  const [session, setSession] = useState<SessionResponse | null>(null);
  const { token } = useAuth();
  const callRef = useRef<DailyCall | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const micCloseTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const teardown = useCallback(async () => {
    if (micCloseTimer.current) clearTimeout(micCloseTimer.current);
    micCloseTimer.current = null;
    const call = callRef.current;
    callRef.current = null;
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
    try {
      const created = await createSession(token, resumeSessionId);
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
      // The mic is acquired at join so the first press is instant, then closed:
      // push-to-talk means Kairos hears nothing until it is invited to.
      await call.setLocalAudio(false);
      dispatch({ kind: "connected" });
    } catch (cause) {
      await teardown();
      const message =
        cause instanceof SessionRequestError
          ? cause.message
          : "Could not join the room. Check microphone permissions.";
      dispatch({ kind: "failed", message });
    }
  }, [teardown, token]);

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

  return { ...state, session, audioRef, connect, disconnect, startTalking, stopTalking };
}
