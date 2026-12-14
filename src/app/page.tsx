"use client";

import Link from "next/link";

import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { HistoryPanel } from "@/components/history-panel";
import { MuteButton } from "@/components/mute-button";
import { Orb } from "@/components/orb";
import { TalkButton } from "@/components/talk-button";
import { useKairosSession, type KairosSession } from "@/hooks/use-kairos-session";
import { usePushToTalk } from "@/hooks/use-push-to-talk";
import { isConnected, isTalkControlEnabled, phaseLabel } from "@/lib/turn-machine";

/** What the status line says: the mic being off outranks whatever the turn is doing. */
function statusLabel(session: KairosSession): string {
  if (!session.muted) return phaseLabel(session);
  const minutes = Math.round((session.session?.auto_mute_after_s ?? 0) / 60);
  return session.mutedForQuiet
    ? `Muted after ${minutes} ${minutes === 1 ? "minute" : "minutes"} of quiet`
    : "Muted. Kairos cannot hear you";
}

export default function Home() {
  const [pushToTalk, setPushToTalk] = usePushToTalk();
  const session = useKairosSession({ pushToTalk });
  const connected = isConnected(session);
  // The mode of the conversation under way, or of the next one when there is none.
  const handsFree = connected ? session.handsFree : !pushToTalk;

  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-10 bg-neutral-950 px-6 text-neutral-100">
      <HistoryPanel
        connected={connected || session.phase === "connecting"}
        onContinue={(sessionId) => void session.connect(sessionId)}
      />
      <header className="text-center">
        <h1 className="font-heading text-2xl tracking-tight">Kairos</h1>
        <p className="mt-1 text-sm text-neutral-400">
          {handsFree
            ? "One conversation at a time. Just talk, and you are answered when you finish."
            : "One conversation at a time. Press to speak, press again to be answered."}
        </p>
      </header>

      <Orb phase={session.phase} />

      <div className="flex flex-col items-center gap-3" aria-live="polite">
        <p className="text-sm text-neutral-300">{statusLabel(session)}</p>
        {session.phase === "offline" && session.message ? (
          <p className="max-w-sm text-center text-xs text-neutral-400">{session.message}</p>
        ) : null}
        {session.phase === "error" && session.message ? (
          <p className="max-w-sm text-center text-xs text-rose-300">{session.message}</p>
        ) : null}
      </div>

      {connected ? (
        <div className="flex flex-col items-center gap-4">
          {session.handsFree ? (
            <>
              <MuteButton muted={session.muted} onToggle={session.toggleMute} />
              <p className="max-w-sm text-center text-xs text-neutral-500">
                {session.muted
                  ? "Press the button or spacebar to unmute."
                  : "The mic is on. Press the button or spacebar to mute. Speak over Kairos to cut it off."}
              </p>
            </>
          ) : (
            <>
              <TalkButton
                enabled={isTalkControlEnabled(session)}
                onStart={session.startTalking}
                onEnd={session.stopTalking}
              />
              <p className="text-xs text-neutral-500">
                Press the button or spacebar to talk. Press again when you are done.
                Speak over Kairos to cut it off.
              </p>
            </>
          )}
          <Button
            variant="ghost"
            size="sm"
            className="text-neutral-400 hover:text-neutral-100"
            onClick={session.disconnect}
          >
            End conversation
          </Button>
        </div>
      ) : (
        <Button
          size="lg"
          onClick={() => void session.connect()}
          disabled={session.phase === "connecting"}
        >
          {session.phase === "connecting" ? "Connecting…" : "Start talking"}
        </Button>
      )}

      {connected ? null : (
        <label className="flex items-center gap-3 text-xs text-neutral-400">
          <Switch
            size="sm"
            checked={pushToTalk}
            onCheckedChange={setPushToTalk}
            disabled={session.phase === "connecting"}
          />
          <span>
            Push to talk
            <span className="ml-2 text-neutral-500">
              {pushToTalk
                ? "On: the mic opens only when you press."
                : "Off: the mic stays on until you mute it."}
            </span>
          </span>
        </label>
      )}

      <Link
        href="/mirror"
        className="text-xs text-neutral-500 underline-offset-4 hover:text-neutral-200 hover:underline"
      >
        What Kairos has learned about you →
      </Link>

      {/* Kairos's voice; the remote audio track is attached here on arrival. */}
      <audio ref={session.audioRef} autoPlay playsInline />
    </main>
  );
}
