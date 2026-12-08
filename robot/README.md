# kairos-reachy

Kairos as the voice of a Reachy Mini Wireless. It runs on the robot as a Reachy Mini
app, with no browser, and talks to the Kairos API running on the Mac.

- **Start a turn:** say "Jarvis", or face Reachy and speak.
- **End a turn:** Kairos decides when you sound finished (Smart Turn, on the Mac).
- **Follow up:** for `FOLLOWUP_WINDOW_S` after a reply, just keep talking.
- **Cut in:** talk over a reply. It gets quieter at once and stops at your first real
  word; a cough lets it carry on. "Jarvis" stops it at once.
- **One conversation:** every exchange continues the same Kairos conversation, visible
  in History on the web page.
- **Body language:** antennas up while listening, a short gesture for the move Kairos
  chose (answer, ask, push back, hold silence...), head motion while it speaks.

The wake word, speech detection and face detection all run on the robot. Audio leaves
it only while a turn is open (or while you talk over a reply). Camera frames never do.

## Before you start (on the Mac)

1. Mint the robot's token (sign in on the web page once first):

   ```bash
   cd api && uv run python scripts/mint_device_token.py --email you@example.com
   ```

2. Serve the API on the LAN, and note the Mac's address (`ipconfig getifaddr en0`):

   ```bash
   API_HOST=0.0.0.0 CONTEXT_SOURCES=true make api
   ```

## Install on the robot

1. SSH in as `pollen` ([Wireless quickstart](https://huggingface.co/docs/reachy_mini/en/SDK/quickstart)).
   Run `passwd` to change the default password, and check a second SSH login works
   before closing the first. If `reachy-mini.local` does not resolve, use the robot's
   LAN address everywhere below.

2. From the repo root on the Mac, copy the package (never your `.env`):

   ```bash
   rsync -av --exclude='.env' --exclude='.venv/' --exclude='__pycache__/' \
     robot/ pollen@reachy-mini.local:kairos-robot/
   ```

3. On the robot, install it into the apps environment and write its settings:

   ```bash
   uv pip install --python /venvs/apps_venv/bin/python "$HOME/kairos-robot"
   mkdir -p ~/.config/kairos-reachy
   [ -f ~/.config/kairos-reachy/.env ] || cp ~/kairos-robot/.env.example ~/.config/kairos-reachy/.env
   chmod 600 ~/.config/kairos-reachy/.env
   nano ~/.config/kairos-reachy/.env   # set KAIROS_API_URL and KAIROS_DEVICE_TOKEN
   ```

4. Check the robot can reach the Mac: `curl http://<mac-ip>:8000/health` should answer.

5. Start the app from the robot's daemon:

   ```bash
   curl -X POST http://localhost:8000/api/apps/start-app/kairos_reachy
   ```

   Or run it in the foreground to watch its log:

   ```bash
   /venvs/apps_venv/bin/python -m kairos_reachy.main
   ```

6. Once a turn has worked, make it start whenever the robot wakes:

   ```bash
   curl -X PUT http://localhost:8000/api/apps/startup-app \
     -H 'content-type: application/json' -d '{"startup_app":"kairos_reachy"}'
   ```

The first start downloads the wake-word model (about 15 MB) to `MODEL_DIR` and the
face model to the Hugging Face cache.

## Updating after a code change

- **Robot code (`robot/`):** rsync again (step 2), then reinstall and restart on the robot.
  `--reinstall-package` matters: uv otherwise sees the same version already installed
  and keeps the old code.

  ```bash
  uv pip install --python /venvs/apps_venv/bin/python --reinstall-package kairos-reachy "$HOME/kairos-robot"
  curl -X POST http://localhost:8000/api/apps/restart-current-app
  ```

- **Settings only (`~/.config/kairos-reachy/.env`):** no reinstall; just restart the app.
- **API code on the Mac:** `make api` reloads on save; nothing to do on the robot. A new
  `uv sync` or a changed `api/.env` needs `make api` restarted.

## What you should see

- In the log: `listening for 'JARVIS'`, then `microphone: 16000 Hz`, then, once your
  face is seen, `someone is at the desk; joining Kairos ahead of time` and
  `in the room with Kairos`.
- Say "Jarvis, what time is it?": the antennas rise, the log says
  `opening a turn (wake word)`, Reachy answers with its head moving, and the turn is
  in History on the web page.
- Right after the answer, ask a follow-up without "Jarvis": it opens a turn
  (`speech in the follow-up window`).
- Talk over a long reply: `speech over the reply; ducking it`, then either
  `Kairos heard words over the reply; it stopped` or `no words over the reply; it
  carries on`.

## Tuning

Every threshold is in `.env.example`. Set `LOG_LEVEL=DEBUG` to log face width and nose
offset every few seconds (for `GAZE_YAW_MAX` and `GAZE_MIN_FACE_FRAC`) and every
Kairos state. Gestures are the `GESTURES` table in `kairos_reachy/posture.py`.

To score the wake word on clips (16-bit WAV, one "Jarvis" per positive clip; anything
else in the negatives), on the robot:

```bash
cd ~/kairos-robot
/venvs/apps_venv/bin/python scripts/verify_wake.py --positives clips/jarvis --negatives clips/other
```

Or on the Mac (reachy-mini does not install there, so skip the project):

```bash
cd robot
PYTHONPATH=. uv run --no-project --with numpy --with onnxruntime --with sherpa-onnx \
  --with sentencepiece --with pydantic-settings --with httpx \
  python scripts/verify_wake.py --positives clips/jarvis --negatives clips/other
```

It prints a hit or miss per clip, then `positives: N/M heard` and `negatives: N false
hits in M min`. Raise `WAKE_THRESHOLD` (or lower `WAKE_SCORE`) for fewer false hits,
the reverse for more hits; or switch to `WAKE_WORD=hey_jarvis` ("Hey Jarvis") after
`uv pip install --python /venvs/apps_venv/bin/python "$HOME/kairos-robot[openwakeword]"`.
