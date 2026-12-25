# PROJECT ECHO

A local desk agent that watches, remembers and alerts. Tech Side Quest, Episode 003.

ECHO watches your desk through the MacBook camera and remembers the personal objects you show it, such as your wallet, keys or headphones. It records where each one was last seen. If an object stays out of view, ECHO tells you on the dashboard, out loud, or (optionally) on your phone through a Discord channel webhook or your own Discord bot. You can ask about objects by voice, by typing, or from Discord, in English or Hinglish.

All AI runs on the laptop. The only thing that needs the internet is Discord, and Discord is optional.

| Model | Job | Size |
|---|---|---|
| Mirage | Vision | 21.6 MB |
| Whistle | Speech-to-text, optional low-latency mode (`ECHO_SPEECH=whistle`) | 16.9 MB |
| Needle 3 | Tool calling | 35.3 MB |
| Whisper small (faster-whisper, int8) | Speech-to-text: default for voice commands (English + Hinglish) and for PHANTOM Fusion | 483.5 MB |
| Whisper large-v3-turbo (MLX fp16) | Optional, only when PHANTOM Fusion selects it ([requirements-turbo.txt](requirements-turbo.txt)) | 1,614 MB |

ECHO doesn't use any cloud AI API.

```
Dashboard: http://127.0.0.1:8765   (loopback only, never exposed to the network)
```

## Install

You need:

- a Mac with Apple Silicon (built and tested on a MacBook Air M4 with 16 GB, macOS 27);
- Python 3.12 or later;
- ffmpeg;
- about 1.5 GB of disk: the venv measured 874 MB on the test machine (including the optional turbo packages), the Cactus models about 75 MB, Whisper small about 485 MB and the voices 90–170 MB each.

No administrator rights are needed.

```bash
brew install python@3.13 ffmpeg   # if missing (add espeak-ng only if you want the optional Kokoro voice)
cd project-echo
./setup.sh                          # one time, needs internet: pinned packages + pinned models (SHA-256 verified)
./start.sh                          # preflight checks, then serves http://127.0.0.1:8765
```

`setup.sh` does the following:

1. Creates `.venv`.
2. Installs `requirements.lock.txt`.
3. Downloads the Cactus models at the pinned revisions. `scripts/fetch_models.py` checks each SHA-256 and writes `models/MANIFEST.json`.
4. Downloads Whisper small at a pinned revision: the default recogniser for voice commands. You can skip it with `ECHO_HINGLISH_FALLBACK=off ./setup.sh`; voice commands then use Whistle (English only, no start/stop re-check).
5. Creates `.env` with mode 600, containing placeholders only.
6. Downloads a neural voice only if you name one: `ECHO_TTS_ENGINES=hima_mlx ./setup.sh` (or `kokoro`, `indus`). Otherwise ECHO speaks with macOS `say`.

`start.sh` checks the platform, venv, ffmpeg, model hashes, Hinglish fallback, `say`, voice models and espeak-ng, `.env` permissions, Discord configuration, the port and the cameras. It stops with a clear message if anything required is missing.

**macOS permissions.** On first run, macOS asks Terminal (or the app you started ECHO from) for **Camera** access, and for **Microphone** access the first time you use push-to-talk. Allow both in System Settings → Privacy & Security. ECHO never asks for administrator rights. It doesn't change sleep settings, and it doesn't open ports beyond 127.0.0.1.

## First run, in two minutes

1. Open http://127.0.0.1:8765. The header chips show the camera, models, mic and Discord as they load.
2. **Calibrate** (strongly recommended; see Known issues). Draw the desk region, optionally name zones (for example "left of laptop") and mark exclusion zones, then capture the empty-desk background.
3. **Enrol your wallet.** Put it on the desk and click **+ ENROLL**, or hold **Space** and say "Echo, remember this as my wallet". ECHO shows the candidates Mirage found. Pick the right box, or draw one yourself, then confirm.
4. **Ask.** "Where is my wallet?", "When did I last see my wallet?", "Mera wallet kahan hai?"
5. **Watch.** "Agar mera wallet gayab ho jaaye toh mujhe bata dena." This creates a typed rule that you can review in the Watch Rules panel.
6. Remove the wallet. About 8 s later ECHO confirms it is missing and alerts on the channels in the rule. Put it back and ECHO reports that it reappeared.

The **Present** button opens a presentation stage in 16:9 or 9:16 (with the Reels safe area) and nine stages for recording. Every number shown there is live; nothing is mocked.

## What works offline, and what doesn't

| Capability | Offline | Notes |
|---|---|---|
| Camera perception, matching, states, memory | ✓ | Mirage on the laptop |
| Voice commands, English | ✓ | Whisper small, push-to-talk, about 1.2 s; audio is never written to disk. `ECHO_SPEECH=whistle` answers questions in about 14 ms and re-checks rule changes with Whisper small ([docs/SPEECH.md](docs/SPEECH.md)) |
| Voice commands, Hinglish | ✓ | Whisper small; the weakest part (see [docs/SPEECH.md](docs/SPEECH.md)) |
| Typed commands (English and Hinglish) | ✓ | Deterministic parser, then Needle 3 |
| Spoken replies and alerts (Hinglish) | ✓ | macOS `say` out of the box. Optional local neural voices, downloaded only if you ask: Hima TTS Nano Hindi MLX 8-bit, voice Siddharth (`ECHO_TTS_ENGINES=hima_mlx ./setup.sh`; 165.5 MB, Apple GPU; licence "other" with no terms stated, see [MODEL_LICENSES.md](MODEL_LICENSES.md)) or Kokoro (`ECHO_TTS_ENGINES=kokoro`, Apache-2.0). Randomized Hinglish alert lines. Half-duplex, so ECHO doesn't listen to itself. Trade-offs: [docs/VOICE_MODEL_EVALUATION.md](docs/VOICE_MODEL_EVALUATION.md) |
| Rules and local or voice alerts | ✓ | Rules persist in SQLite; each episode fires once |
| Automation (Obsidian, timer, reminder, pause Music) | ✓ | Four allowlisted actions only |
| **Discord alerts and remote commands** | ✗ **needs internet** | Optional. While offline, alerts wait in the outbox and are retried. Webhook delivery has been checked against a real Discord channel; **bot mode is not yet tested against a real server** (its tests use a mock transport). See [Discord notifications](#discord-notifications-optional). |

## PHANTOM bridge (EP.006, optional)

ECHO can also take voice commands from [PROJECT PHANTOM](https://github.com/Tech-Side-Quest/phantom)'s Fusion
Studio. PHANTOM extracts the voice of the one person selected in its camera view (by a click, a pointing
gesture or a raised palm) and sends ECHO only that person's finished utterances, tagged with a selection epoch.
ECHO acts only on utterances from the current selection, checks this again after transcription, needs its name
("Echo, …") at the start of hands-free speech, and asks again instead of guessing when it hears both start and
stop. Selection is attention routing, not authentication.

Run ECHO as usual (`./start.sh`), then start PHANTOM and open its Fusion Studio. Contract, endpoints, tests,
speech backends and limits: [docs/PHANTOM_BRIDGE.md](docs/PHANTOM_BRIDGE.md). For automated tests use the
headless harness (`scripts/phantom_harness.py`): temporary data, no camera, microphone or Discord.

## Discord notifications (optional)

ECHO works fully without Discord. Add it if you want alerts on your phone while you are away from the desk.

**What runs where.** Seeing, remembering, deciding that an object is missing and writing the alert text all happen on your Mac, offline. Only the *delivery* uses the internet: ECHO sends one HTTPS request to Discord, and Discord pushes it to your phone. If the Mac is offline, the alert waits in the outbox and is retried; it is never sent anywhere else.

**Set up a channel webhook (alerts only, about 2 minutes):**

1. In Discord, create a private server (or use one of yours) and a text channel, for example `#desk-alerts`.
2. Channel → **Edit Channel → Integrations → Webhooks → New Webhook**. Name it `ECHO`, then **Copy Webhook URL**.
3. Put it in `.env` (never in the code or any other file):
   ```bash
   ECHO_DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/<id>/<token>
   ```
   `.env` is git-ignored and `setup.sh` creates it with mode 600. Treat the URL like a password: anyone who has it can post to your channel. If it leaks, delete the webhook in Discord and create a new one.
4. Restart with `./start.sh`. The **DISCORD** chip in the header shows `webhook · alerts`. Hover over it to see a masked form (`discord.com/api/webhooks/…1234/••••••`); the dashboard, the API and the logs never show the token.
5. In **Watch Rules**, click the **DISCORD** tag on a rule to switch it on (dashed = off). Any combination of LOCAL, VOICE and DISCORD works. You can also create a rule by voice or text: "agar mera wallet gayab ho jaaye toh Discord pe bata dena".

**What an alert looks like on the lock screen:**

```
ECHO
भाई, Wallet गायब है! 💀
Not visible (spot empty) · last seen 7:42 PM
```

The first line is a random Hinglish line for that object. The second line is built only from stored observations: why it is not visible (covered, empty spot, or not found), the time of the last confirmed sighting, and the zone if you named one. The message also carries an embed with the event details. No images are sent. Mentions are disabled, so an alert can't ping anyone.

**Reliability.** Alerts go through the same rules as the local and voice channels: the absence threshold (Settings → Temporal logic), the rule's extra `+ABSENCE` delay, the cooldown and the hourly limit. One disappearance is one Discord message; it is not repeated while the object stays missing, and the rule fires again only after the object has come back. Delivery runs in its own thread, so a slow or failing Discord never delays the camera. Failures show in the **Notifications** panel:

- **SENT · HTTP 200** means Discord accepted the message.
- **No internet**: retried with backoff (2 s, 4 s, 8 s … up to 5 min, 8 attempts). If Discord asks ECHO to slow down (HTTP 429), ECHO waits as long as Discord says.
- **Deleted or wrong webhook** (HTTP 401/403/404): marked FAILED and not retried; the DISCORD chip shows the error.
- **Request sent but no answer**: marked FAILED ("outcome unknown") and not retried, because Discord may already have posted it and a retry could post it twice.
- An alert for an object that is visible again by the time it could be sent is dropped, not sent late.

To turn Discord off, empty `ECHO_DISCORD_WEBHOOK_URL` (or switch off **Settings → Notifications → discord_alerts**) and restart. Rules that include Discord keep working on their other channels; their Discord alerts are stored as "suppressed".

For a bot (alerts plus slash commands such as `/find wallet`), see [docs/DISCORD_SETUP.md](docs/DISCORD_SETUP.md).

## Personalities

`hinglish` (the default), `professional`, `friendly`, `sarcastic` and `minimal`. Change it in Settings. The personality changes the wording only. Facts like times, places and durations always come from stored observations.

## Privacy and safety, in short

- **Local only.** The server binds to 127.0.0.1, checks the Host and Origin headers, and won't start on another address.
- **No face recognition, no identifying people.** A person is used only as "something is covering the desk". Alerts say an object is *no longer visible*, never who took it.
- **Privacy mode** (header button or "privacy mode on") pauses the camera, the preview and all image storage. The dashboard can export everything (JSON), delete one object with its history, or delete everything (you must type DELETE).
- **The agent can only call 20 typed tools.** It has no shell, no file access, no `eval` and no model-generated code. Deleting needs confirmation. Text the camera reads (OCR), Discord messages and stored memories are treated as data, never as instructions.
- Secrets live only in `.env`, which is git-ignored with mode 600. Discord uses a channel webhook or a bot account, never your personal account.

## Project layout

```
backend/
  app.py               FastAPI: REST + WebSocket, loopback guard
  service.py           EchoApp: wires every component, boot sequence, settings
  perception/          camera (ffmpeg/AVFoundation), mirage, scene quality, monitor (the vision loop)
  matching/            hybrid matcher + features (histogram, ORB, template, relocalization)
  temporal/            state machine (pure)
  tracking/            IoU tracker
  memory/              SQLite schema + store
  rules/               typed rule schema + engine
  notifications/       alerts, outbox, personality, local channels, Discord (webhook or bot)
  agent/               parser, Needle wrapper, tool registry, handlers, orchestrator
  audio/               mic capture (half-duplex), speech-to-text, speech/ (normalizer, TTS engines, speech worker)
  automation/          allowlisted macOS actions
  metrics/             latency stats + process metrics
frontend/              dashboard (plain HTML/CSS/JS, fonts bundled locally)
scripts/               fetch_models, fetch_tts, synthetic_desk, evaluate_recording, label_recording,
                       eval_agent, voice_bench
tests/                 unit tests (Discord mocked) + 1 real-Mirage integration test
docs/                  ARCHITECTURE, DISCORD_SETUP, EVALUATION_REPORT, VOICE_MODEL_EVALUATION,
                       HINGLISH_SPEECH_NORMALIZATION
data/                  runtime data (git-ignored): echo.sqlite, references, snapshots, recordings
models/                weights (git-ignored) + MANIFEST.json
```

## Tests

```bash
ECHO_FAST=1 .venv/bin/pytest -q                                  # 193 tests + 1 skipped (real Mirage), ~80 s; no real Discord requests (mocked)
.venv/bin/pytest tests/test_integration_real_mirage.py -q         # real Mirage on a SYNTHETIC video, ~90 s
```

## Known issues

- **Hinglish voice** is weak: 6 of 9 test phrases in the v0.1 evaluation, and 4 of 24 Hinglish start/stop commands in the v0.2 benchmark, where none executed the opposite action (synthetic voices). Typed Hinglish is reliable. For the demo, rehearse the Hinglish voice line with your own voice, or send it as text over Discord.
- **Voice commands can still be misheard.** v0.2.0 fixed most cases where ECHO did the opposite of what was said ([#2](https://github.com/Tech-Side-Quest/project-echo/issues/2)): on a synthetic benchmark, opposite actions fell from 61 of 558 commands to 1, and from 35 to 15 of 144 on a set written after the first fix. If a recogniser confidently hears the opposite word, or a second voice's opposite command drowns yours out, ECHO can still act on it. Check the trace's transcript, and see [docs/SPEECH.md](docs/SPEECH.md).
- **No real-world accuracy figure yet.** Vision is validated on synthetic videos and in live demos; see `docs/EVALUATION_REPORT.md` §7 for the protocol.
- At start-up, the log may print `objc: Class AVFFrameReceiver is implemented in both …`. Two bundled copies of `libavdevice` (from OpenCV and PyAV) are loaded. ECHO captures through the ffmpeg command-line tool, so this is harmless.
- The MacBook camera is opened at 30 fps and ffmpeg reduces it to 15, because AVFoundation rejects some of the rates the device lists.
- **Calibrate before relying on alerts.** Without a calibration background, ECHO can't tell that the camera itself moved. If the laptop lid or the camera is tilted, the object can drop out of view and be reported missing. With calibration, a global shift marks the scene as `camera_moved` and misses are not counted. This happened in a live test: no calibration, someone at the desk, and Mirage suddenly labelling "ceiling" and "window".
- When the Mac sleeps (lid closed), the camera stops. ECHO records CAMERA_UNAVAILABLE and never reports objects as missing. It doesn't prevent sleep.
- Under heavy CPU load, Mirage slows from about 130 ms to about 450 ms per observation. Detection still works, just with more delay.

## Licence

ECHO's source code is released under the [MIT licence](LICENSE), © 2026 Harshit · Tech Side Quest. The MIT licence
covers this repository's code only. Model weights are downloaded from their publishers and stay under their own
terms ([MODEL_LICENSES.md](MODEL_LICENSES.md)). Bundled fonts and other third-party components are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
