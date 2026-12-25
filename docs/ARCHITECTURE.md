# PROJECT ECHO: architecture

ECHO is one local Python process (FastAPI plus worker threads) on a MacBook Air M4. It watches the desk through the webcam and keeps a SQLite record of the objects you enrolled. It answers voice, dashboard and Discord requests by calling a fixed set of typed tools.

All model inference runs on the laptop:

| Model | Job | Size |
|---|---|---|
| Mirage | Vision | 21.6 MB |
| Whistle | Speech-to-text, optional low-latency mode | 16.9 MB |
| Needle 3 | Tool calling | 35.3 MB |
| faster-whisper small | Speech-to-text, default for voice commands (English + Hinglish) | 483.5 MB |

The only network traffic is the optional Discord bot. Pinned revisions and SHA-256 hashes are in `models/MANIFEST.json`.

```
                    ┌──────────────── one process: python -m backend.app (127.0.0.1:8765) ────────────────┐
 webcam ─ ffmpeg ─▶ Camera ─▶ VisionMonitor ─▶ Mirage.describe ─▶ HybridMatcher ─▶ ObjectStateMachine     │
 (AVFoundation)    (thread)   (adaptive loop)   (21.6 MB model)    (per object)      (pure, per object)     │
                                  │                                                     │ transitions     │
                                  ├── observations / snapshots / events ──▶ SQLite ◀────┘                 │
                                  │                                          ▲                            │
                                  └──▶ RuleEngine.on_event ── fire ──▶ AlertService ─▶ Outbox ─┬─ local (macOS notification)
                                                                                     (stored  ├─ voice  (local TTS, half-duplex)
 mic ─▶ AudioCapture (PTT/VAD, RAM only) ─▶ ASR ─▶ Parser ─────┐                     first)   └─ Discord bot (own thread+loop)
                                      (Whisper small default) ─┤                                          │
 dashboard text / Discord slash cmd ───────────────────────────┼─▶ Orchestrator ─▶ Needle (only if        │
                                                               │                    parser abstains)      │
                                                               └─────▶ ToolRegistry.execute ─▶ Handlers ─┘
                                                                       (validate → permit → confirm → run)
 browser ◀── WebSocket /ws (bus topics: frame, perception, trace, event, notification, metrics, …) ──────┘
```

## Process and threads

| Thread | Source | Job |
|---|---|---|
| HTTP and WebSocket | `backend/app.py` (uvicorn) | REST API, static dashboard, bus → WebSocket fan-out |
| boot | `service.py::_boot` | Verify model hashes, then load Mirage and objects, then start camera, Whistle, Needle, mic, Discord, and warm up the Whisper fallback, in that order. The dashboard is usable while this runs. |
| camera | `perception/camera.py` | ffmpeg subprocess producing raw BGR; keeps only the latest frame |
| camera watchdog | `perception/camera.py` | Restarts ffmpeg with backoff when frames stop (unplug, sleep/wake) |
| vision | `perception/monitor.py::_run` | Adaptive observation loop |
| outbox | `notifications/outbox.py` | Delivers stored notifications; retries with bounded exponential backoff |
| discord | `notifications/discord_bot.py` | Its own asyncio loop; reconnects after network loss |
| ticker | `service.py::_ticker` | Time-based rule checks (scheduled rules, camera failure) and hourly snapshot retention |
| preview / metrics | `service.py` | JPEG preview only while a browser is connected and privacy is off; metrics once a second |
| speech | `audio/speech/service.py` | One worker: normalize → synthesize sentence by sentence (local neural TTS or macOS `say`) → play. Alerts queue, replies cancel, nothing overlaps. Drives the half-duplex mic gate. See docs/VOICE_MODEL_EVALUATION.md |

There is one rule for sharing state: SQLite is the source of truth, and the in-process `Bus` (`core/bus.py`) only pushes notifications to the UI. Every component can be rebuilt from the database after a restart.

## Perception: what happens to one observed frame

`VisionMonitor.process(frame, now)` is deterministic. The live loop and `scripts/evaluate_recording.py` call the same function, so offline scores measure the real code path.

1. **Scene check** (`perception/scene.py`). Brightness, the fraction of desk pixels that changed, and global shift against the calibration background give a quality of `ok`, `dark`, `lighting_change`, `camera_moved` or `heavy_motion`. When quality is degraded, misses are **not counted** as evidence of absence.
2. **Cadence.** Idle is one observation per 1.0 s. Burst is one per 0.3 s, held for 6 s after motion above 2 % of desk pixels or while any object is uncertain. ECHO never runs Mirage on every frame: there is no benefit for a desk, and it would waste power.
3. **Mirage** (`perception/mirage.py`). The frame is resized to 960 px on its long side. One `describe()` call returns labelled boxes, scores and masks. The time of the call is recorded.
4. **Tracker** (`tracking/tracker.py`). IoU tracks across observations give the matcher a continuity cue.
5. **Hybrid matcher** (`matching/matcher.py`), run for each enrolled object. A generic label like "wallet" can't tell *your* wallet from another one, so these cues are fused:

   | Cue | What it measures |
   |---|---|
   | Colour histogram | HSV correlation against the reference crops |
   | ORB keypoints | Ratio-tested matches against the reference crops |
   | Size | Box area against the enrolled area |
   | Label family | Mirage's label against the label recorded at enrollment |
   | Continuity | IoU with the last confirmed box |
   | Anchor template | NCC of the remembered patch at the last location; catches "Mirage gave no box but it's still there" |
   | Background NCC | Patch against the empty-desk calibration image; tells "now empty" apart from "covered" |
   | Relocalization | Tiled ORB plus a RANSAC homography over the whole frame against the reference crops. Finds the object at a new spot when Mirage gives no box. It needs ≥ 12 inliers, ≥ 25 % of good matches, a convex projected outline and a plausible area, and the box must be inside the desk region and outside exclusion zones. |

   Mirage boxes more than about 3× larger or smaller than the enrolled object are skipped: at a fixed camera distance they can't be the same object.

   The result is `found`, `absent`, `occluded` or `uncertain`, with a fused score, the method used and a one-line reason. **The fused score is a heuristic agreement score, not a probability.** The UI shows it as "match score", never as a percentage confidence.
6. **State machine** (`temporal/state_machine.py`). A pure class with no I/O; the defaults are in `config.py::StateSettings`.

   | Transition | Condition |
   |---|---|
   | ENROLLED or UNKNOWN → PRESENT | 3 hits |
   | PRESENT → MISSING_CANDIDATE | 3 consecutive valid misses at the last location |
   | MISSING_CANDIDATE → CONFIRMED_MISSING | ≥ 6 misses **and** ≥ 8 s since the first miss; opens an *episode id* |
   | → OCCLUSION_POSSIBLE | A person or object covers the last location. Not evidence of removal. Covered observations under a usable view still count as *not visible*. After the same 6 observations / 8 s, the object is reported as not visible: an `object_missing` event with `cause: occlusion`. The state stays OCCLUSION_POSSIBLE. |
   | Incident | Covered and empty observations share one incident clock and one episode id. "Covered, then taken away" alerts once (`already_reported`). The incident ends with REAPPEARED; the next disappearance is a new episode, subject to the rule's cooldown. `removal_evidence` is true only when the empty desk is visible where the object was. |
   | → ENROLLED (reacquire) | On a camera switch or a re-enrollment, positions, anchor patches and open incidents from the old view are dropped. The object must be seen again before any absence is concluded. |
   | → REAPPEARED | 3 hits after CONFIRMED_MISSING |
   | → MOVED | Box centre moves more than 0.08 (normalised frame coordinates) or changes zone, for 2 hits. Only matches scoring ≥ 0.7 whose box overlaps the old box by ≤ 30 % count: a weak match may be another object, and an overlapping box is usually the same object boxed differently. |
   | → CAMERA_UNAVAILABLE | No frames for > 3 s; never treated as "missing". When frames return, the object goes to UNKNOWN and is revalidated (a CONFIRMED_MISSING object stays CONFIRMED_MISSING until it is seen). |
7. **Persistence** (`memory/store.py`). An observation row is written on a status change, on movement, or as a 5 s heartbeat. Each transition becomes a `transitions` row plus an `events` row with the reason, the input label (`LIVE CAMERA` or `RECORDED FILE · name`), and before/after evidence crops. Crops of the object region are stored, not full frames. Privacy mode stops all image storage.

People: Mirage's `person` label is used only for occlusion reasoning and for a "someone returned to the desk" event. **There is no face recognition, no identity and no biometric data.** Alerts never name or blame a person. A spoken "लगता है कोई ले गया" ("looks like someone took it") is used only with visual removal evidence, never for a covered object.

**Camera switching** (`EchoApp.start_camera`). Devices are enumerated fresh from AVFoundation on every REFRESH; nothing is hardcoded. Switching works like this:
1. Monitoring is suspended and the old ffmpeg process is released. That deliberate stop is not a camera failure.
2. The new camera is opened by name, and ECHO waits for its first frames.
3. The old view's boxes and tracks are cleared, and objects are reacquired.
4. The calibration saved for *that* camera is applied.
5. Monitoring resumes after a short warm-up. Frames older than 2.5 s are skipped. Models are not reloaded.

A requested camera that is not connected is refused, never substituted. A camera that disconnects is retried by the existing watchdog under the same name.

## Memory: SQLite schema

The schema is in `memory/db.py`; the database is `data/echo.sqlite` and is git-ignored.

| Table | Holds |
|---|---|
| `objects`, `object_aliases`, `reference_images` | Enrolled objects, names and alias names, and the reference crops (with their path, box and kind) |
| `observations` | Per-observation evidence: status, box, Mirage label and score, match score, method, quality, zone, nearby objects |
| `transitions`, `events` | State changes and the human-readable timeline |
| `snapshots` | Paths of sighting and evidence crops, with a retention period |
| `rules`, `rule_triggers` | Typed rules; `UNIQUE(rule_id, episode)` is how an alert fires only once per episode |
| `notifications` | The outbox: every alert is stored **before** any attempt to send it |
| `tool_calls`, `audit_log` | Every tool call with its trace, and security-relevant actions such as rejections and deletions |
| `settings`, `cameras`, `calibration_profiles`, `zones` | Persistent configuration |

Answers about the past ("when did I last see…", "what changed today") are SQL queries over these rows. If there is no row, ECHO says it has no record. It never makes one up.

## Agent: from words to a tool call

```
VOICE INPUT ─▶ TRANSCRIPT ─▶ TOOL SELECTION ─▶ VALIDATED ARGUMENTS ─▶ EXECUTION ─▶ RESULT
```

The six steps are emitted as `trace` events and drawn on the dashboard.

- **Audio** (`audio/capture.py`). Push-to-talk (button or space bar), or voice activity detection with the "Echo …" wake phrase when the `hands_free` setting is on (off by default). Samples stay in RAM and are discarded after transcription. Raw audio is never written to disk.
- **Half-duplex.** From the moment speech is queued until playback ends (plus a 0.45 s tail), microphone blocks are dropped, whichever TTS engine is active. The orchestrator also ignores any transcript that matches ECHO's own last reply (similarity > 0.6 within 4 s).
- **Speech-to-text** (`audio/stt.py`, [SPEECH.md](SPEECH.md)). Since v0.2.0, push-to-talk uses local faster-whisper small with `language="hi"` and a Hinglish prompt (`ECHO_SPEECH=whisper-small`). With `ECHO_SPEECH=whistle`, Whistle (English, about 14 ms) runs first; if the parser can't map its text to a command, the same samples go to Whisper small, and a watch-rule change Whistle heard runs only if Whisper small reads the same action.
- **Routing** (`agent/orchestrator.py`, `agent/parser.py`, `agent/needle.py`). The default is **parser-first**, chosen by measurement (see `EVALUATION_REPORT.md`):
  1. A deterministic English and Hinglish parser handles known phrasings in about 0.1 ms.
  2. When it abstains, Needle 3 proposes a call. A proposal with confidence ≥ 0.5 runs; 0.1–0.5 becomes a "did you mean …?" confirmation; below 0.1 it is refused.
  3. A Needle call naming an object that isn't registered is rejected.
- **Tool registry** (`agent/tools.py`). This is the single gate for every caller:
  1. pydantic schema with `extra="forbid"`;
  2. remote permission (some tools aren't available from Discord);
  3. privacy mode;
  4. confirmation tokens for consequential actions (`delete_object_memory`, and any Needle proposal below the execute threshold). Tokens expire after 120 s and are accepted only from the interface that asked. Deleting *all* data from the dashboard additionally requires typing `DELETE`.

  There are 20 tools. **None of them runs a shell, a file path, `eval`, or model-generated code.**
- **Untrusted text.** Transcripts, Discord messages, Mirage's OCR text and stored memories are treated as data. The parser refuses injection phrasing ("ignore … instructions") and bulk-destructive or publish-everywhere requests before routing.

## Rules and notifications

- **Rules** (`rules/schema.py`, `rules/engine.py`). Typed pydantic models. Conditions are a closed enum: `object_missing`, `object_reappeared`, `object_moved`, `occlusion_prolonged`, `zone_new_object`, `camera_failure`, `person_returned`. Each rule has channels, a minimum absence, a schedule, an expiry, a cooldown and an hourly limit. Evaluation is plain Python comparisons. The rule's decision is recorded in `rule_triggers`, including the reason when it was suppressed.
- **Alerts** (`notifications/alerts.py`). Facts are read from stored rows only: the time last seen, how long it has been absent, the zone, nearby objects and the match score. The personality (`notifications/personality.py`: professional, friendly, hinglish, sarcastic, minimal) changes only the wording; the facts stay the same. One outbox item is made per channel, with dedupe key `rule:episode:channel`. Items for disabled channels are recorded as suppressed rather than sent.
- **Outbox** (`notifications/outbox.py`). Statuses are `pending`, `delivered`, `failed`, `expired` and `suppressed`. Before sending, it checks whether the item is stale ("the wallet is visible again") or older than `alert_max_age_s`, and expires it if so instead of replaying old alarms. Discord marks an item `delivered` only after it receives a real message id.
- **Discord** (`notifications/discord_bot.py`). A bot account with guild-scoped slash commands and the non-privileged intents only. Commands are accepted only from an allowlisted user id, the configured guild, and the configured channels. Messages are text by default; evidence crops and `/snapshot` are opt-in settings. See `DISCORD_SETUP.md`.
- **Automation** (`automation/actions.py`). Four allowlisted actions with fixed argv and no user-controlled script text: `open_obsidian`, `start_timer`, `pause_music` (only if Music is already running), `show_reminder`. Each one is audited.

## Web server and dashboard

- `backend/app.py` binds to **127.0.0.1 only** and refuses to start on any other host. Middleware rejects requests whose `Host` isn't loopback (a guard against DNS rebinding), and state-changing requests from a foreign `Origin`. There is no tunnel and no port forwarding.
- `frontend/` is plain HTML, CSS and JS, with no build step and the fonts bundled locally. The panels are Live View, Object Memory, Agent, Watch Rules, Events, Notifications and Performance. **Presentation mode** moves the same live panels into a 1920×1080 or 1080×1920 stage with the Reels safe area (top 230, bottom 440, left 85, right 205) and 9 stages. Nothing in presentation mode is mocked.
- The overlay draws Mirage boxes from the observation they came from. The HUD states their age ("BOXES FROM X ms BEFORE THIS FRAME") instead of interpolating them to look smooth.

## Configuration and data paths

| What | Where |
|---|---|
| Defaults | `backend/config.py` (dataclasses). Settings changed in the dashboard persist in the `settings` table. |
| Secrets | `.env` (git-ignored, mode 600). `.env.example` holds placeholders only. |
| Models | `models/` (git-ignored weights, committed `MANIFEST.json`) |
| Runtime data | `data/` (git-ignored): database, reference crops, evidence crops, recordings |
| Export and delete | `/api/export` (JSON of everything), `DELETE /api/objects/{id}` (one object and its rules), `/api/privacy/delete` (`snapshots`, `events`, or `all` with `confirm: "DELETE"`) |

## Failure behaviour

| Failure | Behaviour |
|---|---|
| Camera unplugged, or lid closed and the Mac asleep | CAMERA_UNAVAILABLE event, never MISSING. The watchdog restarts ffmpeg; after reconnection objects go through UNKNOWN and are re-confirmed. |
| No internet | Everything works except Discord. Discord items stay `pending` and retry, then expire if stale. |
| Model file missing or hash mismatch | `start.sh` refuses to start and tells you to run `./setup.sh` |
| Whisper fallback unavailable (`ECHO_HINGLISH_FALLBACK=off` or not downloaded) | English voice works; Hinglish requests can still be typed, since the parser understands typed Hinglish |
| Restart | Objects, rules, history and pending notifications are reloaded from SQLite. Object states start as UNKNOWN and are re-confirmed from new observations; they are never assumed. |
