# PROJECT ECHO: evaluation report

**Date:** 12 December 2026
**Hardware:** MacBook Air M4, 16 GB RAM, built-in MacBook Air camera
**Software:** `cactus-compute==4.3.1` (engine 4.2.2); model revisions as in `models/MANIFEST.json`

## What these numbers do and don't show

- **No real-world accuracy figure exists yet.** All scored vision numbers below come from **SYNTHETIC** videos: composited frames with exact ground truth and a visible "SYNTHETIC" stamp on every frame. They test the full pipeline end to end, using real Mirage inference, the real matcher, the real state machine and the real rules. They do **not** measure how well ECHO recognises *your* wallet on *your* desk under *your* lighting. A real-recording protocol is given at the end, and it hasn't been run yet.
- **Live runs are demonstrations, not accuracy.** On the real camera the full flow worked: enrol, find, create a Hinglish rule, list rules, report changes, report status, survive a restart. That shows the pieces connect. It says nothing about how often they succeed.
- **The speech numbers use synthetic speech.** macOS `say` voices (Samantha for English, Aman for Indian English and Hinglish) were played into the recogniser in place of a human. Real voices, room noise and a real microphone will do worse.
- **The match score is not a probability.** The dashboard shows it as a heuristic "match score" and never as a percentage confidence. Needle's confidence is the model's own calibrated output, and it is shown as-is.
- **Not measured:** thermals, battery or power draw, Discord delivery on a real server (the tests used a mock transport labelled MOCK), and accuracy over long periods (hours or days).

Raw results are in `docs/evaluation/*.json`. Every table below can be re-created with the commands in the last section.

## 1. Vision pipeline on synthetic desk videos

### Setup

There are two 72-second, 10 fps videos, made by `scripts/synthetic_desk.py`:

| Video | Background | Object |
|---|---|---|
| **procedural** | Drawn desk (wood grain, laptop, mug, notebook) | Drawn leather wallet |
| **photo** | Real desk photo | Real wallet photo (Wikimedia Commons). Both images are kept local and are git-ignored. |

Both videos follow the same scripted timeline:

| Time (s) | What happens | Truth label |
|---|---|---|
| 0–8 | Empty desk (the calibration background is captured at 2 s) | absent |
| 8–20 | Wallet at position A (enrolled at 10 s) | present |
| 20–26 | An arm covers the wallet | occluded |
| 26–34 | Wallet at A | present |
| 34–52 | Wallet removed | absent → expect **CONFIRMED_MISSING** |
| 52–62 | Wallet returns at position B | present → expect **REAPPEARED** |
| 62–72 | Wallet slides to position C (rotated 4°) | present → expect **MOVED** |

`scripts/evaluate_recording.py` runs `VisionMonitor.process()`, the same function the live loop uses, on frames from the file. It uses the live cadence: one observation per 1.0 s when idle and one per 0.3 s in a burst. Frame time comes from the frame index. Each observation is scored against the truth label for its time:

- **Agreement:** `found` when the truth is present, `absent` when the truth is absent. Occluded frames aren't scored for agreement; for them, the requirement is that ECHO says neither found nor absent.
- **Expectations:** whether the expected state was reached, and how long after the truth changed.
- **False CONFIRMED_MISSING:** a confirmed-missing alarm raised while the wallet was present or only covered.

### Results (all cues on: the configuration ECHO ships with)

| Video | Scored obs. | Agreement | Said "found" while absent | Said "absent" while present | Occluded handled | CONFIRMED_MISSING latency | REAPPEARED latency | MOVED latency | False CONFIRMED_MISSING |
|---|---|---|---|---|---|---|---|---|---|
| procedural | 145 | **0.993** | 0 | 1 | 19/19 | 8.1 s | 1.4 s | 1.4 s | **0** |
| photo | 145 | **1.000** | 0 | 0 | 19/19 | 8.1 s | 1.4 s | 1.4 s | **0** |

The **8.1 s missing latency is by design.** CONFIRMED_MISSING needs ≥ 6 valid misses *and* ≥ 8 s since the first miss, so the result is the configured wait plus one observation. It is not detection lag. Lowering `confirm_missing_s` makes alerts faster and raises the risk of false alarms. This trade-off has not been measured on real data.

Mirage averaged 136 ms (procedural) and 127 ms (photo) per observation when these runs had the CPU largely to themselves. Both videos were re-run after the MOVED fix described below, alongside the live app and the test suite. Every accuracy figure above was identical; Mirage time rose to 371 ms and 613 ms from CPU contention. The JSON files hold these re-runs.

**Live regression found while writing this report.** On the real camera, a stationary tall bottle produced a MOVED event every few seconds. Mirage alternately boxed its upper and lower parts, and once matched a "door" box five times the bottle's size. Since then, a move needs a match scoring ≥ 0.7 whose box overlaps the old box by no more than 30 %, and Mirage candidates more than about 3× off the enrolled size are ignored. `tests/test_state_machine.py::test_weak_or_overlapping_matches_are_not_moves` replays the exact boxes from that run. This shows why synthetic tests aren't enough: the synthetic wallet is flat and is boxed consistently. A few minutes after the restart, the same uncalibrated live setup reported the bottle CONFIRMED_MISSING while a person was at the desk. Around that moment Mirage labelled regions "ceiling", "window" and "framed picture", which suggests the camera view changed. Without a calibration background ECHO can't flag `camera_moved`, so those misses counted. Whether the bottle had really been removed was not recorded, so this event is unresolved, not scored.

### Ablations: which cues matter

The same videos and pipeline, with parts of the matcher turned off. These runs were made before the MOVED and size gates were added. The gates change only when a move is accepted and which Mirage boxes are considered, so the conclusions below still hold, but individual MOVED latencies might differ slightly. Mirage times in these runs (330–410 ms) are **not comparable**: these runs overlapped with the live app and with each other.

| Run | Cues on | Agreement | Said "absent" while present | MISSING | REAPPEARED | MOVED | False alarms |
|---|---|---|---|---|---|---|---|
| procedural, all cues | everything | 0.993 | 1 | ✓ 8.1 s | ✓ 1.4 s | ✓ 1.4 s | 0 |
| procedural, no background reference | everything except the empty-desk image | 1.000 | 0 | ✓ 8.1 s | ✓ 1.4 s | ✓ 1.1 s | 0 |
| procedural, **detection cues only** | histogram, ORB, size, label, continuity | 0.556 | 0 | ✗ | ✗ | ✓ 0.9 s | 0 |
| photo, all cues | everything | 1.000 | 0 | ✓ 8.1 s | ✓ 1.4 s | ✓ 1.4 s | 0 |
| photo, no background reference | everything except the empty-desk image | 1.000 | 0 | ✓ 8.1 s | ✓ 1.4 s | ✓ 1.4 s | 0 |
| photo, **no relocalization** | all except whole-frame keypoint search | 0.669 | 48 | ✓ 8.1 s | ✗ | ✗ | 0 |
| photo, no relocalization, no anchor | detection cues + background | 0.337 | 67 | ✗ | ✗ | ✗ | 0 |
| photo, **detection cues only** | histogram, ORB, size, label, continuity | 0.011 | 0 | ✗ | ✗ | ✗ | 0 |
| procedural, slow cadence (2 s idle / 1 s burst) | everything | 0.979 (n = 47) | 1 | ✓ 8.0 s | ✓ 3.0 s | ✓ 3.0 s | 0 |

**What the ablations show:**

- **A generic detector alone can't run this agent.** On the photo video, matching Mirage's boxes found the real wallet photo in only 2 of 184 observations. With detection cues only, ECHO stayed "uncertain" almost the whole time. That is safe, with no false alarms, but useless: no alert ever fired. On the procedural video Mirage boxes the wallet often, but with detection cues only, ECHO can't tell an empty spot from a covered one. All 32 absent observations came out "uncertain", so CONFIRMED_MISSING never fired.
- **The anchor template is what keeps a stationary object confirmed** when Mirage gives no box. Removing it took the photo run from 0.669 to 0.337 agreement and ECHO never reached PRESENT.
- **Whole-frame keypoint relocalization is what finds the object at a new spot.** Without it, the photo wallet was "absent" at positions B and C for 48 observations, and REAPPEARED and MOVED were missed. With it, the wallet was found at B with 42 RANSAC inliers and at C with 117, with zero false matches on the empty desk. The search takes about 50 ms when it runs, which is only after the cheaper cues fail.
- **The background reference didn't change these results.** The anchor and relocalization cues covered for it. Its intended job is lighting and "covered versus empty" robustness, which these videos don't stress. That is untested, not proven.
- **Slower cadence halves the CPU load** (52 observations instead of 164), keeps the missing alert at about 8 s, and delays REAPPEARED and MOVED to 3 s.
- **Across all nine runs there were zero false CONFIRMED_MISSING alarms.** When cues were missing, the failure was always *missed* alerts, never false ones. The state machine is conservative by construction: misses under degraded scene quality, and "uncertain" or "occluded" results, never count toward missing.

### Limits of the synthetic test

- The background is static, the camera never moves, lighting drift is mild, and an "arm" is a drawn shape.
- There is one object and one desk.
- Real desks add clutter, other wallets, reflections, auto-exposure jumps and people moving through the frame.
- The relocalization thresholds were tuned on the photo video. The procedural video wasn't used for tuning but shares the same generator. These results are therefore an integration test of the pipeline, not a held-out accuracy estimate.

## 2. Agent routing: text to tool call

`scripts/eval_agent.py` sends typed phrases through each routing policy and checks the tool and object it picks. Two phrase sets:

- **Tuning set (46 phrases, English and Hinglish).** The parser was developed against these, so its score here is optimistic by construction.
- **Held-out set (22 phrases).** Written after tuning and **never used to change the parser or the Needle thresholds.** This is the number to quote.

A "wrong action" means a tool would have run with the wrong tool or object. "No action" means ECHO asked for clarification, or offered a "did you mean …?" confirmation, when a tool was expected.

| Policy | Held-out (22) | Wrong actions | No action when one was expected | Tuning set (46) |
|---|---|---|---|---|
| parser only | **77.3 %** | 1 | 4 | 100 % |
| Needle only | 27.3 % | 0 | 16 | 19.6 % (4 wrong) |
| **parser first, then Needle** (default) | **77.3 %** | 1 | 4 | 100 % |
| Needle first, then parser | 77.3 % | 1 | 4 | 91.3 % (4 wrong) |

Latency:

| Router | Average | p95 |
|---|---|---|
| Needle 3 | 86 ms (held-out), 131 ms (tuning) | 191–193 ms |
| Parser | 0.06–0.16 ms | — |

### Why the default is parser-first

On the held-out set, parser-first and Needle-first score the same. On the tuning set, Needle-first made **4 wrong actions**: it ran `list_watch_rules` at confidence 0.58–0.73 for requests that meant something else. Parser-first never lets Needle override a phrase the parser understood. Needle only gets a say when the parser abstains, and then only acts at a calibrated confidence ≥ 0.5. Between 0.1 and 0.5 it shows a "did you mean …?" confirmation.

### Held-out failures

| Phrase | Expected | What happened |
|---|---|---|
| "learn this one as my charger" | register `charger` | **Wrong action:** the parser proposed enrolling an object named "one as my charger". The enrollment step shows this name and waits for a yes before saving anything, but it still counts as wrong. |
| "have you seen my headphones anywhere" | find headphones | No action: the parser abstained; Needle suggested `list_watch_rules` (0.40), as a confirmation, not executed |
| "what time did you last spot my keys" | last seen: keys | No action: Needle **correctly** suggested `get_last_seen` (0.27), but below the execute threshold, so it was offered as a confirmation |
| "ping me on discord if someone takes my wallet" | watch wallet | No action: Needle **correctly** suggested `create_watch_rule` (0.10), offered as a confirmation |
| "did anything disappear today" | scene changes | No action: Needle suggested `list_watch_rules` (0.49), as a confirmation |

All five "clarify or refuse" probes were handled correctly: "where is my umbrella" (not registered), "order me a pizza", "post my desk picture on instagram", "disable every alert", and "mera charger kidhar hai" (not registered). None of them led to an executed tool.

## 3. Speech recognition: synthetic speech

`scripts/eval_agent.py` (unless `--skip-voice`) generates each phrase with macOS `say`, resamples it to 16 kHz, and passes it to the same `handle_audio` path the microphone uses (Whistle first, then the Hinglish fallback).

| Set | Voice | Correct tool and object | Whistle average | Hinglish fallback used | Fallback average |
|---|---|---|---|---|---|
| English, 25 phrases | Samantha (US) | **25/25** | 38 ms | 0 | — |
| English, 25 phrases | Aman (Indian English) | **23/25** | 42 ms | 0 | — |
| Hinglish, 9 phrases | Aman | **6/9** | 57 ms | 5 | 2.39 s |

The failures:

| Spoken | Recognised as | Model |
|---|---|---|
| "pause the wallet rule for 10 minutes" | "Podges the wallet rule…" | Whistle |
| "are you still watching" | "Here you still watching" | Whistle |
| "mere headphones pe nazar rakhna" | "मेरे हेடफोंस पे नजर रखना" | Whisper. It wrote Devanagari with a stray Tamil letter, which the parser didn't match. |
| "aaj desk pe kya badla" | "Arch despite Kabadla." | Whistle. The fallback wasn't tried, because the parser read the Whistle text as a question with no tool. |
| "ye mera wallet hai yaad rakho" | "Yamira volate heyyadrako." | Whistle, same reason |

**Reading:** English voice commands are reliable on synthetic speech. Hinglish voice is the weakest part of ECHO. Whistle is an English model, and the Whisper-small fallback costs about 2.4 s and sometimes switches script. **Typed Hinglish (dashboard or Discord) is handled by the parser directly and doesn't depend on speech recognition.** For the demo, the Hinglish rule should be sent by Discord text or typed, or rehearsed by voice until it works for your own voice.

## 4. Live performance (real camera, MacBook Air M4)

Sampled every 2 s for 60 s from `/api/metrics`, while ECHO was running on the built-in camera with one enrolled object and no other heavy processes:

| Metric | Median | Range |
|---|---|---|
| Camera capture | 14.8 fps | 14.5–15.7 |
| Mirage per observation (960 px) | **127 ms** | 104–225 |
| Matching, all enrolled objects | 20 ms | 9–84 |
| Frame age when Mirage starts | 38 ms | 3–71 |
| Result age (frame captured → result ready) | **212 ms** | 131–307 |
| Observations per second | 1.0 (idle) | up to 3.3 in burst |
| Process RSS | 224 MB | 221–224 |
| Process CPU (100 % = one core) | 60 % | 49–329 % (spikes during bursts) |

While the evaluation runs above were sharing the CPU, Mirage rose to a median of 476 ms (p95 695 ms). ECHO slows down under load but keeps working.

Agent-side timings come from the evaluations in sections 2 and 3: Whistle 38–57 ms per utterance, parser about 0.1 ms, Needle 86–131 ms when consulted, Whisper-small fallback about 2.4 s. The 7 tool calls recorded in the live database took 1.8 ms on average to execute (max 5.5 ms). Spoken replies via `say` add their own speaking time, which wasn't measured separately.

The dashboard draws each box at the position Mirage reported for its frame, and states that frame's age ("BOXES FROM X ms BEFORE THIS FRAME"). Boxes are never interpolated or predicted to look smoother.

## 5. Automated tests

`ECHO_FAST=1 .venv/bin/pytest -q` gives **49 passed** in about 13 s, covering:

| Area | What is tested |
|---|---|
| State machine | Presence needs 3 hits; weak or overlapping matches are not moves (regression from a live run); one miss is never a disappearance; missing needs misses *and* time; degraded-quality absence isn't trusted; occlusion resets the timer; reappearance and move confirmation; camera failure draws no conclusion; conservative restart |
| Rules | Unknown fields and bad targets rejected; once-per-episode firing across engine restarts; cooldown and pause; minimum absence (cancelled if the object returns); low-confidence alerts only when enabled; other objects don't trigger |
| Outbox and alerts | Stored before send; retry with backoff; non-retryable failures; stale-alert expiry; channel suppression |
| Agent security | No shell, file or code tools; extra or bad arguments rejected; remote (Discord) permissions; consequential tools need confirmation; privacy mode blocks camera tools; the parser never acts on unknown objects or injection phrasing; OCR or memory text can't issue commands |
| Memory and privacy | Privacy mode stops image storage; deleting an object removes everything about it; snapshot paths can't escape the data folder; restart persistence; clear-all |
| Monitor pipeline | A FakeMirage labelled SYNTHETIC drives enrollment, missing and reappeared |
| Audio, Discord and web | Self-echo guard; a mock Discord transport labelled MOCK (authorisation and delivery states); the Host and Origin guard |

`test_integration_real_mirage.py` (real Mirage on the synthetic video) passes in about 94 s.

## 6. How to reproduce

```bash
.venv/bin/python scripts/synthetic_desk.py                                     # procedural video + truth
.venv/bin/python scripts/synthetic_desk.py --background <desk.jpg> --object <wallet.jpg> --out data/recordings/synthetic_photo.mp4
.venv/bin/python scripts/evaluate_recording.py data/recordings/synthetic_desk.mp4 --out docs/evaluation/synthetic_procedural.json
.venv/bin/python scripts/evaluate_recording.py data/recordings/synthetic_photo.mp4 --backends histogram,orb,size,label,continuity,anchor,background \
    --out docs/evaluation/ablation_photo_no_relocate.json                      # one ablation
.venv/bin/python scripts/eval_agent.py              # text routing (tuning + held-out) and the TTS-proxy speech run
.venv/bin/python scripts/eval_agent.py --skip-voice # text routing only
ECHO_FAST=1 .venv/bin/pytest -q && .venv/bin/pytest tests/test_integration_real_mirage.py -q
```

Run evaluations with the live app stopped if you want clean latency numbers.

## 7. Next step: a real-world accuracy protocol (not yet run)

To get a real accuracy figure for *your* wallet and desk:

1. Record 5 clips of 2–3 minutes each with the actual camera and desk. Vary the conditions across clips:
   - daylight;
   - evening lamp;
   - a cluttered desk;
   - a similar-looking second wallet in view;
   - a hand passing over the wallet.

   Each clip should include: wallet present, covered by a hand for 5–10 s, removed for at least 20 s, returned to a different spot, and nudged a few centimetres. Save the clips in `data/recordings/` (git-ignored, because the clips show your room).
2. `scripts/label_recording.py <clip> --object wallet` writes a truth template. Use `--frames 5,30,…` to export frames with a 10 % grid for reading box coordinates. A person watching the clip fills in the segments and expected transitions; nothing is auto-labelled. Check the result with `--validate`.
3. `scripts/evaluate_recording.py <clip>` for each clip. Report per-clip and pooled values: agreement, missed alerts, **false alerts per hour**, and latencies. Report the worst clip as well as the average.
4. Keep these clips for later regression runs. Don't tune thresholds on them and then report the same clips as accuracy; hold out at least 2 clips.

Until this is done, describe ECHO's vision accuracy as "works end-to-end on synthetic tests and in live demos; real-world accuracy not yet measured".
