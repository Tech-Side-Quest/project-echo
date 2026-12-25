# PHANTOM bridge (Tech Side Quest EP.006)

ECHO can take voice commands from [PROJECT PHANTOM](https://github.com/Tech-Side-Quest/phantom)'s Fusion
Studio. PHANTOM watches the room, extracts the voice of the **one person selected in its camera view** (by a
click, a key, a pointing gesture or a raised palm) and sends ECHO finished utterances of that extracted audio.
ECHO runs its normal pipeline on them: speech recognition, the deterministic parser, Needle 3 and the validated
tool registry. Push-to-talk, typed commands and Discord are unchanged.

This is **attention routing, not authentication**. The bridge decides whose extracted speech ECHO listens to.
It does not identify anyone, and leakage of another voice into the extracted audio is possible (see
[Limits](#limits)).

Code: `backend/integrations/phantom.py`, the `/api/phantom/*` routes in `backend/app.py`, and the
`gate` / `require_wake` / `deny_channels` / `asr` arguments of `Orchestrator.handle_audio`.

## The contract

PHANTOM owns the **session** (a random id per Fusion session) and the **selection epoch** (a counter that goes
up every time the selected person changes). Every audio chunk, utterance and request carries both.

| Rule | Where | Test |
|---|---|---|
| An utterance is accepted only if its session and epoch are the current ones, checked **on arrival** | `PhantomBridge.why_not` | `test_stale_epoch_on_arrival_never_reaches_a_tool` |
| …and checked **again after transcription, before any tool is chosen**, so a selection change mid-transcription cannot act | `gate` in `handle_audio` | `test_selection_change_during_transcription_is_gated` |
| Ending the session mid-transcription also stops it | `PhantomBridge.end` | `test_session_end_during_transcription_is_gated` |
| A new epoch drops any pending "say yes to confirm", so the next person cannot confirm the previous person's request | `PhantomBridge.update` | `test_epoch_change_drops_a_pending_confirmation` |
| Routing pauses while PHANTOM reports the target as uncertain (occluded or lost face) | `ROUTABLE_STATES` | `test_uncertain_target_pauses_routing` |
| Hands-free speech must address ECHO by name in its **first three words** ("Echo, …", including Devanagari spellings); otherwise nothing else runs | `addressed_to_echo` | `test_hands_free_speech_needs_the_wake_word`, `test_wake_word_only_from_the_unselected_speaker_is_not_addressed` |
| A transcript that contains **both** a start and a stop phrase is never resolved by guessing: ECHO asks again | `parser.polarity` | `test_start_and_stop_in_one_transcript_never_acts`, `test_two_wake_words_with_opposite_commands_never_act` |
| Needle 3 is never followed into the **opposite** of a spoken start/stop verb | `STARTS` / `STOPS` in the orchestrator | `test_needle_is_never_followed_into_the_opposite_action` |
| PHANTOM input cannot **add** Discord to a watch rule unless the Fusion user enabled it | `deny_channels` | `test_phantom_input_cannot_add_discord_unless_enabled` |
| Transcription-only calls (interim captions, comparisons) never act | `PhantomBridge.transcribe` | `test_transcribe_only_never_acts` |
| Restarting a watch merges into the existing rule; stopping deletes that object's rules | `handlers.create_watch_rule` / `delete_watch_rule` | `test_restarting_monitoring_never_duplicates_and_stop_clears_it` |

All tests are in `tests/test_phantom_bridge.py`, `tests/test_command_reliability.py` and
`tests/test_ep006_routing_scenarios.py`. They stub speech recognition, so they check the routing contract, not
recognition accuracy.

## Endpoints (loopback only)

The existing Host and Origin checks apply. PHANTOM calls these from its server, never from a browser.

| Method and path | Body | Answer |
|---|---|---|
| `POST /api/phantom/attention` | `{session, epoch, track, method, state}` | the bridge state; `dropped_pending_confirmation` when the epoch changed |
| `POST /api/phantom/utterance` | `{session, epoch, track, pcm_b64, sample_rate: 16000, utterance_id, allow_discord?, asr?, require_wake?}` | `{routed, reason, transcript, stt_model, tool, ok, reply, trace, …}` |
| `POST /api/phantom/transcribe` | `{pcm_b64, sample_rate: 16000, fallback?, asr?}` | `{text, ms, label}` or `{busy: true}` (it never waits for the agent) |
| `POST /api/phantom/asr` | `{backend, preload?}` | preloads the named backend and frees optional ones that are no longer selected |
| `GET /api/phantom/state` | | attention, `speaking`, `phase` (read from the live trace), watch rules, installed speech backends |
| `POST /api/phantom/end` | `{session}` | clears the attention state and any pending confirmation |

Audio is 16 kHz mono float32, at most 15 s, finite samples only. It is never written to disk.

## Speech recognition backends

PHANTOM's Fusion Studio chooses which installed recogniser transcribes its utterances (`asr`). ECHO's own
push-to-talk path uses `ECHO_SPEECH` instead (Whisper small by default since v0.2.0; see [SPEECH.md](SPEECH.md)).

| Name | Model | Where it runs | Notes |
|---|---|---|---|
| `whistle` | Whistle (Cactus, 16.9 MB) | CPU | ECHO's original recogniser; English only. Watch-rule changes it hears are re-checked by Whisper small (v0.2.0) |
| `whisper-small` | faster-whisper small, int8 (483.5 MB `model.bin`) | CPU | installed by `setup.sh`. **PHANTOM Fusion's default**, and ECHO's push-to-talk default |
| `whisper-turbo` | Whisper large-v3-turbo, MLX fp16 (1,614 MB) | Apple GPU | optional: `pip install --no-deps -r requirements-turbo.txt` plus a one-time download (see that file). Best for Hindi, but it shares the GPU with PHANTOM's Falcon and slows PHANTOM's playback (measured in PHANTOM's `docs/EP006_ASR_RELIABILITY.md`) |

A requested backend that is not installed falls back to Whistle, and the trace says so.

## Testing without a camera, a microphone or Discord

```bash
.venv/bin/python scripts/phantom_harness.py --port 8766 --objects "spongebob,wallet"
```

The harness runs the real pipeline (real speech models, parser, Needle 3, tool registry, bridge) with a fresh
temporary data folder, no camera, no microphone, no Discord (its settings are removed from the environment) and
muted speech. Point PHANTOM at it with `PHANTOM_ECHO_URL=http://127.0.0.1:8766`.

`scripts/asr_bench.py` compares the recognisers on a synthetic command corpus (macOS voices). See its docstring.

## Limits

* **Leakage is not identity.** If the unselected person's command leaks into the selected person's extracted
  audio *and* the selected person says nothing, ECHO hears only the leaked command, with the wake word, and can
  act on it. The start/stop conflict rule and the first-three-words wake rule catch the common overlap cases;
  they cannot catch this one.
* **Needle can still act on a garbled transcript.** When the parser cannot read a transcript, Needle 3 acts at
  or above its execute threshold (0.5) if the object is registered and the choice does not contradict a spoken
  start/stop word. The reachable tools are ECHO's local, typed ones (no shell, files, payments or messages).
* **A rule that already had Discord keeps it.** `deny_channels` stops PHANTOM input from *adding* Discord; if a
  watch rule was created with Discord earlier, restarting it by voice keeps its channels.
* The wake word is a filter on recognised text, not a security boundary.
* **Start/stop mishearing** ([#2](https://github.com/Tech-Side-Quest/project-echo/issues/2), addressed in v0.2.0).
  Whistle transcribed "Echo, stop monitoring SpongeBob" as "Echo, start monitoring Spongebob" in PHANTOM's routing
  suite (synthetic voice, 3 of 3 runs), and ECHO created the rule. Since v0.2.0, a rule change heard by Whistle runs
  only if Whisper small reads the same action, and a watch verb without a clear start word asks again. A confident
  mishearing by the recogniser you choose, or a leaked opposite command that replaces the selected person's words,
  can still be acted on. Measurements: [SPEECH.md](SPEECH.md).
