# Changelog

## v0.2.0: PHANTOM integration and command reliability (2026-12-26, experimental)

*Small models. Massive possibilities.* ECHO's half of Tech Side Quest EP.006, Programmable Attention.

* **PHANTOM bridge** ([#1](https://github.com/Tech-Side-Quest/project-echo/pull/1)): ECHO takes voice commands from
  [PHANTOM](https://github.com/Tech-Side-Quest/phantom) Fusion Studio. Only the selected person's finished,
  epoch-tagged utterances are accepted; the epoch is checked again after transcription. Loopback only. Contract in
  [docs/PHANTOM_BRIDGE.md](docs/PHANTOM_BRIDGE.md). Selection is attention routing, not authentication.
* **Selectable speech recognition:** Whistle, Whisper small (CPU) and, optionally, Whisper large-v3-turbo (MLX,
  Apple GPU; [requirements-turbo.txt](requirements-turbo.txt)).
* **Start/stop reliability** ([#2](https://github.com/Tech-Side-Quest/project-echo/issues/2)): ECHO could perform the
  opposite of what was said, for example creating a watch rule when told to stop. Details and before/after numbers
  in [docs/SPEECH.md](docs/SPEECH.md).
  * Push-to-talk now uses **Whisper small by default** (`ECHO_SPEECH=whisper-small`). Whistle remains available as a
    low-latency mode (`ECHO_SPEECH=whistle`); in that mode a watch-rule change is acted on only when Whisper small
    reads the same action on the same object, and otherwise ECHO asks again.
  * The parser needs positive evidence of "start" before it creates a rule: an explicit start phrase, or a watch verb
    at the start of the command ("watch my wallet"). A watch verb after a garbled word ("quiz watching my wallet") or
    later in the sentence ("and watch on my phone") gets a clarifying question instead of a new rule. "Anymore" /
    "no more" without a negation also asks. New stop phrasings: end, turn off, switch off, disable, "no need to".
  * A rule change whose transcript contains the wake word twice (a second voice's command leaking in, or the
    recogniser looping) asks again. "Stop watching" without an object asks which rule; it used to delete the only
    rule, which on a fresh install is the built-in camera-failure alert.
  * Measured on synthetic voices: opposite actions fell from 61 to 1 of 558 commands, and from 35 to 15 of 144 on a
    validation set written after the first fix (5 with the last safeguard, added after seeing that set).
  * Hands-free (PHANTOM) speech needs the wake word "Echo" in its first three words. An utterance containing both
    start and stop always asks again, and Needle 3 is never followed into the opposite of a spoken start/stop word.
* **Parser:** inflected and natural watch/stop phrasings, "protect" and "guard" verbs, Hinglish forms and the
  Devanagari words multilingual Whisper writes. "Create" merges into an existing rule for the same object.
* **Licensing:** MIT licence for ECHO's own code ([LICENSE](LICENSE)); [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md);
  [MODEL_LICENSES.md](MODEL_LICENSES.md) rechecked. The Hima voice, whose licence states no terms, is no longer
  downloaded by default: `./setup.sh` installs no neural voice unless you ask (`ECHO_TTS_ENGINES=hima_mlx` or
  `kokoro`), and ECHO speaks with macOS `say` otherwise. An existing Hima install keeps working.
* **Testing:** headless harness (`scripts/phantom_harness.py`: temporary data, no camera, microphone or Discord),
  adversarial routing scenarios, `scripts/asr_bench.py`, `scripts/polarity_bench.py`, and a GitHub Actions workflow
  on a hosted Apple Silicon runner (unit tests only, no model weights, no Discord).

Tested on an Apple M4 (macOS). Speech numbers are from synthetic macOS voices, not real-world accuracy.

## v0.1.0: PROJECT ECHO (EP.003, 2026-12-14)

First public version (commit `578ff20`, not tagged): local desk agent with Mirage vision, Whistle speech
recognition, Needle 3 tool calling, typed watch rules, Hinglish replies and optional Discord alerts.
