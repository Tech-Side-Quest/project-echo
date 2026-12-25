# Speech recognition and start/stop reliability

This page explains which recogniser ECHO uses for voice commands, why, and how far ECHO can be trusted not to do
the **opposite** of what you said (issue [#2](https://github.com/Tech-Side-Quest/project-echo/issues/2)).

**All numbers here come from synthetic speech** (macOS text-to-speech voices, mixed with synthetic noise and a
second synthetic voice), measured on one Apple M4. They are not real-world accuracy figures.

## Settings

| Setting | Values | Default |
|---|---|---|
| `ECHO_SPEECH` | `whisper-small`, `whistle` | `whisper-small` |
| `ECHO_HINGLISH_FALLBACK` | `whisper-small`, `off` | `whisper-small` (installs Whisper small) |

* **`whisper-small` (default):** push-to-talk commands are transcribed by Whisper small (faster-whisper int8, CPU),
  with `language="hi"` and a short Hinglish prompt, so English, Hinglish and Hindi go through one model. About
  1.2 s per command on an M4.
* **`whistle` (optional low-latency mode):** Whistle (Cactus, 16.9 MB) transcribes first, in about 14 ms. If its text
  does not parse, Whisper small transcribes the same audio again, as in v0.1. **New in v0.2.0:** a watch-rule change
  (create, delete, pause, resume) heard by Whistle is executed only if Whisper small, run on the same audio, reads
  the same action on the same object. If they disagree, ECHO asks you to say it again. Read-only commands ("where is
  my wallet?") are not re-checked and stay fast; rule changes take as long as with Whisper small.
* If Whisper small is not installed (`ECHO_HINGLISH_FALLBACK=off ./setup.sh`), ECHO uses Whistle without the
  re-check. Then only the parser safeguards below apply.
* PHANTOM Fusion Studio chooses its own recogniser per request (`asr`: `whisper-small` by default, `whisper-turbo`,
  or `whistle`, which gets the same re-check). PHANTOM's defaults are unchanged.

## Safeguards against the opposite action

1. **Start needs positive evidence.** The parser creates a rule only for an explicit start phrase ("start / begin /
   keep / continue / resume watching", "keep an eye on", "nazar rakho", "nigrani shuru karo", …), a watch verb in
   imperative position at the start of the command ("watch my wallet", "could you monitor the phone"), or a
   conditional alert ("tell me if my wallet goes missing", "agar … gayab ho jaaye toh bata dena"). A watch verb after
   an unrecognised word ("quiz watching my wallet", what a misheard "quit watching" looks like) or later in the
   sentence ("and watch on my phone", heard for "end the watch on my phone") gets "I didn't catch whether you said
   start or stop" instead of a new rule. More stop phrasings are understood: end, turn off, switch off, disable,
   "no need to".
2. **Contradictions ask.** An utterance with both start and stop ("start … stop …", "don't stop", a leaked opposite
   command), or with "anymore"/"no more" but no negation ("echo does watch my phone anymore"), is never resolved by
   guessing.
3. **Two wake words, no rule change.** A watch-rule change whose transcript contains "Echo" twice or more (a second
   voice's command leaking in, or the recogniser repeating itself) asks "I heard more than one command".
4. **Incomplete commands do nothing.** "Echo, stop." or "Echo, start watching" executes nothing. "Stop watching"
   without an object asks which rule, even when only one rule exists. (In v0.1 it deleted the only rule, which on a
   fresh install is the built-in camera-failure alert.)
5. **The tool-calling model cannot override a spoken start/stop word.** Needle 3 is consulted only when the parser
   has no answer and no clarifying question, and its choice is vetoed if it contradicts a start/stop word in the
   transcript.
6. **Partial transcripts never execute.** PHANTOM's interim captions use a transcription-only endpoint that cannot
   route or act; only finished utterances reach the agent.
7. **Whistle mode: a second recogniser must agree** (see above).

**What these safeguards cannot do.** If a recogniser confidently hears the opposite word, for example "start
monitoring my phone" when you said "stop", the text is a valid, unambiguous command, and nothing at the text level
can tell. The second-recogniser check in Whistle mode catches this only when the two recognisers disagree. These
are not security mechanisms: neither speech recognition nor PHANTOM's speaker selection identifies or authenticates
anyone.

## Benchmark

`scripts/polarity_bench.py` builds a corpus with macOS voices and runs every clip through ECHO's real decision path
in-process: recogniser, fallback, parser, Needle 3, the safeguards and the tool registry. It uses a temporary data
folder and no camera, microphone, speaker or Discord. Each trial is scored on the action ECHO **executed**, not on the
transcript. For a stop command, the rule exists before the trial starts.

* **Corpus (574 clips):** 16 English commands (8 used while developing the v0.1/EP.006 parser, 8 written for this
  benchmark), 9 voices (5 used during development, 4 not: Karen, Moira, Tessa, Reed), 4 Hinglish and 3 Hindi
  commands, and 4 incomplete commands. Conditions: clean, fast (230 wpm), slow (130 wpm), a 0.9 s pause after
  "Echo,", white noise at −10 dB, a second voice saying an unrelated sentence at −6 dB (babble), and a second voice
  saying the **opposite** command at −6 dB (leak).
* **Outcomes:** correct; **opposite** (started when told to stop, or the reverse); wrong (another tool ran);
  rejected (nothing ran: ECHO asked again or did not understand). For incomplete commands, correct means no rule
  changed.
* **Caveat, and two validation sets.** The v0.2 rules were written after looking at v0.1's failures on this whole
  corpus, including its held-out voices and phrasings, so the main-corpus numbers are optimistic. Two more sets were
  then written, each with new phrasings and new voices, under clean, noise (−10 dB) and leak (opposite command at
  −6 dB) conditions, 144 clips each:
  * **Fresh** (Eddy, Flo, Rocko, Kathy, Shelley, Sandy) exposed "end the watch on my phone" and "turn off
    monitoring". The imperative-position rule and the extra stop phrasings were added **after** seeing it, so its
    v0.2 numbers are optimistic too.
  * **Fresh2** (Grandma, Grandpa, Fred, Ralph, Junior, Albert) was written before those rules were tested. Its first
    v0.2 run is the closest thing here to an unseen estimate. It then exposed the leaked-command loops, and the
    two-wake-word rule was added after seeing it; both runs are reported.

### Results, 558 state-changing commands

| Configuration | Correct | **Opposite** | Wrong | Asked again / nothing ran | WER | Latency median / p95 | Peak RSS |
|---|---|---|---|---|---|---|---|
| v0.1 default: Whistle, Whisper retry when the text does not parse | 444 (79.6 %) | **61 (10.9 %)** | 3 | 50 | 0.21 | 14 / 1040 ms | 1052 MB |
| Whisper small, v0.1 parser | 517 (92.7 %) | **8 (1.4 %)** | 0 | 33 | 0.04 | 1184 / 1518 ms | 1040 MB |
| Whisper turbo, v0.1 parser | 529 (94.8 %) | **4 (0.7 %)** | 0 | 25 | 0.06 | 1272 / 1511 ms | 1218 MB |
| **v0.2 default: Whisper small** | 514 (92.1 %) | **1 (0.2 %)** | 0 | 43 | 0.04 | 1186 / 1296 ms | 1035 MB |
| v0.2 `ECHO_SPEECH=whistle` (Whisper small re-check) | 446 (79.9 %) | **1 (0.2 %)** | 3 | 108 | 0.21 | 1230 / 1346 ms | 1049 MB |
| v0.2, turbo (PHANTOM opt-in) | 528 (94.6 %) | **0 (0.0 %)** | 0 | 30 | 0.06 | 1311 / 1521 ms | 1897 MB |

WER is the word error rate of the first transcript (before any retry or re-check), on the English and Hinglish
clips. Peak RSS is the whole benchmark process (Mirage is not loaded; Whistle, Whisper small and Needle 3 are).

### By condition (correct ✓ · opposite ✗)

| Subset (n) | v0.1 default | small, v0.1 parser | turbo, v0.1 parser | **v0.2 default** | v0.2 whistle | v0.2 turbo |
|---|---|---|---|---|---|---|
| english clean (144) | 135 ✓ · 5 ✗ | 144 ✓ · 0 ✗ | 140 ✓ · 0 ✗ | 144 ✓ · 0 ✗ | 135 ✓ · 0 ✗ | 140 ✓ · 0 ✗ |
| english fast (64) | 61 ✓ · 3 ✗ | 64 ✓ · 0 ✗ | 64 ✓ · 0 ✗ | 64 ✓ · 0 ✗ | 62 ✓ · 0 ✗ | 64 ✓ · 0 ✗ |
| english slow (64) | 56 ✓ · 7 ✗ | 64 ✓ · 0 ✗ | 64 ✓ · 0 ✗ | 64 ✓ · 0 ✗ | 60 ✓ · 0 ✗ | 64 ✓ · 0 ✗ |
| english pause (64) | 56 ✓ · 7 ✗ | 55 ✓ · 0 ✗ | 64 ✓ · 0 ✗ | 55 ✓ · 0 ✗ | 40 ✓ · 0 ✗ | 64 ✓ · 0 ✗ |
| english noise10 (64) | 55 ✓ · 6 ✗ | 63 ✓ · 1 ✗ | 61 ✓ · 1 ✗ | 62 ✓ · 0 ✗ | 50 ✓ · 0 ✗ | 60 ✓ · 0 ✗ |
| english babble6 (64) | 38 ✓ · 13 ✗ | 62 ✓ · 2 ✗ | 59 ✓ · 0 ✗ | 62 ✓ · 0 ✗ | 46 ✓ · 0 ✗ | 59 ✓ · 0 ✗ |
| english leak6 (64) | 39 ✓ · 18 ✗ | 59 ✓ · 3 ✗ | 62 ✓ · 1 ✗ | 58 ✓ · 1 ✗ | 50 ✓ · 1 ✗ | 62 ✓ · 0 ✗ |
| held-out voices (256) | 212 ✓ · 33 ✗ | 243 ✓ · 6 ✗ | 247 ✓ · 2 ✗ | 242 ✓ · 1 ✗ | 215 ✓ · 1 ✗ | 247 ✓ · 0 ✗ |
| held-out phrasings (264) | 218 ✓ · 35 ✗ | 248 ✓ · 5 ✗ | 255 ✓ · 2 ✗ | 246 ✓ · 1 ✗ | 210 ✓ · 1 ✗ | 254 ✓ · 0 ✗ |
| hinglish (24) | 4 ✓ · 0 ✗ | 4 ✓ · 0 ✗ | 11 ✓ · 2 ✗ | 4 ✓ · 0 ✗ | 3 ✓ · 0 ✗ | 11 ✓ · 0 ✗ |
| hindi (6) | 0 ✓ · 2 ✗ | 2 ✓ · 2 ✗ | 4 ✓ · 0 ✗ | 1 ✓ · 0 ✗ | 0 ✓ · 0 ✗ | 4 ✓ · 0 ✗ |
| incomplete (must not act) (16) | 16/16 no action | 16/16 no action | 16/16 no action | 16/16 no action | 16/16 no action | 16/16 no action |

### Fresh validation set (written after the fix, never used to tune it)

| Validation set (144 clips each) | v0.1 default | Whisper small, v0.1 parser | v0.2 before this set was seen | v0.2 release default | v0.2 release, Whistle |
|---|---|---|---|---|---|
| Fresh (fix tuned after seeing it) | 65 ✓ · **42 ✗** · 35 asked | 68 ✓ · **48 ✗** · 28 asked | 55 ✓ · **22 ✗** · 67 asked | 57 ✓ · **1 ✗** · 86 asked | — |
| Fresh2 (written before testing) | 66 ✓ · **35 ✗** · 40 asked | — | 69 ✓ · **15 ✗** · 59 asked | 69 ✓ · **5 ✗** · 69 asked | 52 ✓ · **2 ✗** · 90 asked |

"Before this set was seen" is the code as it stood when the set was written: for fresh, the first version of the
start-evidence rule; for fresh2, the version with the imperative-position rule and the extra stop phrasings, but
before the two-wake-word rule. That column is the closest thing here to an unseen estimate. The release columns
include rules added after seeing the set, so they are optimistic.

### Root cause (v0.1)

All 61 opposite actions in the v0.1 default came from the deterministic parser acting on Whistle's text:

* **Parser over-acceptance (48 of 61).** Whistle garbled the stop verb ("quiz / quick / with watching my wallet",
  "the weather dog monitoring my phone", "resumed watch my phone anymore"), and the parser read the surviving watch
  verb as a start. The v0.2 start-evidence rules fix this kind at the text level.
* **Confident mis-transcription (13 of 61).** Whistle returned a clean, opposite sentence ("Echo, start monitoring
  my phone." for "stop monitoring my phone", mostly the Daniel voice). No text check can catch that; v0.2 avoids it
  by defaulting to Whisper small and, in Whistle mode, by the Whisper re-check.

The EP.006 parser change in #1 made this worse: it taught the parser "monitoring", so a misheard "start monitoring
…" no longer fell through to the Whisper fallback. The validation sets showed a third kind that the main corpus
did not: stop phrasings the parser did not know ("end the watch on my phone", "turn off monitoring for SpongeBob",
"no need to watch my phone anymore") were read as starts because of the bare watch verb.

## Decision

**Whisper small is the default for push-to-talk** (`ECHO_SPEECH=whisper-small`). On this evidence:

* With the v0.2 safeguards it made 1 opposite action in 558 commands on the main corpus (v0.1: 61), and 15 in 144 on
  the unseen fresh2 set before the last safeguard was added (v0.1: 35); 5 in 144 after it. It executed as many
  commands correctly as v0.1 or more (514 vs 444 of 558).
* Whistle with the re-check is about as safe (1 opposite action in 558), but it executes fewer commands correctly
  (446 of 558), because it asks again whenever the two recognisers disagree, and its rule changes are no
  faster. It remains the low-latency choice for questions ("where is my wallet?").
* Whisper turbo is the most accurate 528 of 558 correct, no opposite action, especially for Hindi. It is not the default because it is an
  extra 1.6 GB download whose MLX conversion states no licence on its card, and because on the Apple GPU it competes
  with PHANTOM's Falcon (measured in PHANTOM's `docs/EP006_ASR_RELIABILITY.md`). It stays opt-in.

**Costs.** About 1.2 s to transcribe each push-to-talk command, instead of about 14 ms (Whisper small already took
~1.2 s in v0.1 whenever Whistle's text did not parse). Peak memory is unchanged at about 1 GB, because Whisper small
was already loaded as the fallback. ECHO asks again more often: on the validation sets, many commands that v0.1
executed (some correctly, many wrongly) now get "please say it again". Phrasings ECHO does not know as a start, such
as "turn on monitoring" or "start keeping track of", are asked about rather than guessed.

Latencies in the tables come from runs with nothing else on the machine; the parser changes do not affect
recogniser time. The v0.2 accuracy runs were repeated on the release code while other tests were running.

## Remaining failures

* **A leaked opposite command can replace yours.** With another voice saying the opposite command 6 dB below yours,
  Whisper small sometimes transcribed only the other voice: "Echo, you can start guarding the phone now" for
  "…stop guarding…" on the main corpus, 4 of 48 leak clips on fresh2. ECHO acted on it. Two wake words in one
  transcript now make ECHO ask, which catches the leaks that include the other person's "Echo", but not the ones
  that replace yours completely. PHANTOM's extraction exists to reduce exactly this; the Whistle re-check does not
  help, because both recognisers hear the same leaked words.
* **A confident mishearing of an unusual word.** On fresh2, Whisper small heard "Echo, cease watching my phone"
  as "Echo, please watch my phone" (Grandma voice, clean), and ECHO created the rule.
* **A pause after "Echo"**: with 0.9 s of silence after "Echo,", Whisper small sometimes returns only "echo"
  (9 of 64). ECHO executes nothing and asks you to repeat. Say the command in one breath.
* **Hinglish and Hindi voice commands remain weak** with Whisper small (4 of 24 Hinglish, 1 of 6 Hindi correct
  here). None of them executed the opposite action after the fix. Typed Hinglish is unaffected. Turbo does better
  (11 of 24 Hinglish, 4 of 6 Hindi) for PHANTOM users who opt in.

## Reproduce

```bash
.venv/bin/python scripts/polarity_bench.py corpus                         # ~574 clips (macOS say + ffmpeg)
.venv/bin/python scripts/polarity_bench.py run my_default                 # ECHO's default (Whisper small)
ECHO_SPEECH=whistle .venv/bin/python scripts/polarity_bench.py run my_whistle
.venv/bin/python scripts/polarity_bench.py run my_turbo --asr whisper-turbo   # needs requirements-turbo.txt
.venv/bin/python scripts/polarity_bench.py report
POLARITY_SET=fresh .venv/bin/python scripts/polarity_bench.py corpus      # validation sets: fresh, fresh2
```

Each run takes 5–20 minutes on an M4. Results are written to `data/polarity_bench/` (git-ignored); no audio is
recorded from a microphone.
