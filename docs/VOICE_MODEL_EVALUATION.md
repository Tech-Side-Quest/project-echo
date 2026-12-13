# Voice model evaluation: natural Hinglish for ECHO

Measured on this machine: MacBook Air, Apple M4, 16 GB, macOS 27.2.1, Python 3.13.

* Samples were generated on 2026-12-12 at 20:58.
* Performance and Mirage-impact numbers were measured on 2026-12-12 at 21:16, with ECHO itself stopped.
* Raw data: [docs/evaluation/voice_eval.json](evaluation/voice_eval.json) and `output/voice_comparison/manifest.json` (generated locally by `scripts/voice_bench.py samples`; not in the repository).
* Every number can be reproduced with [scripts/voice_bench.py](../scripts/voice_bench.py).

> **Nobody has listened to these yet.** This document contains no naturalness or listening score: none was invented.
> Naturalness is the primary criterion and it needs a human. Generate the clips locally (`scripts/voice_bench.py samples`, then `page`) and open `output/voice_comparison/index.html`
> (360 clips, side by side; a radio button per clip; your picks export as JSON), or use VOICE LAB → COMPARE on the dashboard.
> The default below was chosen from what *was* measured: intelligibility (an ASR round trip), size, licence, memory, latency
> and Mirage impact. It is one click to change if your ears disagree.

## Decision

**In use (your choice, 2026-12-13): Hima TTS Nano Hindi MLX 8-bit, voice Siddharth, personality Hinglish.** Every spoken alert
uses it, not only VOICE LAB. The measurements below are unchanged; what this choice trades, from this report's own numbers:

* **Mirage slows down most with this engine.** During back-to-back synthesis (a 100 % duty stress test, harsher than real alerts),
  Mirage median went from 159.8 to 395.9 ms and p95 from 209.4 to 466.2 ms. That was the worst of the engines tested. Alerts are
  short and infrequent, so the real effect is smaller, but it has not been measured in normal use.
* **Size and licence.** 165.5 MB on disk, over the 100 MB target. The licence is `other`, with no terms stated.
* **Speed.** It is the fastest to first audio (0.185 s median) with a warm RTF of 0.078.
* **Intelligibility.** In the ASR round trip, Siddharth (profile D) scored 0.209 skeleton CER versus 0.107 for Kokoro hm_psi. That
  is a machine proxy, not a listening score. Your ears decided; no listening score is recorded here.
* **Third-party code.** It runs the model repo's `hima_mlx` package. That package is pinned by SHA-256, and its imports were
  re-checked: mlx, numpy, yaml and the standard library only, with no network or subprocess. It also loads the pinned `text/`
  normalizer from the same folder.
* **Dependencies.** It needs `mlx==0.32.5` and `mlx-metal==0.32.5` (Apple Silicon only).
* **Threading.** MLX streams are tied to the thread that created them, so every MLX call runs on one dedicated thread
  (`HimaMlx._mlx`). This is regression-tested.

Kokoro hm_psi, the measured pick below, is still one click away in VOICE LAB.

**Measured pick (before your choice): Kokoro-82M v1.0 ONNX int8, voice `hm_psi` (male), text profile `native_mixed`.**

* **Fallback:** macOS `say`, used automatically if Kokoro or espeak-ng is missing or a synthesis fails. Each fallback is counted and shown in VOICE LAB.
* **Runner-up:** Hima TTS Nano Hindi ONNX int8, voices Nikhil or Siddharth. Selectable in VOICE LAB → ENGINE → USE THIS ENGINE FOR ECHO.

| Why Kokoro hm_psi | Evidence |
|---|---|
| Most intelligible of everything tested | Lowest ASR error, 0.107 mean. Measurably better than today's voice (macOS Aman, −0.122, 95 % CI −0.213…−0.034) and than Hima Siddharth (−0.079, CI −0.157…−0.004). **Not** distinguishable from Hima Nikhil (−0.033, CI −0.095…+0.022). |
| Under the 100 MB target | 94.5 MB on disk: the int8 graph plus four 0.5 MB voice files |
| Clean licence | Apache-2.0 weights. The Hima repos say only `license: other`, with no terms. |
| Lowest Mirage impact under stress | Mirage p95 238 ms during back-to-back synthesis, versus 295 ms for Hima ONNX and 466 ms for Hima MLX |
| Less memory than Hima | +352 MB versus +479 MB incremental RSS |
| Native speed control | Rate changes go through the model, not by time-stretching audio |

**Trade-offs taken:**
* Slower than Hima: time to first audio is 0.49 s median versus 0.21 s, and RTF is 0.153 versus 0.093. Both are still faster to first audio than macOS `say` (0.67 s).
* Needs the espeak-ng binary for grapheme-to-phoneme conversion: Homebrew, 26 MB, GPL-3.0-or-later. It runs as a separate executable and is not linked or redistributed.
* Kokoro is primarily an English model with a few Hindi voices. Hima was trained on Hindi. If Hima sounds more natural to you, that should win, because naturalness is the primary criterion. Switch in VOICE LAB.

## Candidates

All sizes are the files actually used, measured on disk and pinned in [scripts/tts_assets.lock.json](../scripts/tts_assets.lock.json) (revision plus SHA-256 per file).

| Candidate | Revision | Licence | Files used | Voices | Runs on | Status |
|---|---|---|---|---|---|---|
| **Kokoro-82M v1.0 ONNX** (`onnx-community/Kokoro-82M-v1.0-ONNX`) | 1939ad2a | Apache-2.0 | 94.5 MB (`model_quantized.onnx` 92.4 + 4 voices) | hm_omega, hm_psi (male); hf_alpha, hf_beta (female) | CPU, ONNX Runtime + espeak-ng 1.52.0 | measured pick; selectable |
| **Hima TTS Nano Hindi ONNX** (`Prahaladha/hima-tts-nano-hi-ONNX`) | fa2a3193 | `other`, no terms stated (codec code MIT) | 102.9 MB (int8 voices graphs + decoder + prefix + tokenizer) | Siddharth, Ishaan, Nikhil (male); Meera, Sneha, Nandini (female) | CPU, ONNX Runtime | selectable |
| Hima TTS Nano Hindi MLX 8-bit (`Prahaladha/hima-tts-nano-hi-mlx-8bit`) | 31600856 | `other` | 165.5 MB | same six | Apple GPU, MLX 0.32.5 | **in use (your choice)** |
| Indus Pocket TTS, community ONNX (`sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8`) | c97aa331 | CC-BY-4.0 | 176.9 MB | Inaya (female) only | CPU, ONNX Runtime | selectable, not recommended |
| Indus Pocket TTS, official (`Indus-Labs/indus-pocket-tts`) | — | CC-BY-4.0 | not downloaded | Inaya only | PyTorch | not benchmarked |
| Jugnu Pocket TTS (`altslate/jugnu-pocket-tts`) | — | CC-BY-4.0 | not downloaded | voice cloning only | PyTorch | not benchmarked |
| macOS `say` | system | system | 0 | Lekha (hi-IN, female); Rishi, Aman (en-IN, male) | CPU, system process | fallback |

**Why two candidates were not run:**

* **Indus official.**
  * Requires PyTorch, plus a git dependency of `pocket-tts`.
  * Its own card reports 1.2 GiB RAM per stream and one female voice.
  * The community ONNX export of the same model was benchmarked instead, with no PyTorch.
* **Jugnu.**
  * Gated: it needs a Hugging Face login, plus accepting its terms *and* Kyutai's `pocket-tts` terms. Its assembler fetches Kyutai's codec with your account.
  * It has no built-in voices; it only clones a voice from a 5–15 s reference recording. Using it would mean recording a consented voice, which is a decision for you, not me.
  * The card describes v0 as a research preview and says Roman-script Hindi is not supported.
  * The smallest variant is 358 MB.
  * Not run, per "do not execute unreviewed third-party code" and "don't download whole repos".

**Third-party code that does run:**
* Hima's inference package: `hima_onnx/__init__.py` (243 lines) and `text/*.py`.
  * It imports only numpy, onnxruntime, sentencepiece, safetensors, yaml and the standard library.
  * There is no network, subprocess or `eval` use; the only `eval` hits are MLX's lazy-array evaluation.
  * It was read before it was pinned; a changed hash is refused by `scripts/fetch_tts.py`.
* Hima's MLX package: `hima_mlx/*.py` (1,025 lines). It imports only mlx, numpy, yaml and the standard library. There is no network or subprocess use; the `eval` hits are `mx.eval`, MLX's array evaluation. It loads the pinned `text/` normalizer from its own folder. Re-checked when it became the default.
* Kokoro and Indus run through drivers written for ECHO in [backend/audio/speech/engines.py](../backend/audio/speech/engines.py), following each repo's documented graph contract. No publisher code is executed for either.

## Method

**Samples: 15 sentences × 4 text formats.** The 15 sentences are the ones in the brief.

| Format | What the engine receives |
|---|---|
| A | Roman Hinglish (`Bhai, wallet gayab hai.`) |
| B | Mixed Devanagari + English, as written in the brief |
| C | Phonetic Devanagari (`वॉलेट`, `लास्ट सीन`) |
| D | Native mixed with normalized times and punctuation: what ECHO sends by default |

* Every engine was run on its best-suited formats. All four formats were run for one voice per engine; the other voices used format D.
* That gives 24 configurations and 360 WAVs, in `output/voice_comparison/<engine>/<voice>/<format>/NN.wav`.

**Intelligibility proxy.**
* Each WAV was transcribed by Whisper small (int8, `language="hi"`, local).
* The transcript was compared with the reference text on a script-independent consonant skeleton, so `wallet`, `वॉलेट` and `वालेट` count as the same. The score is the character error rate (CER) on that skeleton.
* This measures *can a recognizer get the words back*. It does **not** measure naturalness, accent or prosody, and it has known biases:
  * Whisper sometimes writes a correctly heard time as digits ("742 P M"), which is scored as an error.
  * English inside Hindi is transcribed inconsistently for every engine.
* Comparisons below are paired per sentence, with 95 % bootstrap confidence intervals over the 15 sentences.

**Performance.** Each engine was measured in its own fresh process:
* RSS before load, after load and after synthesis.
* Cold init.
* First synthesis.
* 15 warm syntheses: median and p95 wall time, RTF, and process CPU %.
* Time to first audio (TTFA):
  * Non-streaming engines: the first sentence synthesized alone. This is what ECHO does: it plays sentence one while sentence two is made.
  * Indus: the first 80 ms streamed frame.
* Peak Metal memory for MLX.
* Two ONNX threads for every neural engine.

**Mirage impact.**
* Mirage ran in a separate process on a fixed synthetic frame for 30 s.
* This process synthesized back to back, only during the middle 10 s.
* Mirage latency inside that window was compared with the windows before and after.
* This is a deliberate stress test at 100 % speech duty. Real alerts are a few seconds of speech per event.

## Results

### Intelligibility (lower is better; n = 15 sentences each)

| Engine | Voice | Format | Mean CER | Median | Worst |
|---|---|---|---|---|---|
| kokoro | hm_psi | D | **0.107** | 0.050 | 0.41 |
| kokoro | hm_omega | C | 0.113 | 0.105 | 0.33 |
| hima_onnx | Nikhil | D | 0.140 | 0.083 | 0.50 |
| macos | Lekha | B | 0.150 | 0.158 | 0.32 |
| macos | Lekha | D | 0.153 | 0.167 | 0.32 |
| kokoro | hf_beta | D | 0.154 | 0.133 | 0.41 |
| kokoro | hm_omega | B | 0.158 | 0.100 | 0.41 |
| kokoro | hm_omega | D | 0.158 | 0.100 | 0.41 |
| hima_onnx | Ishaan | D | 0.161 | 0.150 | 0.41 |
| macos | Lekha | C | 0.168 | 0.167 | 0.36 |
| kokoro | hf_alpha | D | 0.176 | 0.150 | 0.50 |
| hima_onnx | Siddharth | A | 0.177 | 0.150 | 0.67 |
| hima_onnx | Siddharth | D | 0.186 | 0.176 | 0.39 |
| hima_onnx | Siddharth | C | 0.193 | 0.188 | 0.41 |
| hima_onnx | Siddharth | B | 0.194 | 0.188 | 0.39 |
| macos | Rishi | A | 0.198 | 0.150 | 0.50 |
| indus | Inaya | C | 0.202 | 0.167 | 0.50 |
| hima_mlx | Siddharth | D | 0.209 | 0.176 | 0.50 |
| kokoro | hm_omega | A | 0.213 | 0.154 | 0.56 |
| macos | Aman | A | 0.229 | 0.211 | 0.50 |
| indus | Inaya | B | 0.257 | 0.222 | 0.55 |
| macos | Lekha | A | 0.260 | 0.222 | 0.67 |
| indus | Inaya | D | 0.274 | 0.222 | 0.65 |
| indus | Inaya | A | 0.390 | 0.438 | 0.67 |

**Paired differences against today's production voice, macOS Aman with Roman Hinglish (negative = fewer errors):**

| Candidate | Mean difference | 95 % CI | Sentences better / worse |
|---|---|---|---|
| Kokoro hm_psi D | −0.122 | −0.213 … −0.034 | 11 / 4 |
| Hima Nikhil D | −0.088 | −0.175 … −0.006 | 9 / 4 |
| macOS Lekha D | −0.076 | −0.132 … −0.020 | 10 / 2 |
| Kokoro hm_omega D | −0.071 | −0.124 … −0.012 | 11 / 4 |
| Hima Ishaan D | −0.067 | −0.118 … −0.015 | 9 / 3 |
| Hima Siddharth D | −0.042 | −0.097 … +0.002 | 6 / 4 |

**Reading the table:**
* **Text format matters more than the engine for some voices.**
  * macOS Lekha drops from 0.260 (A, Roman) to 0.153 (D).
  * Indus only works with phonetic Devanagari (C, 0.202). Latin letters and digits break it, and one B take produced a long repeated vowel ("गईईईईई…"), a clear artifact.
  * Kokoro hm_omega did better with C (0.113) than D (0.158). hm_psi was measured only in D; trying C for hm_psi is a cheap follow-up (VOICE LAB → TEXT PROFILE).
* **Hima MLX vs Hima ONNX** is the same model and voice with different quantization and sampling. Their difference (0.209 vs 0.186) is inside the noise.
* **Times are the hardest part for every engine.** Sentences 2 and 13 ("eight thirty-five PM", "seven forty-two PM") have the highest errors across the board. Listen to those two first.

### Speed, memory, CPU (warm, n = 15 sentences; ONNX engines on 2 threads)

| Engine (voice) | Model files | New Python deps | Cold init | Warm synth median / p95 | TTFA median / p95 | RTF median | CPU median | Incremental RSS |
|---|---|---|---|---|---|---|---|---|
| macOS say | 0 | none | — | 1.23 / 1.39 s | 0.67 / 0.81 s | 0.341 | not measurable (separate system process) | +1.7 MB |
| **Kokoro (hm_omega\*)** | 94.5 MB | none (onnxruntime already used by ECHO) + espeak-ng 26 MB | 0.28 s | 0.85 / 0.98 s | 0.49 / 0.75 s | 0.153 | 191 % | +352 MB |
| Hima ONNX (Siddharth) | 102.9 MB | sentencepiece, safetensors (small) | 0.35 s | 0.37 / 0.46 s | 0.21 / 0.36 s | 0.093 | 264 % | +479 MB |
| Hima MLX (Siddharth) | 165.5 MB | mlx + mlx-metal (260 MB) | 0.15 s | 0.29 / 0.43 s | 0.19 / 0.29 s | 0.078 | 79 % + GPU (peak Metal memory 1168 MB) | +275 MB |
| Indus ONNX (Inaya) | 176.9 MB | sentencepiece, safetensors | 0.28 s | 0.36 / 0.45 s | **0.016 / 0.021 s** (streamed) | 0.104 | 298 % | +422 MB |

\*Kokoro's speed was measured with hm_omega. hm_psi uses the same graph with a different 0.5 MB style vector. Its in-app result above (0.57 s to first audio for a 2.75 s line) comes from the live service, not this benchmark.

**Not measured:** power, temperature and battery impact. No claim is made about them.

### Impact on Mirage (stress test: TTS synthesizing back to back, 100 % duty)

| Engine | Utterances in the 10 s window | Mirage median without → with | Mirage p95 without → with |
|---|---|---|---|
| macOS say | 8 | 154.8 → 239.1 ms | 234.6 → 291.3 ms |
| **Kokoro** | 10 | 144.9 → 232.3 ms | 210.3 → **237.8 ms** |
| Hima ONNX | 22 | 148.4 → 256.2 ms | 208.7 → 295.4 ms |
| Indus ONNX | 23 | 143.0 → 270.3 ms | 206.8 → 326.3 ms |
| Hima MLX (GPU) | 28 | 159.8 → **395.9 ms** | 209.4 → **466.2 ms** |

**What this means for ECHO:**
* **Every engine slows Mirage while it is synthesizing, macOS `say` included.**
  * ECHO's observation loop runs every 0.3–1.0 s and only needs one result per observation. A 230–300 ms Mirage call during speech still fits inside it.
  * The slowdown lasts only as long as synthesis: about 0.4–0.9 s per sentence.
  * A slow Mirage call is still a valid observation, not a miss. Absence needs repeated valid misses plus a minimum time, so speech cannot cause a false alert.
* **CPU ONNX vs MLX GPU: with Mirage running, the GPU build is the worst choice.**
  * Hima MLX is the fastest TTS in isolation (RTF 0.078).
  * But it more than doubles Mirage's latency (median ×2.5, p95 ×2.2), because both compete for the same GPU.
  * The ONNX builds on two CPU threads leave Mirage most of its resources. This is why ECHO uses CPU ONNX and MLX stays benchmark-only.
* **Kokoro has the flattest Mirage p95 under stress.** Hima ONNX makes more speech per second, so its slowdown window per utterance is shorter (0.37 s vs 0.85 s per sentence).

## How ECHO uses the engine

* [backend/audio/speech/service.py](../backend/audio/speech/service.py) loads **only the selected engine**: one model resident, unloaded on switch.
* It warms the engine up, then renders the six fixed phrases ("ठीक है भाई।", "Case closed.", …) into the utterance cache in the background.
* Complete utterances are cached on disk:
  * Bounded: 96 clips, 40 MB, 14 days, LRU.
  * Never fragments, so cached and fresh speech sound the same.
  * A repeated alert plays from the cache in under 1 ms (measured 0.3 ms to first audio).
* One worker thread does all synthesis and playback.
  * `speak()` only enqueues, so the camera, Mirage, memory and rule threads never wait.
  * Replies cancel current speech; alerts queue (at most 6) and never overlap.
  * The mic gate closes when speech is queued and reopens 0.45 s after playback ends. A barge-in reopens it immediately.
* If the engine fails to load or synthesize, that utterance is spoken by macOS `say` and counted. An alert is never silently dropped.
* Kokoro's speed is native. Hima and Indus use a pitch-preserving WSOLA time stretch, limited to 0.75–1.35×.

## Reproduce

```bash
.venv/bin/python scripts/fetch_tts.py kokoro hima_onnx hima_mlx indus   # pinned, SHA-256 checked
brew install espeak-ng                                                   # for Kokoro (no admin rights)
.venv/bin/pip install mlx==0.32.5                                        # only for the MLX comparison
.venv/bin/python scripts/voice_bench.py samples      # 360 WAVs + manifest
.venv/bin/python scripts/voice_bench.py asr          # Whisper round trip (needs the Hinglish fallback model)
.venv/bin/python scripts/voice_bench.py all --seconds 30   # perf + Mirage impact -> docs/evaluation/voice_eval.json
.venv/bin/python scripts/voice_bench.py page         # output/voice_comparison/index.html
```

Run the performance step with ECHO stopped, as here; otherwise the numbers include ECHO's own load.

## Limits and open items

* **No listening test yet.** It is the deciding criterion. Listen and choose; VOICE LAB switches the engine without a restart.
* **Hima licence.** If Hima is chosen, ask the publisher about terms before using its audio in a published video. The model card says `license: other` and states no terms.
* **One machine, one run.** The intervals cover sentence-to-sentence variation, not run-to-run variation.
* **The ASR proxy** uses one recognizer (Whisper small) that also has an accent bias.
* **Indus runs through ECHO's own driver** of the community export, written from its graph contract. Its quality may not match the official runtime; the model-card sentence is in `output/voice_comparison/indus/Inaya/sanity_model_card_sentence.wav` for comparison.
* **No published audio here is assumed to be cleared for redistribution.** The WAVs in `output/voice_comparison/` are gitignored.
