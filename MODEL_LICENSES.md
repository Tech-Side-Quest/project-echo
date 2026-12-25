# Model licences

ECHO **redistributes no model weights**. `setup.sh`, `scripts/fetch_models.py` and `scripts/fetch_tts.py` download
each file from its publisher at a pinned revision and check its SHA-256; the publisher's terms apply to your copy.
The table records what each publisher's model card or repository declared when it was checked (2026-12-25, rechecked 2026-12-26).
A licence on a code repository does not automatically cover the weights, so the two are listed separately where
they differ.

| Model | Used for | Source (pinned) | Size | Weights licence as declared | Notes |
|---|---|---|---|---|---|
| Mirage (`mirage.cact`) | camera perception | `Cactus-Compute/mirage` @ `76c1e9e5` (chosen by `cactus-compute` 4.3.1's downloader) | 21.6 MB | Apache-2.0 (see note) | The card at the pinned revision states no licence. The current card (`3d03cee8`, checked 2026-12-26) declares Apache-2.0, and `mirage.cact` at that revision is **byte-identical** to the pinned file (same Git LFS SHA-256 `4249a0f7…f66f9f237`, 21,611,043 bytes). ECHO still does not redistribute it |
| Whistle (`whistle.cact`) | speech recognition (optional low-latency mode, `ECHO_SPEECH=whistle`; PHANTOM interim captions) | `Cactus-Compute/whistle` @ `88cb00ee` | 16.9 MB | Apache-2.0 | |
| Needle 3 (`needle3.cact`) | tool calling | `Cactus-Compute/needle3` @ `d6c7d6a2` | 35.3 MB | Apache-2.0 | |
| Cactus engine (`libcactus.dylib` 4.2.2) | runtime for the three above | `cactus-compute/cactus` @ `7a7cdaec` | 1.6 MB | Apache-2.0 (repository licence) | |
| Whisper small, faster-whisper int8 conversion | default push-to-talk recogniser (`ECHO_SPEECH=whisper-small`) and Hinglish fallback; PHANTOM Fusion's default recogniser | `Systran/faster-whisper-small` @ `536b0662` | 483.5 MB | MIT (Systran card) | OpenAI released Whisper's code and weights under MIT (`openai/whisper`); OpenAI's own Hugging Face card for `whisper-small` declares Apache-2.0. Both are permissive |
| Whisper large-v3-turbo, MLX fp16 conversion (optional) | PHANTOM Fusion, only when selected | `mlx-community/whisper-large-v3-turbo` @ `a4aaeec0` | 1,614 MB | **Not stated** on the conversion's card | Converted from `openai/whisper-large-v3-turbo`, whose card declares MIT. Never downloaded by `setup.sh`; see `requirements-turbo.txt` |
| Hima TTS Nano Hindi, MLX 8-bit and ONNX (**optional, opt-in**) | spoken replies, voice Siddharth | `Prahaladha/hima-tts-nano-hi-mlx-8bit` @ `31600856`, `Prahaladha/hima-tts-nano-hi-ONNX` @ `fa2a3193` (base model `Prahaladha/hima-tts-nano-hi` @ `520fd845`) | 165.5 MB (MLX) | **"other", no terms stated** (checked 2026-12-26 on all three repositories; only the bundled codec folder carries its own LICENSE) | **Not downloaded by default.** Fetch it yourself with `ECHO_TTS_ENGINES=hima_mlx ./setup.sh`. Without it ECHO speaks with macOS `say`. Ask the publisher before using its audio in published or commercial work |
| Kokoro-82M v1.0 ONNX | optional voice (`ECHO_TTS_ENGINES=kokoro`) | `onnx-community/Kokoro-82M-v1.0-ONNX` @ `1939ad2a` | 94.5 MB | Apache-2.0 | needs espeak-ng (GPL-3.0, installed separately with Homebrew, not bundled) |
| Indus Pocket TTS Hindi (ONNX) | optional voice (`ECHO_TTS_ENGINES=indus`) | `sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8` @ `c97aa331` | ≈169 MB | CC BY 4.0 (attribution required if redistributed) | |

Python and JavaScript dependencies are pinned in `requirements.lock.txt` and keep their own licences.

## What the default install fetches

`./setup.sh` downloads only Mirage, Whistle, Needle 3, the Cactus engine and Whisper small, all under permissive
licences. No neural voice is downloaded unless you name one in `ECHO_TTS_ENGINES`, and nothing is replaced
silently: if the voice you configured (`ECHO_TTS_ENGINE`, default `hima_mlx`) is not installed, ECHO says so in the
boot checklist and speaks with macOS `say`.

## ECHO's own code

ECHO's source code is MIT-licensed ([LICENSE](LICENSE)). The MIT licence covers this repository's code only. It
does not cover the model weights above, which you download from their publishers under their terms, or the
third-party components listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
