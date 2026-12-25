# Model licences

ECHO **redistributes no model weights**. `setup.sh`, `scripts/fetch_models.py` and `scripts/fetch_tts.py` download
each file from its publisher at a pinned revision and check its SHA-256; the publisher's terms apply to your copy.
The table records what each publisher's model card or repository declared when it was checked on 2026-12-25.
A licence on a code repository does not automatically cover the weights, so the two are listed separately where
they differ.

| Model | Used for | Source (pinned) | Size | Weights licence as declared | Notes |
|---|---|---|---|---|---|
| Mirage (`mirage.cact`) | camera perception | `Cactus-Compute/mirage` @ `76c1e9e5` | 21.6 MB | **Not stated** on the card at the pinned revision; the current card (`3d03cee8`) declares Apache-2.0 | |
| Whistle (`whistle.cact`) | speech recognition (default, English) | `Cactus-Compute/whistle` @ `88cb00ee` | 16.9 MB | Apache-2.0 | |
| Needle 3 (`needle3.cact`) | tool calling | `Cactus-Compute/needle3` @ `d6c7d6a2` | 35.3 MB | Apache-2.0 | |
| Cactus engine (`libcactus.dylib` 4.2.2) | runtime for the three above | `cactus-compute/cactus` @ `7a7cdaec` | 1.6 MB | Apache-2.0 (repository licence) | |
| Whisper small, faster-whisper int8 conversion | Hinglish fallback; PHANTOM Fusion's default recogniser | `Systran/faster-whisper-small` @ `536b0662` | 483.5 MB | MIT (Systran card) | OpenAI released Whisper's code and weights under MIT (`openai/whisper`); OpenAI's own Hugging Face card for `whisper-small` declares Apache-2.0. Both are permissive |
| Whisper large-v3-turbo, MLX fp16 conversion (optional) | PHANTOM Fusion, only when selected | `mlx-community/whisper-large-v3-turbo` @ `a4aaeec0` | 1,614 MB | **Not stated** on the conversion's card | Converted from `openai/whisper-large-v3-turbo`, whose card declares MIT. Never downloaded by `setup.sh`; see `requirements-turbo.txt` |
| Hima TTS Nano Hindi, MLX 8-bit (default voice) and ONNX | spoken replies | `Prahaladha/hima-tts-nano-hi-mlx-8bit`, `Prahaladha/hima-tts-nano-hi-ONNX` | 165.5 MB (MLX) | **"other", no terms stated** | Ask the publisher before using ECHO's spoken audio in published or commercial work, or switch to Kokoro |
| Kokoro-82M v1.0 ONNX | optional voice | `onnx-community/Kokoro-82M-v1.0-ONNX` | 94.5 MB | Apache-2.0 | needs espeak-ng (GPL-3.0, installed separately with Homebrew, not bundled) |
| Indus Pocket TTS Hindi (ONNX) | optional voice | `sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8` | ≈169 MB | CC BY 4.0 (attribution required if redistributed) | |

Python and JavaScript dependencies are pinned in `requirements.lock.txt` and keep their own licences.

ECHO's own code: this repository does not yet contain a licence file for it.
