# Third-party notices

ECHO's own source code is released under the MIT licence ([LICENSE](LICENSE)). That licence does not extend to the
components below, which keep their own terms. This file lists what the repository **bundles**, then what it
**downloads or installs** but does not bundle. Checked 2026-12-26 against the pinned versions.

## Bundled in this repository

| Component | Files | Licence | Notes |
|---|---|---|---|
| Poppins (Indian Type Foundry) | `frontend/design-system/fonts/Poppins-*.ttf` | SIL Open Font License 1.1 | Full text in `frontend/design-system/fonts/OFL-Poppins.txt` |
| IBM Plex Mono (IBM) | `frontend/design-system/fonts/IBMPlexMono-*.woff2` | SIL Open Font License 1.1 | Full text in `frontend/design-system/fonts/OFL-IBMPlexMono.txt` |
| Object tracker | `backend/tracking/tracker.py` | MIT, same copyright holder | Ported from Tech Side Quest's Traffic Monitor (Experiment 002) |

No other third-party source code is copied into the repository. The Hima voice driver imports Hima's own code from
the downloaded model folder at run time; it is not vendored here.

## Downloaded at setup, not bundled

**Model weights.** See [MODEL_LICENSES.md](MODEL_LICENSES.md) for each model's source, pinned revision and declared
licence. ECHO redistributes no weights. The default install downloads only permissively licensed models; the Hima
voice, whose licence is unclear, is opt-in.

**Python packages** (`requirements.lock.txt`, installed from PyPI into `.venv`). Most are under MIT, BSD, Apache-2.0
or PSF terms. The ones with other terms are:

| Package | Licence | How ECHO uses it |
|---|---|---|
| `soxr` | LGPL-2.1-or-later | Unmodified, installed as a separate package (audio resampling) |
| `certifi` | MPL-2.0 | Unmodified (CA certificate bundle) |
| `tqdm` | MPL-2.0 AND MIT | Unmodified (progress bars in the download scripts) |
| `av` (PyAV) | BSD-3-Clause; its wheels bundle FFmpeg libraries under LGPL | Unmodified, installed from PyPI |
| `aiohappyeyeballs`, `audioop-lts`, `typing_extensions` | PSF-2.0 | Unmodified |

The optional turbo packages in `requirements-turbo.txt` (`mlx-whisper`, `numba`, `llvmlite`, `scipy`, `tiktoken`,
`more-itertools`, `regex`) are permissive (MIT, BSD, Apache-2.0 or PSF) and are installed only if you ask for them.

**Inference runtime.** The Cactus engine (`cactus-compute` package and `libcactus`) is Apache-2.0.

**System tools, installed by you with Homebrew and never bundled.** `ffmpeg` (LGPL/GPL depending on the build) and,
only for the optional Kokoro voice, `espeak-ng` (GPL-3.0). ECHO calls them as separate programs.

**macOS `say`** is part of macOS and is used as the voice when no neural voice is installed.

If you redistribute a build of ECHO that includes any of these components, you take on their licence obligations.
