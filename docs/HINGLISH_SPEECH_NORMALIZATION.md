# Hinglish speech normalization

How ECHO turns a fact from memory into a sentence a local TTS model can say naturally, without changing the fact.

Code: [backend/audio/speech/normalize.py](../backend/audio/speech/normalize.py) · ECHO BRO templates: [backend/notifications/personality.py](../backend/notifications/personality.py) · tests: [tests/test_speech.py](../tests/test_speech.py)

## Four representations, never mixed

Illustrative values; at runtime every field comes from the stored observation.

```
canonical event (SQLite)          object=wallet, state=CONFIRMED_MISSING, last_seen_t=1765551900.0, zone=desk, near=laptop
   │
   ├── dashboard text             "BHAI, WALLET GAYAB HAI. Last time laptop ke paas tha."   + the facts block (always English, exact)
   ├── Discord message            same title + flavour + the facts block (Object / Last seen 20:35:00 / Zone …)
   └── speech text                "भाई, मुझे wallet नहीं दिख रहा। Last seen, 8:35 PM."      (ECHO BRO template, slots from memory)
            │
            └── normalize(speech text, profile of the active engine)
                     → "भाई, मुझे wallet नहीं दिख रहा। Last seen, eight thirty-five PM।"   (what the model is given)
```

* The **canonical event** is the only source of facts. Every other form is rendered from it.
* **Dashboard and Discord** keep a personality-independent facts block (`facts_lines()` in personality.py). Jokes never replace it.
* **Speech text** comes from `spoken_line()` (personality.py:91). A template can be picked only if every slot it uses has a real value:
  * `{time}` needs a stored last-seen time, formatted by `clock.clock_12h()` (backend/core/clock.py:38) from the observation timestamp.
  * `{near}` needs a stored nearby object.
  * Otherwise a slot-free line is used. Nothing is guessed or filled with a placeholder.
* **Normalization** changes only how something is written. It never changes what is said. Times, counts and names keep their value (tested in `test_normalization_never_invents_numbers`).

## Profiles (one per engine family)

| Profile | Benchmark format | Hindi words | English words | Numbers / durations | Used by |
|---|---|---|---|---|---|
| `native_mixed` | D | Devanagari (Roman Hindi converted) | stay in Latin letters | Hindi in Hindi sentences, English in English sentences | **Hima TTS MLX (in use)**, Hima ONNX, Kokoro, macOS Lekha (hi-IN) |
| `phonetic_devanagari` | C | Devanagari | written phonetically in Devanagari (`wallet` → `वॉलेट`) | as above | Indus Pocket TTS (Hindi-only tokenizer) |
| `roman` | A | Roman Hinglish (Devanagari converted back) | Latin | English words | macOS Rishi / Aman (en-IN) |
| `raw_mixed` | B | as written | as written | spelled out, safety clean-up only | benchmark baseline |

* The active engine picks its profile automatically (`speech_profile = auto`).
* VOICE LAB → TEXT PROFILE overrides it for experiments.
* For macOS `say`, the profile follows the voice's locale: a hi-IN voice gets `native_mixed`; an en-IN voice gets `roman`.

## Pipeline (normalize.py:185, in order)

1. **Safety clean-up** removes emojis, markdown, links and repeated punctuation, and turns parentheses into pauses: `(zone A)!!!` becomes `, zone A!`.
2. **Pronunciation overrides** come from the user dictionary in VOICE LAB.
   * Whole words, case-insensitive, longest first. They run before everything else, so no later rule rewrites them.
   * Stored in the local SQLite settings (`pronunciations`), at most 300 entries, with each change audited.
3. **Clock times** become English words:
   * `8:35 PM` → `eight thirty-five PM`; `20:05` → `eight oh five PM`.
   * `:00` is dropped (`eight PM`) and `IST` is stripped.
   * Indians say clock times in English even mid-Hindi sentence ("saade aath" phrasing is avoided because it rounds the time).
4. **Durations** follow the sentence's language:
   * Hindi sentence: `2 minutes ago` → `दो मिनट पहले`.
   * English sentence: `two minutes ago`.
   * A sentence counts as Hindi if it contains Devanagari or at least two unambiguous Roman-Hindi words (`_hindi_context`, normalize.py:268).
5. **Abbreviations** are expanded: `e.g.`, `vs`, `USB` → `U S B`, `AI` → `A I`, `mins`, and so on.
6. **Remaining numbers** become words, with the same language rule.
7. **Script handling**, per profile:
   * Roman Hindi → Devanagari for about 200 common chat words (`bhai gayab hai` → `भाई गायब है`).
   * Short words that are also English (`to`, `me`, `main`, `the`, `do`, …; the list is `AMBIGUOUS`, normalize.py:264) convert only inside a sentence that already has two unambiguous Hindi words. So `camera me nahi dikh raha` converts, and `talk to me` does not.
   * `phonetic_devanagari` additionally writes known English words in Devanagari (`EN_DEV`, about 120 words).
   * `roman` maps Devanagari back to Roman Hinglish.
8. **Prosody punctuation**: Devanagari sentences end with `।`, which gives the Hindi models a clearer sentence-final fall and pause. Spacing is tidied and a final stop is guaranteed.

Every rule that fired is listed in `Normalized.steps`. VOICE LAB shows the original, the spoken form and the steps side by side.

## Examples (real output of the current code)

| Input | `native_mixed` (Hima) | `phonetic_devanagari` (Indus) | `roman` (en-IN voices) |
|---|---|---|---|
| Bhai, wallet gayab hai 💀. Last seen at 8:35 PM. | भाई, wallet गायब है। Last seen at eight thirty-five PM. | भाई, वॉलेट गायब है। लास्ट सीन ऐट एट थर्टी-फ़ाइव पी एम। | Bhai, wallet gayab hai. Last seen at eight thirty-five PM. |
| Your wallet was last seen 2 minutes ago near the laptop. | Your wallet was last seen two minutes ago near the laptop. | योर वॉलेट वॉज़ लास्ट सीन टू मिनट्स अगो नियर द लैपटॉप। | Your wallet was last seen two minutes ago near the laptop. |
| भाई, कैमरा disconnect हो गया। अब मैं literally अंधा हूँ। | (unchanged) | भाई, कैमरा डिसकनेक्ट हो गया। अब मैं लिटरली अंधा हूँ। | Bhai, camera disconnect ho gaya. Ab main literally andha hoon. |
| Coke 20:05 pe desk se gayab hua (zone A)!!! | Coke eight oh five PM पे desk से गायब हुआ, zone A! | कोक एट ओ फ़ाइव पी एम पे डेस्क से गायब हुआ, ज़ोन अ! | Coke eight oh five PM pe desk se gayab hua, zone A! |
| Talk to me, ECHO. | Talk to me, ECHO. | Talk to me, इको। | Talk to me, ECHO. |

## Why English object names stay in Latin script

Kokoro reads each clause through espeak-ng, which switches to English pronunciation for Latin-script words: `wallet` stays an English word rather than a Hindi spelling of one. The Hima tokenizer and voices were trained on Hindi with embedded English, and the model card shows mixed-script input.

In the benchmark (docs/VOICE_MODEL_EVALUATION.md), Hima's format D (native mixed) and format C (phonetic Devanagari) were both generated for all 15 sentences, so the difference can be heard directly in `output/voice_comparison/index.html`.

Format D is the default because it keeps product and object names spelled the way the user wrote them.

* For Hima, the ASR round trip did not show C to be more intelligible (Siddharth: D 0.186 vs C 0.193 mean skeleton CER).
* For Kokoro hm_omega, C scored better than D (0.113 vs 0.158). The default voice, hm_psi, was measured only in D (0.107, the best overall). Try VOICE LAB → TEXT PROFILE → `phonetic_devanagari` with hm_psi and listen.

If a particular name comes out wrong, add it to the pronunciation dictionary. Example: `Coke` → `कोक`, which the Coke-specific ECHO BRO lines already use.

## ECHO BRO rules (personality.py:66-104)

* Several alternatives per event; one is picked deterministically per event, so the same alert sounds the same if replayed and can be cached.
* Object-specific lines exist: Coke, Coca and Cola get "भाई, कोक का कैन नहीं दिख रहा। अब मैंने तो नहीं पिया।"
* Camera failure: "भाई, कैमरा disconnect हो गया। अब मैं literally अंधा हूँ।" Monitoring confirmations are in `REPLIES` (personality.py:189+).
* Humour never adds an observation and never blames a person (tested in `test_echo_bro_never_accuses_anyone`).
* "अब मैंने तो नहीं पिया" ("well, I didn't drink it") is about ECHO itself, not anyone else.
* Unconfirmed states say so: "शायद … अभी पक्का नहीं है।"

## Limits (honest)

* The lexicons are hand-written and small: about 200 Roman-Hindi words and about 120 English words. An unknown Roman-Hindi word stays in Latin letters and is read with whatever English-like pronunciation the model has.
* Roman Hindi is ambiguous by nature. `main` can be "मैं" (I) or English "main", and `the` can be "थे" or English "the". The two-word rule avoids most wrong conversions but not all.
* Numbers above 99,999 are read digit by digit in Hindi. ECHO never needs that for alerts.
* There is no automatic grapheme-to-phoneme for English inside `phonetic_devanagari`. Words outside `EN_DEV` stay in Latin script, and the Indus tokenizer then spells them out poorly. This is one reason Indus is not the default.
