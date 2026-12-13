"""Speech normalization: turns display text into what a particular TTS engine should be given.

ECHO keeps four representations apart:

    canonical event (facts from memory)  ->  dashboard text  /  Discord message  /  speech text
                                                                                   |
                                                         normalize(speech_text, profile) -> engine input

This module only handles the last arrow. It never changes *what* is said (object identity, times and durations
come from the facts); it changes *how it is written* so a given engine pronounces it well:

* Roman Hinglish -> Devanagari for known Hindi words ("bhai gayab hai" -> "भाई गायब है")
* English words: kept in Latin script, or written phonetically in Devanagari ("wallet" -> "वॉलेट"), per profile
* user / object pronunciation overrides (exact-word, case-insensitive), applied first
* clock times -> English words ("8:35 PM" -> "eight thirty-five PM"), durations -> Hindi words ("2 minutes ago" -> "दो मिनट पहले")
* other numbers -> Hindi words; abbreviations expanded; emojis, markdown and repeated punctuation removed

Every applied rule is recorded in ``Normalized.steps`` so the dashboard can show the original and the result.
Pure Python, no model, no network; deterministic.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------------- lexicons
# Roman-script Hindi as people type it in chats -> Devanagari. Only unambiguous, common words.
ROMAN_HI: dict[str, str] = {
    "bhai": "भाई", "bhaiya": "भैया", "yaar": "यार", "boss": "बॉस", "hai": "है", "hain": "हैं", "ho": "हो", "hoon": "हूँ", "hu": "हूँ", "hun": "हूँ",
    "tha": "था", "thi": "थी", "the": "थे", "gaya": "गया", "gayi": "गई", "gaye": "गए", "gayab": "गायब", "ghayab": "गायब",
    "nahi": "नहीं", "nahin": "नहीं", "na": "ना", "mat": "मत", "haan": "हाँ", "ha": "हाँ", "theek": "ठीक", "thik": "ठीक", "accha": "अच्छा", "acha": "अच्छा",
    "dikh": "दिख", "dikha": "दिखा", "dikhi": "दिखी", "dikhe": "दिखे", "raha": "रहा", "rahi": "रही", "rahe": "रहे", "rakh": "रख", "rakhna": "रखना",
    "rakhunga": "रखूँगा", "rakho": "रखो", "nazar": "नज़र", "wapas": "वापस", "vapas": "वापस", "aa": "आ", "aaya": "आया", "aayi": "आई",
    "mein": "में", "me": "में", "pe": "पे", "par": "पर", "se": "से", "ko": "को", "ka": "का", "ki": "की", "ke": "के", "aur": "और", "ya": "या",
    "kya": "क्या", "kahan": "कहाँ", "kidhar": "किधर", "kab": "कब", "kyun": "क्यों", "kaise": "कैसे", "kuch": "कुछ", "sab": "सब", "abhi": "अभी",
    "ab": "अब", "toh": "तो", "to": "तो", "bhi": "भी", "hi": "ही", "sirf": "सिर्फ़", "bas": "बस", "aaj": "आज", "kal": "कल", "pehle": "पहले",
    "baad": "बाद", "paas": "पास", "jagah": "जगह", "apni": "अपनी", "apna": "अपना", "apne": "अपने", "mera": "मेरा", "meri": "मेरी", "mere": "मेरे",
    "tera": "तेरा", "teri": "तेरी", "tere": "तेरे", "tumhara": "तुम्हारा", "tumhari": "तुम्हारी", "tumhare": "तुम्हारे", "main": "मैं", "mai": "मैं",
    "mujhe": "मुझे", "maine": "मैंने", "tum": "तुम", "tu": "तू", "aap": "आप", "batana": "बताना", "bata": "बता", "bataunga": "बताऊँगा",
    "dunga": "दूँगा", "doonga": "दूँगा", "kar": "कर", "karo": "करो", "karna": "करना", "karunga": "करूँगा", "kiya": "किया", "di": "दी", "diya": "दिया",
    "shuru": "शुरू", "chalu": "चालू", "chaalu": "चालू", "badla": "बदला", "badli": "बदली", "badal": "बदल", "chinta": "चिंता", "chill": "चिल",
    "shayad": "शायद", "andha": "अंधा", "neeche": "नीचे", "niche": "नीचे", "upar": "ऊपर", "chupchap": "चुपचाप",
    "chugli": "चुगली", "piya": "पिया", "dekh": "देख", "dekho": "देखो", "chal": "चल", "chalo": "चलो", "sakta": "सकता", "sakte": "सकते",
    "kuchh": "कुछ", "naya": "नया", "pata": "पता", "sahi": "सही", "galat": "ग़लत", "kaun": "कौन",
    "ghante": "घंटे", "ghanta": "घंटा", "din": "दिन", "yaad": "याद", "dhyan": "ध्यान", "pehchaan": "पहचान",
    "hua": "हुआ", "hui": "हुई", "hue": "हुए", "wala": "वाला", "wali": "वाली", "wale": "वाले", "ek": "एक", "do": "दो", "teen": "तीन", "char": "चार", "paanch": "पाँच",
}

# English words written phonetically in Devanagari (used by the "devanagari" Latin policy, and for user-visible hints).
EN_DEV: dict[str, str] = {
    "wallet": "वॉलेट", "coke": "कोक", "can": "कैन", "laptop": "लैपटॉप", "headphones": "हेडफ़ोन्स", "headphone": "हेडफ़ोन",
    "discord": "डिस्कॉर्ड", "camera": "कैमरा", "keys": "कीज़", "key": "की", "phone": "फ़ोन", "bottle": "बॉटल", "charger": "चार्जर",
    "notebook": "नोटबुक", "desk": "डेस्क", "mouse": "माउस", "keyboard": "कीबोर्ड", "mug": "मग", "watch": "वॉच", "glasses": "ग्लासेज़",
    "last": "लास्ट", "seen": "सीन", "at": "ऐट", "case": "केस", "closed": "क्लोज़्ड", "disconnect": "डिसकनेक्ट", "connected": "कनेक्टेड",
    "literally": "लिटरली", "time": "टाइम", "ready": "रेडी", "interesting": "इंटरेस्टिंग", "monitoring": "मॉनिटरिंग", "done": "डन",
    "check": "चेक", "okay": "ओके", "ok": "ओके", "alert": "अलर्ट", "rule": "रूल", "privacy": "प्राइवेसी", "mode": "मोड", "on": "ऑन", "off": "ऑफ़",
    "welcome": "वेलकम", "back": "बैक", "please": "प्लीज़", "sorry": "सॉरी", "update": "अपडेट", "screen": "स्क्रीन", "zone": "ज़ोन",
    "left": "लेफ़्ट", "right": "राइट", "of": "ऑफ़", "the": "द", "is": "इज़", "and": "एंड", "a": "अ", "it": "इट", "my": "माय", "your": "योर",
    "seconds": "सेकंड्स", "minutes": "मिनट्स", "hours": "आवर्स", "o'clock": "ओ क्लॉक", "oh": "ओ", "pm": "पी एम", "am": "ए एम",
    "one": "वन", "two": "टू", "three": "थ्री", "four": "फ़ोर", "five": "फ़ाइव", "six": "सिक्स", "seven": "सेवन", "eight": "एट", "nine": "नाइन",
    "ten": "टेन", "eleven": "इलेवन", "twelve": "ट्वेल्व", "thirteen": "थर्टीन", "fourteen": "फ़ोर्टीन", "fifteen": "फ़िफ़्टीन",
    "sixteen": "सिक्सटीन", "seventeen": "सेवनटीन", "eighteen": "एटीन", "nineteen": "नाइनटीन", "twenty": "ट्वेंटी", "thirty": "थर्टी",
    "forty": "फ़ोर्टी", "fifty": "फ़िफ़्टी", "echo": "इको", "rules": "रूल्स", "active": "एक्टिव", "near": "नियर", "was": "वॉज़",
    "ago": "अगो", "minute": "मिनट", "second": "सेकंड", "hour": "आवर", "notebook's": "नोटबुक्स", "table": "टेबल", "bag": "बैग",
}

HI_NUM = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
          "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस "
          "अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन "
          "बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
          "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी "
          "पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()
EN_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
EN_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}

ABBREVIATIONS = {"e.g.": "for example", "i.e.": "that is", "approx.": "approximately", "vs": "versus", "vs.": "versus",
                 "&": "and", "OK": "okay", "Ok": "okay", "USB": "U S B", "AI": "A I", "ID": "I D", "TTS": "T T S", "PTT": "P T T",
                 "No.": "number", "mins": "minutes", "min": "minutes", "secs": "seconds", "sec": "seconds", "hrs": "hours", "hr": "hours"}

_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF️‍⭐⭕⌚-⌛⏩-⏺]")
_DEV = re.compile(r"[ऀ-ॿ]")
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z']*")


def en_number(n: int) -> str:
    """English words for 0..59 (enough for clock minutes and hours)."""
    if n < 20:
        return EN_ONES[n]
    t, o = divmod(n, 10)
    return EN_TENS.get(t, str(n)) + (f"-{EN_ONES[o]}" if o else "")


def hi_number(n: int) -> str:
    """Hindi words for 0..99999 (counts and durations)."""
    if n < 100:
        return HI_NUM[n]
    parts = []
    for size, word in ((100000, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{hi_number(q)} {word}")
    if n:
        parts.append(HI_NUM[n])
    return " ".join(parts)


def spoken_time(h: int, m: int, ampm: str | None) -> str:
    """'8:35 PM' -> 'eight thirty-five PM'; 24-hour input gets AM/PM; ':00' -> 'eight PM'; ':05' -> 'eight oh five'."""
    if ampm is None:
        ampm = "PM" if h >= 12 else "AM"
        h = h % 12 or 12
    hw = en_number(h % 12 or 12)
    if m == 0:
        mw = ""
    elif m < 10:
        mw = f" oh {en_number(m)}"
    else:
        mw = f" {en_number(m)}"
    return f"{hw}{mw} {ampm.upper()}"


# ----------------------------------------------------------------------------------- profiles
@dataclass(frozen=True)
class Profile:
    """How an engine wants its text. latin: 'keep' (English stays in Latin letters), 'devanagari' (phonetic Devanagari),
    'roman' (whole sentence in Roman Hinglish, for English-only voices). roman_hindi: convert known Roman Hindi to Devanagari."""
    name: str
    latin: str = "keep"
    roman_hindi: bool = True
    danda: bool = True              # end Devanagari sentences with "।" (better pauses for Hindi models)
    numbers: str = "hindi"          # counts/durations: hindi words | english words


PROFILES = {
    "native_mixed": Profile("native_mixed"),                                   # format D: Hindi in Devanagari, English in Latin
    "phonetic_devanagari": Profile("phonetic_devanagari", latin="devanagari"),  # format C: everything Devanagari
    "roman": Profile("roman", latin="roman", roman_hindi=False, danda=False, numbers="english"),  # format A: Roman Hinglish
    "raw_mixed": Profile("raw_mixed", roman_hindi=False, danda=False),         # format B: as written, only safety clean-up
}


@dataclass
class Normalized:
    original: str
    text: str
    profile: str
    steps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"original": self.original, "text": self.text, "profile": self.profile, "steps": self.steps}


# ----------------------------------------------------------------------------------- the pipeline
_TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?(?:\s*(AM|PM|am|pm|a\.m\.|p\.m\.)(?![A-Za-z]))?(?:\s*(?:IST|UTC)\b)?")
_DUR = re.compile(r"\b(\d+)\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h|days?|d)\b(\s+ago)?", re.I)
_DUR_HI = {"s": "सेकंड", "min": "मिनट", "h": "घंटे", "d": "दिन"}


def _dur_unit(u: str) -> str:
    u = u.lower()
    if u.startswith("s"):
        return "s"
    if u.startswith("m"):
        return "min"
    if u.startswith("h"):
        return "h"
    return "d"


def _roman_from_dev(word: str) -> str | None:
    rev = _REV_ROMAN.get(word)
    return rev


_REV_ROMAN: dict[str, str] = {}
for _r, _d in ROMAN_HI.items():
    _REV_ROMAN.setdefault(_d, _r)
_REV_ROMAN.update({"मिनट": "minute", "सेकंड": "second", "घंटे": "ghante", "दिन": "din", "कोक": "Coke", "कैमरा": "camera", "वॉलेट": "wallet",
                   "कैमरे": "camera", "करूँगा": "karunga", "पहले": "pehle", "शुरू": "shuru", "पिया": "piya", "ज़रूर": "zaroor",
                   "चीज़ें": "cheezein", "सकता": "sakta", "रिकॉर्ड": "record", "दो": "do", "तक": "tak", "क्या": "kya", "रख": "rakh"})
_REV_ROMAN.update({w: r for r, w in zip(EN_ONES, HI_NUM[:20])})


def normalize(text: str, profile: str | Profile = "native_mixed", overrides: dict[str, str] | None = None) -> Normalized:
    p = PROFILES[profile] if isinstance(profile, str) else profile
    out = Normalized(text, text, p.name)
    t = unicodedata.normalize("NFC", text or "")

    def step(label: str, new: str) -> str:
        if new != t:
            out.steps.append(label)
        return new

    # 1. safety clean-up: emojis, markdown, URLs, repeated punctuation
    t = step("removed emojis", _EMOJI.sub("", t))
    t = step("removed markdown", re.sub(r"[*_`#>|~]+", "", t))
    t = step("removed links", re.sub(r"https?://\S+", "", t))
    t = step("collapsed punctuation", re.sub(r"([!?.,।])\1+", r"\1", re.sub(r"\s*…\s*", ", ", t)))
    t = step("parentheses to pauses", re.sub(r"\s*[()\[\]]\s*", ", ", t))

    # 2. user / object pronunciation overrides (whole words, case-insensitive), first so nothing below rewrites them
    if overrides:
        for word in sorted(overrides, key=len, reverse=True):
            spoken = overrides[word]
            if word and spoken:
                t = step(f"override: {word} → {spoken}", re.sub(rf"(?<![\wऀ-ॿ]){re.escape(word)}(?![\wऀ-ॿ])", spoken, t, flags=re.I))

    # 3. clock times and durations (facts stay identical, only the wording changes)
    def _time(m):
        h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3)
        ap = ap.replace(".", "").upper() if ap else None
        if ap and h > 12:
            ap = None
        return spoken_time(h, mi, ap)
    t = step("times to words", _TIME.sub(_time, t))

    def _dur(m, hindi=True):
        n, unit, ago = int(m.group(1)), _dur_unit(m.group(2)), m.group(3)
        if p.numbers == "english" or not hindi:
            w = {"s": "second", "min": "minute", "h": "hour", "d": "day"}[unit] + ("s" if n != 1 else "")
            return f"{en_number(n) if n < 60 else n} {w}" + (" ago" if ago else "")
        return f"{hi_number(n)} {_DUR_HI[unit]}" + (" पहले" if ago else "")
    t = step("durations to words", _per_sentence(t, lambda sen, hindi: _DUR.sub(lambda m: _dur(m, hindi), sen)))

    # 4. abbreviations
    for a, full in ABBREVIATIONS.items():
        t = step(f"abbreviation: {a}", re.sub(rf"(?<!\w){re.escape(a)}(?!\w)", full, t))

    # 5. remaining numbers
    def _num(m, hindi=True):
        n = int(m.group(0))
        if (p.numbers == "english" or not hindi) and n < 60:
            return en_number(n)
        return hi_number(n) if n < 100000 else " ".join(HI_NUM[int(c)] for c in m.group(0))
    t = step("numbers to words", _per_sentence(t, lambda sen, hindi: re.sub(r"(?<![\w.])\d+(?![\w.])", lambda m: _num(m, hindi), sen)))

    # 6. script handling
    if p.roman_hindi:
        t = step("Roman Hindi → Devanagari", re.sub(r"[^.!?।]+[.!?।]?", lambda s: _roman_sentence(s.group(0)), t))
    if p.latin == "devanagari":
        t = step("English → phonetic Devanagari", _LATIN_WORD.sub(lambda m: EN_DEV.get(m.group(0).lower(), m.group(0)), t))
    elif p.latin == "roman":
        t = step("Devanagari → Roman Hinglish", re.sub("[\u0900-\u0963\u0966-\u097F]+", lambda m: _roman_from_dev(m.group(0)) or m.group(0), t))
        t = t.replace("\u0964", ".")
        t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)

    # 7. punctuation for prosody
    if p.danda:
        t = step("sentence ends", re.sub(r"(?<=[ऀ-ॿ])\s*\.(\s|$)", r"।\1", t))
    t = re.sub(r"\s+([,.!?।])", r"\1", t)
    t = re.sub(r"([,.!?।])(?=[^\s,.!?।])", r"\1 ", t)
    t = re.sub(r"(,\s*)+", ", ", t)
    t = re.sub(r",\s*([.!?।])", r"\1", t)                   # "(zone A)!" -> "zone A!" not "zone A, !"
    t = re.sub(r"\s{2,}", " ", t).strip(" ,")
    if t and t[-1] not in ".!?।":
        t += "।" if (p.danda and _DEV.search(t)) else "."
    out.text = t
    return out


# Short Roman words that are also English (or too ambiguous alone). They become Hindi only inside a sentence that
# already contains at least two unambiguous Roman Hindi words: "camera me nahi dikh raha" yes, "talk to me" no.
AMBIGUOUS = {"to", "the", "do", "me", "main", "hi", "ha", "na", "par", "ho", "ki", "ke", "ka", "se", "pe", "aa", "ab", "bhi",
             "kal", "din", "ek", "char", "di", "tu", "mat", "bas", "sab", "chal", "kar", "mai", "hu", "bata", "dekh", "rakh", "badal", "wale", "teen"}


def _hindi_context(sentence: str) -> bool:
    """Devanagari, or at least two unambiguous Roman Hindi words: speak numbers and durations in Hindi."""
    if _DEV.search(sentence):
        return True
    return sum(1 for w in _LATIN_WORD.findall(sentence) if w.lower() in ROMAN_HI and w.lower() not in AMBIGUOUS) >= 2


def _per_sentence(text: str, fn) -> str:
    return re.sub("[^.!?\u0964]+[.!?\u0964]?", lambda s: fn(s.group(0), _hindi_context(s.group(0))), text)


def _roman_sentence(sentence: str) -> str:
    words = _LATIN_WORD.findall(sentence)
    sure = sum(1 for w in words if w.lower() in ROMAN_HI and w.lower() not in AMBIGUOUS)
    def conv(m):
        w = m.group(0).lower()
        if w not in ROMAN_HI or (w in AMBIGUOUS and sure < 2):
            return m.group(0)
        return ROMAN_HI[w]
    return _LATIN_WORD.sub(conv, sentence)


def has_devanagari(text: str) -> bool:
    return bool(_DEV.search(text or ""))
