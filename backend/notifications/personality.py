"""ECHO's voice: a factual summary plus an optional personality line.

The facts are built first, from stored observations only, and are never changed
by the personality layer. The on-screen flavour line is chosen from fixed
templates (deterministic per event). The spoken Hinglish line is picked at
random from short templates, never the same one twice in a row for an object.
No line names or blames a person; "someone took it" lines are used only when the
empty desk is visible where the object was.
"""
from __future__ import annotations

import hashlib
import itertools
import re
import threading

PERSONALITIES = ("echo_bro", "hinglish", "professional", "friendly", "sarcastic", "minimal")
BRO = ("echo_bro", "hinglish")      # personalities that answer in Hinglish

TITLES = {
    "object_missing": {
        "professional": "{Name} no longer visible", "friendly": "Heads up: I can't see your {name}",
        "hinglish": "BHAI, {NAME} GAYAB HAI. 💀", "sarcastic": "Your {name} has left the chat", "minimal": "{Name}: not visible"},
    "missing_unconfirmed": {
        "professional": "{Name} possibly not visible (unconfirmed)", "friendly": "I might have lost sight of your {name}",
        "hinglish": "{Name} shayad gayab hai (abhi confirm nahi)", "sarcastic": "{Name} might be playing hide and seek",
        "minimal": "{Name}: maybe not visible"},
    "object_reappeared": {
        "professional": "{Name} visible again", "friendly": "Found it: your {name} is back",
        "hinglish": "{Name} wapas dikh raha hai. Case closed.", "sarcastic": "{Name} has returned from its side quest",
        "minimal": "{Name}: visible again"},
    "object_moved": {
        "professional": "{Name} moved", "friendly": "Your {name} moved", "hinglish": "{Name} ki location change hui hai",
        "sarcastic": "{Name} went on a little trip", "minimal": "{Name}: moved"},
    "occlusion_prolonged": {
        "professional": "{Name} not visible: last location covered", "friendly": "Something is covering your {name}",
        "hinglish": "Camera mein {name} dikh nahi raha", "sarcastic": "{Name} is hiding under something",
        "minimal": "{Name}: covered?"},
    "camera_unavailable": {
        "professional": "Camera unavailable", "friendly": "I lost my camera", "hinglish": "Camera disconnect ho gaya",
        "sarcastic": "I am literally blind right now", "minimal": "Camera: unavailable"},
    "camera_restored": {
        "professional": "Camera restored", "friendly": "Camera is back", "hinglish": "Camera wapas aa gaya",
        "sarcastic": "I can see again. Miss me?", "minimal": "Camera: back"},
    "zone_new_object": {
        "professional": "New object in {zone}", "friendly": "Something new appeared in {zone}", "hinglish": "{zone} mein kuch naya aaya hai",
        "sarcastic": "{zone} has a new resident", "minimal": "{zone}: new object"},
    "person_returned": {
        "professional": "Someone is at the desk", "friendly": "Welcome back", "hinglish": "Welcome back, boss",
        "sarcastic": "Oh, you're back", "minimal": "Desk: person present"},
}

FLAVOUR = {
    "object_missing": {
        "hinglish": ["Last time {near_hi} tha.", "Main sirf itna bata sakta hoon ki camera ko ab nahi dikh raha.",
                     "Investigation department abhi under development hai."],
        "sarcastic": ["Investigation department is still under development.", "I only know it's not visible. I'm a camera, not a detective."],
        "friendly": ["It was last seen {near_en}."], "professional": [], "minimal": []},
    "object_reappeared": {"hinglish": ["Sab theek hai, chill."], "sarcastic": ["Crisis averted. Probably."],
                          "friendly": ["Good to see it again."], "professional": [], "minimal": []},
    "camera_unavailable": {"hinglish": ["Mera camera disconnect ho gaya. Ab main literally andha hoon."],
                           "sarcastic": ["Until it's back I can't tell you anything about your desk."],
                           "friendly": ["Until it's back I can't watch your things, and I won't guess."], "professional": [], "minimal": []},
    "occlusion_prolonged": {"hinglish": ["{occluder} might be covering it."], "sarcastic": ["{occluder} might be covering it."],
                            "friendly": ["{occluder} might be covering it."], "professional": [], "minimal": []},
}


# ------------------------------------------------------------------------------------------ spoken Hinglish lines
# What ECHO *says* (the Hinglish personalities): short, casual, a bit sarcastic, in Devanagari + English, written for
# the speech normalizer and the Hima voice. Rules:
#   * a line never adds an observation: object, time and place come from memory only;
#   * "not_visible" lines only say it can't be seen  -> the only lines used when the location is COVERED;
#   * "gone" lines say it's gone / missing           -> also used when the location looks empty or there is no match;
#   * "taken" lines say someone may have taken it    -> ONLY when the empty desk is visible where it was (removal evidence);
#   * no line names or blames a person; a line is picked at random, never the same one twice in a row for an object.
# Generic lines agree in gender with the object via {tera} {apna} {raha} {tha} {gaya} {aaya} {uthaya}.
GENERIC_LINES = {
    "not_visible": ["भाई, {apna} {object} चेक कर।", "भाई, {tera} {object} नहीं दिख {raha}।",
                    "भाई, {object} अभी यहीं {tha}। अब नहीं दिख {raha}।",
                    "भाई, {object} नहीं दिख {raha}। मैं नज़र रख रहा था, पकड़ने थोड़ी जा सकता हूँ।",
                    "भाई, {apna} {object} देख ले। मेरी ड्यूटी देखने की है, सिक्योरिटी गार्ड की नहीं।",
                    "भाई, {object} नहीं दिख {raha}। अपना सामान संभाल के रखा कर।",
                    "भाई, {object} कहीं दिख नहीं {raha}। एक बार देख ले।", "भाई, ज़रा {object} देख ले। मुझे नहीं दिख {raha}।"],
    "gone": ["भाई, {object} गायब है!", "भाई, {object} का कुछ सीन लग रहा है।", "भाई, {tera} {object} कहाँ {gaya}?"],
    "taken": ["भाई, {object} की जगह खाली है। लगता है कोई ले गया।", "भाई, {object} की जगह खाली दिख रही है। किसी ने {uthaya} लगता है।"],
    "back": ["भाई, मिल गया। Case closed.", "भाई, {object} वापस {aaya}।", "भाई, मिल गया तेरा सामान। Chill कर।", "भाई, investigation खत्म।",
             "भाई, {object} वापस दिख {raha} है। सब बढ़िया।", "{object} वापस {aaya} भाई। टेंशन ख़त्म।"],
}
# Object-specific lines (matched on the head noun, i.e. the end, of the registered name), used instead of the generic ones when present.
OBJECT_LINES = [
    (("wallet", "purse"), {
        "gone": ["भाई, वॉलेट गायब है!", "भाई, तेरा वॉलेट कहाँ गया?"],
        "not_visible": ["भाई, अपना वॉलेट चेक कर।", "भाई, वॉलेट नहीं दिख रहा। मेरे पे मत डालना।", "भाई, वॉलेट का कुछ सीन लग रहा है।",
                        "भाई, वॉलेट कैमरे में नहीं दिख रहा। एक बार जेब चेक कर।"],
        "taken": ["भाई, लगता है कोई वॉलेट ले गया।"],
        "back": ["भाई, वॉलेट मिल गया। Case closed.", "भाई, वॉलेट वापस आ गया। सब बढ़िया।"]}),
    (("coke", "coca cola", "cola", "coke can", "cola can"), {
        "gone": ["भाई, कोक का कैन गायब है!", "भाई, तेरी कोक कहाँ गई?", "भाई, कोक बचा के रखनी थी ना?"],
        "not_visible": ["भाई, कोक नहीं दिख रही। मैंने तो नहीं पी।", "भाई, तेरी कोक का कुछ सीन हो गया।",
                        "भाई, कोक का कैन नहीं दिख रहा। अब मैंने तो नहीं पिया।"],
        "taken": ["भाई, कोक की जगह खाली है। किसी ने उठा ली लगता है।"],
        "back": ["भाई, कोक वापस आ गई। Case closed.", "भाई, कोक मिल गई। Chill कर।"]}),
    (("notebook", "diary", "copy"), {
        "gone": ["भाई, नोटबुक गायब है!", "भाई, नोटबुक गई। पढ़ाई का क्या होगा?", "भाई, नोटबुक गायब। अब असाइनमेंट कैसे करेगा?"],
        "not_visible": ["भाई, तेरी नोटबुक नहीं दिख रही।", "भाई, अपनी नोटबुक ढूँढ ले।", "भाई, नोटबुक कैमरे में नहीं दिख रही। एक बार देख ले।"],
        "back": ["भाई, नोटबुक मिल गई। पढ़ाई चालू रख।", "भाई, नोटबुक वापस आ गई। Case closed."]}),
    (("blue pen",), {
        "gone": ["भाई, ब्लू पेन गायब है!", "भाई, तेरा पेन कहाँ गया?", "भाई, एक और पेन गया।", "भाई, पेन संभाल के रखा कर।"],
        "not_visible": ["भाई, ब्लू पेन नहीं दिख रहा। फिर से।", "भाई, ब्लू पेन कैमरे में नहीं दिख रहा। देख ले ज़रा।"],
        "back": ["भाई, ब्लू पेन मिल गया। इस बार संभाल के रख।"]}),
    (("pen",), {
        "gone": ["भाई, तेरा पेन कहाँ गया?", "भाई, एक और पेन गया।", "भाई, पेन संभाल के रखा कर।"],
        "not_visible": ["भाई, पेन नहीं दिख रहा। फिर से।", "भाई, पेन कैमरे में नहीं दिख रहा। देख ले ज़रा।"],
        "back": ["भाई, पेन मिल गया। इस बार संभाल के रख।"]}),
    (("phone", "mobile", "iphone"), {
        "gone": ["भाई, फोन गायब है!"],
        "not_visible": ["भाई, अपना फोन चेक कर।", "भाई, तेरा फोन नहीं दिख रहा।", "भाई, फोन का कुछ सीन है।", "भाई, फोन ढूँढ ले। मज़ाक नहीं कर रहा।"],
        "back": ["भाई, फोन मिल गया। Chill कर।", "भाई, फोन वापस आ गया। Case closed."]}),
]
OTHER_SPOKEN = {
    "missing_unconfirmed": ["भाई, {object} शायद नहीं दिख {raha}। अभी पक्का नहीं है।"],
    "object_moved": ["भाई, {object} की जगह बदली है।", "भाई, {object} अब {zone} में है।"],
    "occlusion_prolonged": ["भाई, {object} वाली जगह काफ़ी देर से ढकी हुई है।"],
    "camera_unavailable": ["भाई, कैमरा disconnect हो गया। अब मैं literally अंधा हूँ।", "भाई, कैमरा चेक कर। मुझे कुछ नहीं दिख रहा।",
                           "भाई, कैमरा बंद हो गया। तब तक मैं कुछ नहीं बोल सकता।"],
    "camera_restored": ["कैमरा वापस आ गया भाई। फिर से नज़र रख रहा हूँ।", "भाई, कैमरा चालू। Monitoring फिर से शुरू।"],
    "zone_new_object": ["भाई, {zone} में कुछ नया आया है।"],
    "person_returned": ["Welcome back भाई।"],
}
# Hindi grammatical gender of common desk objects (default masculine). Only used to agree verbs/possessives.
FEMININE = {"bottle", "notebook", "coke", "cola", "watch", "key", "keys", "book", "diary", "copy", "cap", "chair", "pencil",
            "scissors", "ghadi", "spectacles", "kitab", "chabi", "lamp", "plant", "can of coke", "cycle", "diary"}
_G = {"m": {"tera": "तेरा", "apna": "अपना", "raha": "रहा", "tha": "था", "gaya": "गया", "aaya": "आ गया", "uthaya": "उठाया"},
      "f": {"tera": "तेरी", "apna": "अपनी", "raha": "रही", "tha": "थी", "gaya": "गई", "aaya": "आ गई", "uthaya": "उठाई"}}
_last_line: dict[str, str] = {}
_line_lock = threading.Lock()


def _words(name: str) -> list[str]:
    return re.findall(r"[a-z]+", (name or "").lower())


def _gender(name: str) -> str:
    w = _words(name)
    return "f" if w and (w[-1] in FEMININE or " ".join(w) in FEMININE) else "m"


def object_lines(name: str) -> dict | None:
    w = _words(name)
    joined = " ".join(w)
    for keys, table in OBJECT_LINES:
        for k in keys:
            if joined == k or joined.endswith(" " + k):            # the head noun decides: "phone stand" is not a phone
                return table
    return None


def _choose(pool: list[str], key: str, rng) -> str | None:
    if not pool:
        return None
    with _line_lock:
        prev = _last_line.get(key)
        options = [x for x in pool if x != prev] or pool
        line = rng.choice(options)
        _last_line[key] = line
    return line


def spoken_line(kind: str, facts: dict, seed: str | None = None, speak_last_seen: bool = False, rng=None) -> str | None:
    """A random Hinglish line for an event, or None. Slots come only from ``facts``. ``seed`` makes the choice
    reproducible (tests); otherwise it is random, and never the same line twice in a row for the same object."""
    import random as _random
    rng = rng or (_random.Random(seed) if seed is not None else _random.SystemRandom())
    name = (facts.get("name") or "").strip()
    slots = {"object": name or "object", "zone": facts.get("zone"), **_G[_gender(name)]}
    if kind in ("object_missing", "object_reappeared"):
        specific = object_lines(name) or {}
        if kind == "object_reappeared":
            groups = ["back"]
        elif facts.get("cause") == "occlusion":
            groups = ["not_visible"]                      # covered: say it can't be seen, nothing more
        else:
            groups = ["not_visible", "gone"] + (["taken"] if facts.get("removal_evidence") else [])
        pool = [x for g in groups for x in specific.get(g, [])] or [x for g in groups for x in GENERIC_LINES.get(g, [])]
        key = f"{name.lower()}|{'back' if kind == 'object_reappeared' else 'missing'}"
    else:
        pool = OTHER_SPOKEN.get(kind, [])
        key = f"{name.lower()}|{kind}"
    pool = [t for t in pool if all(slots.get(k) for k in re.findall(r"{(\w+)}", t))]
    line = _choose(pool, key, rng)
    if line is None:
        return None
    line = line.format(**slots)
    if speak_last_seen and kind == "object_missing" and facts.get("last_seen_clock"):
        line += f" Last seen, {facts['last_seen_clock']}."         # the stored time of the last sighting, never estimated
    return line


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _pick(options: list[str], key: str) -> str | None:
    if not options:
        return None
    i = int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(options)
    return options[i]


def render(kind: str, personality: str, facts: dict, seed: str = "", speak_last_seen: bool = False, random_line: bool = True) -> dict:
    """Return {title, flavour, facts_text, text}. ``facts`` keys: name, zone, near, last_seen, first_absent, confirmed, occluder."""
    p = personality if personality in PERSONALITIES else "professional"
    tp = "hinglish" if p == "echo_bro" else p              # ECHO BRO shows the Hinglish titles on screen / Discord
    name = facts.get("name") or "object"
    fmt = {"name": name, "Name": _cap(name), "NAME": name.upper(), "zone": facts.get("zone") or "the zone",
           "near_hi": (f"{facts['near']} ke paas" if facts.get("near") else (facts.get("zone") or "desk pe")),
           "near_en": (f"near the {facts['near']}" if facts.get("near") else (f"in {facts['zone']}" if facts.get("zone") else "on the desk")),
           "occluder": _cap(facts.get("occluder") or "Something")}
    title = TITLES.get(kind, {}).get(tp) or TITLES.get(kind, {}).get("professional") or kind.replace("_", " ")
    title = title.format(**fmt)
    opts = FLAVOUR.get(kind, {}).get(tp, [])
    if kind == "object_missing" and tp == "hinglish" and not (facts.get("near") or facts.get("zone")):
        opts = opts[1:]
    flavour = _pick(opts, seed + kind + tp)
    flavour = flavour.format(**fmt) if flavour else None
    facts_text = facts_lines(kind, facts)
    text = " ".join(x for x in (title + ".", flavour) if x)
    spoken = (spoken_line(kind, facts, None if random_line else seed, speak_last_seen) if p in BRO else None) or text
    return {"title": title, "flavour": flavour, "facts_text": facts_text, "text": text, "spoken": spoken}


def facts_lines(kind: str, f: dict) -> str:
    """Plain factual summary, independent of personality."""
    name = _cap(f.get("name") or "object")
    lines = []
    if kind in ("object_missing", "missing_unconfirmed"):
        lines.append(f"Object: {name}")
        lines.append("Event: no longer visible to the camera" + (" (NOT yet confirmed)" if kind == "missing_unconfirmed" else ""))
        cause = {"occlusion": "its last location is covered (not evidence that it was removed)",
                 "location empty": "the empty desk is visible where it was",
                 "no match": "not found by the camera"}.get(f.get("cause") or "")
        if cause:
            lines.append(f"Why: {cause}")
        loc = ", ".join(x for x in (f.get("zone"), f"near {f['near']}" if f.get("near") else None) if x)
        if loc:
            lines.append(f"Last confirmed location: {loc}")
        for label, key in (("Last seen", "last_seen"), ("First absent observation", "first_absent"), ("Confirmed", "confirmed")):
            if f.get(key):
                lines.append(f"{label}: {f[key]}")
    elif kind == "object_reappeared":
        lines.append(f"Object: {name}")
        lines.append("Event: visible again after a confirmed absence")
        if f.get("zone"):
            lines.append(f"Location: {f['zone']}")
        if f.get("confirmed"):
            lines.append(f"Confirmed: {f['confirmed']}")
        if f.get("absent_for"):
            lines.append(f"Was not visible for: {f['absent_for']}")
    elif kind == "object_moved":
        lines.append(f"Object: {name}")
        lines.append(f"Moved: {f.get('from_zone') or 'previous location'} → {f.get('zone') or 'new location'}")
        if f.get("confirmed"):
            lines.append(f"Confirmed: {f['confirmed']}")
    elif kind == "occlusion_prolonged":
        lines.append(f"Object: {name}")
        lines.append("Event: last location covered; cannot confirm whether it is still there")
        if f.get("confirmed"):
            lines.append(f"Since: {f['confirmed']}")
    elif kind in ("camera_unavailable", "camera_restored"):
        lines.append(f"Camera: {f.get('camera') or 'camera'}")
        lines.append("Event: " + ("no frames; object monitoring paused, no missing-object conclusions are drawn"
                                  if kind == "camera_unavailable" else "frames are arriving again; revalidating the scene"))
        if f.get("confirmed"):
            lines.append(f"At: {f['confirmed']}")
    else:
        for k, v in f.items():
            if v:
                lines.append(f"{k}: {v}")
    if f.get("rule"):
        lines.append(f"Rule: {f['rule']}")
    return "\n".join(lines)


# Spoken / chat replies for tool results ------------------------------------------------
REPLIES = {
    "monitoring_started": {"echo_bro": ["Monitoring shuru kar di hai. Kuch badla toh bata doonga."],
                           "hinglish": "Monitoring shuru kar di hai.", "default": "Monitoring started."},
    "enroll_prompt": {"echo_bro": ["Theek hai bhai. Dashboard pe sahi box confirm kar, phir main {name} yaad rakhunga."],"hinglish": "Theek hai. Dashboard pe sahi box confirm karo, phir main {name} yaad rakhunga.",
                      "default": "Okay. Confirm the right box on the dashboard and I'll remember it as your {name}."},
    "enrolled": {"echo_bro": ["Done bhai. Ab main tera {name} pehchaan sakta hoon. Desk pe rakh de."], "hinglish": "Done. Ab main tumhara {name} pehchaan sakta hoon. Desk pe rakho.",
                 "default": "Done. I'll remember your {name}. Put it on the desk."},
    "watch_created": {"echo_bro": ["Theek hai bhai, {name} pe nazar rakh raha hoon. Gayab hua toh {via} pe bata doonga.",
                                   "Done bhai. {name} pe nazar hai, kuch badla toh {via} pe bata doonga.",
                                   "Chinta mat kar bhai, {name} ki monitoring chalu hai. Gayab hua toh {via} pe bataunga."],
                      "hinglish": "Theek hai, {name} pe nazar rakhunga. Gayab hua toh {via} pe bataunga.",
                      "default": "Okay, I'm watching your {name}. If it disappears I'll tell you on {via}."},
    "not_registered": {"echo_bro": ["Bhai, mujhe {name} naam ka koi object yaad nahi hai."], "hinglish": "Mujhe {name} naam ka koi object yaad nahi hai.",
                       "default": "I don't have an object called {name} registered."},
    "clarify": {"echo_bro": ["Bhai, main samjha nahi. {question}"], "hinglish": "Main samjha nahi. {question}", "default": "I didn't get that. {question}"},
}


_turn = itertools.count()


def reply(key: str, personality: str, **kw) -> str:
    """Chat/dashboard reply (Roman Hinglish for the Hinglish personalities). The speech layer normalizes it for the TTS
    engine, so the same string is readable on Discord and pronounced in Devanagari by a Hindi voice."""
    t = REPLIES[key]
    s = (t.get("echo_bro") if personality in BRO else None) or t.get(personality) or t["default"]
    if isinstance(s, list):
        s = s[next(_turn) % len(s)]                 # rotate alternatives: wording varies, facts don't
    return s.format(**kw)
