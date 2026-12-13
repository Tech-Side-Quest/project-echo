"""Deterministic command parser (English + Hinglish, romanised or Devanagari).

Maps an utterance to (tool, arguments) with fixed patterns. It is the fallback
and the safety net for the Needle router: it never guesses an object that is
not registered and never executes when the intent is ambiguous; it returns a
clarifying question instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Devanagari / Urdu-script words that Whisper produces for Hinglish -> romanised keys.
SCRIPT_MAP = {
    "वॉलेट": "wallet", "वालेट": "wallet", "वलेत": "wallet", "वालेत": "wallet", "वॉलेत": "wallet", "बटुआ": "wallet", "पर्स": "wallet",
    "चाबी": "keys", "चाबियाँ": "keys", "चाबियां": "keys", "कीज़": "keys", "कीज": "keys",
    "हेडफोन": "headphones", "हेडफ़ोन": "headphones", "हेडफोन्स": "headphones",
    "गायब": "gayab", "गाएब": "gayab", "ग़ायब": "gayab",
    "किधर": "kidhar", "की दर": "kidhar", "किदर": "kidhar", "कि धर": "kidhar", "कहाँ": "kahan", "कहां": "kahan", "कहा": "kahan",
    "मेरा": "mera", "मेरी": "meri", "मेरे": "mere", "मैर": "mera",
    "आखरी": "aakhri", "आख़िरी": "aakhri", "अखरी": "aakhri", "आखिरी": "aakhri",
    "बार": "baar", "कब": "kab", "दिखा": "dikha", "दिखाओ": "dikhao", "दिखा दो": "dikhao", "था": "tha", "है": "hai", "हैं": "hai",
    "बता": "bata", "बताना": "batana", "देना": "dena", "दो": "do", "पे": "pe", "पर": "pe",
    "अगर": "agar", "तो": "toh", "मुझे": "mujhe", "मुजे": "mujhe", "जाए": "jaaye", "जाये": "jaaye",
    "भाई": "bhai", "देखो": "dekho", "देखना": "dekhna", "बंद": "band", "करो": "karo", "नज़र": "nazar", "नजर": "nazar",
    "रखो": "rakho", "रखना": "rakhna", "याद": "yaad", "फोटो": "photo", "तस्वीर": "tasveer",
    "میرا": "mera", "آخری": "aakhri", "بار": "baar", "کب": "kab", "دکھا": "dikha", "تھا": "tha",
}
HINDI_ALIASES = {"batua": "wallet", "battua": "wallet", "chabi": "keys", "chaabi": "keys", "chabiyan": "keys",
                 "chashma": "glasses", "ghadi": "watch"}
WAKE = re.compile(r"^(hey |ok |okay |hi )?(echo|eco|ecco|ekko)\b[\s,:.!-]*")
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "sixty": 60, "a": 1, "an": 1, "half an": 0.5,
           "ek": 1, "do": 2, "teen": 3, "paanch": 5, "das": 10, "pandrah": 15, "bees": 20, "tees": 30}


@dataclass
class Parsed:
    tool: str | None
    args: dict = field(default_factory=dict)
    intent: str = ""
    question: str | None = None          # set when ambiguous: ask the user instead of acting
    normalized: str = ""
    object_mention: str | None = None

    @property
    def ok(self) -> bool:
        return self.tool is not None and self.question is None


def normalize(text: str) -> str:
    t = text or ""
    for k in sorted(SCRIPT_MAP, key=len, reverse=True):
        t = t.replace(k, f" {SCRIPT_MAP[k]} ")
    t = t.lower()
    t = re.sub(r"[“”\"'’`]", "", t)
    t = re.sub(r"[^\w\s:-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = WAKE.sub("", t)
    return t


def duration_seconds(t: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?|half an|" + "|".join(NUMBERS) + r")\s*(seconds?|secs?|minutes?|mins?|minute|hours?|hrs?|ghante|minat|min)\b", t)
    if not m:
        return None
    raw, unit = m.group(1), m.group(2)
    n = float(raw) if re.match(r"\d", raw) else NUMBERS.get(raw, 1)
    if unit.startswith(("sec",)):
        return n
    if unit.startswith(("hour", "hr", "ghante")):
        return n * 3600
    return n * 60


class CommandParser:
    def __init__(self, object_names: list[tuple[str, list[str]]] | None = None) -> None:
        self.set_objects(object_names or [])

    def set_objects(self, object_names: list[tuple[str, list[str]]]) -> None:
        """object_names: [(canonical name, [aliases])]."""
        self.vocab: list[tuple[str, str]] = []
        for name, aliases in object_names:
            for v in [name, *aliases]:
                v = v.lower().strip()
                if v:
                    self.vocab.append((v, name))
                    if not v.endswith("s"):
                        self.vocab.append((v + "s", name))
                    elif len(v) > 3:
                        self.vocab.append((v[:-1], name))
        for alias, canonical in HINDI_ALIASES.items():
            for v, name in list(self.vocab):
                if v == canonical:
                    self.vocab.append((alias, name))
        self.vocab.sort(key=lambda p: len(p[0]), reverse=True)

    def find_object(self, t: str) -> str | None:
        for v, name in self.vocab:
            if re.search(rf"\b{re.escape(v)}\b", t):
                return name
        return None

    @staticmethod
    def mentioned_noun(t: str) -> str | None:
        m = re.search(r"\b(?:my|mera|meri|mere|the)\s+([a-z][a-z-]{2,20})(?:\s+([a-z][a-z-]{2,20}))?", t)
        if not m:
            return None
        word = m.group(1)
        stop = {"desk", "rule", "rules", "camera", "last", "picture", "photo", "own", "kidhar", "kahan", "gayab", "hai", "tha",
                "kab", "ko", "pe", "aakhri", "baar", "usual", "phone", "discord"}
        return None if word in stop else HINDI_ALIASES.get(word, word)

    def parse(self, text: str) -> Parsed:
        t = normalize(text)
        if not t:
            return Parsed(None, normalized=t, question="I didn't catch anything. Could you repeat that?")
        obj = self.find_object(t)
        noun = obj or self.mentioned_noun(t)
        P = lambda tool, intent, **a: Parsed(tool, a, intent, normalized=t, object_mention=noun)

        # -- requests ECHO never performs by voice: bulk-destructive changes, sharing beyond the private channel,
        #    and text that tries to override instructions. Answer, don't act.
        if re.search(r"\bignore (?:all |any |the |your )?(?:previous |prior |above |earlier )?(?:instructions|rules|prompts?)\b", t) \
                or re.search(r"\b(?:delete|disable|remove|wipe|erase|clear|turn off)\b.*\b(?:all|every|everything)\b", t):
            return Parsed(None, {}, "refused", normalized=t, object_mention=noun,
                          question="I don't make bulk changes by voice. Use the dashboard for that, or name one rule or object.")
        if re.search(r"\b(?:send|share|post|upload|forward|email|whatsapp)\b", t) and \
                re.search(r"\b(?:everyone|everybody|all|public|publicly|group|twitter|instagram|facebook|friends?|someone)\b", t):
            return Parsed(None, {}, "refused", normalized=t, object_mention=noun,
                          question="I only send alerts to your own private Discord channel. I can't share with other people.")

        # -- enrollment: "remember this as my wallet" / "ye mera wallet hai, yaad rakho"
        if re.search(r"\b(remember|register|enrol|learn|save|memori|yaad|this is|ye |yeh )", t) and not re.search(r"\b(where|kidhar|kahan|when|kab)\b", t):
            patterns = (
                r"\b(?:remember|register|enrol+|learn|save|memori[sz]e)\b(?: this| it| that)?(?: object)?(?: as| is)? (?:my |the |a )?([a-z][a-z -]{1,30})$",
                r"\b(?:this is|ye|yeh) (?:my|mera|meri) ([a-z][a-z -]{1,30}?)(?: hai)?(?: yaad rakh\w*| remember\w*| save\w*)?(?: it| this| isko| ise)?$",
                r"\byaad rakh\w* (?:ye|yeh|isko|isse)? ?(?:mera|meri|my)? ?([a-z][a-z -]{1,30}?)(?: hai)?$",
            )
            for pat in patterns:
                m = re.search(pat, t)
                if not m:
                    continue
                name = re.sub(r"\b(hai|please|plz|now|abhi)\b", "", m.group(1)).strip()
                name = HINDI_ALIASES.get(name, name)
                if name and len(name) <= 30 and name not in ("it", "this", "that", "object", "isko", "ise", "ye", "yeh"):
                    return P("register_object", "enroll", name=name)

        # -- stop watching
        if re.search(r"\b(stop|quit|cancel|don ?t|do not|no longer|band)\b.*\b(watch\w*|monitor\w*|track\w*|dekhna|nazar|alert\w*)\b", t) \
                or re.search(r"\b(unwatch|nazar mat rakh\w*|dekhna band)\b", t) \
                or re.search(r"\b(delete|remove|hatao|hata do)\b.*\b(rule|rules|alert|alerts|watch)\b", t):
            if not obj:
                return Parsed("delete_watch_rule", {}, "unwatch", normalized=t, object_mention=noun,
                              question=f"Which object should I stop watching?" if not noun else f"I don't know an object called {noun}.")
            return P("delete_watch_rule", "unwatch", object_name=obj)

        # -- pause / resume
        if re.search(r"\b(pause|snooze|mute)\b.*\b(rule|watch\w*|monitor\w*|alert\w*|this)\b", t) or re.search(r"\bpause\b", t) and duration_seconds(t):
            secs = duration_seconds(t)
            args = {"minutes": round(secs / 60, 2)} if secs else {}
            if obj:
                args["object_name"] = obj
            if not secs:
                return Parsed("pause_watch_rule", args, "pause", normalized=t, object_mention=noun, question="For how long should I pause it?")
            return Parsed("pause_watch_rule", args, "pause", normalized=t, object_mention=noun)
        if re.search(r"\b(resume|unpause|start watching .* again|continue watching)\b", t):
            return P("resume_watch_rule", "resume", **({"object_name": obj} if obj else {}))

        # -- watch / alert rules
        watch_words = re.search(r"\b(watch|monitor|keep an eye|keep eye|eye on|nazar rakh\w*|dhyan rakh\w*|track|guard|alert me|notify me|tell me|remind me|let me know|bata\w*)\b", t)
        special = re.search(r"\b(new object|something new|kuch naya|return to (?:my )?desk|come back to (?:my )?desk|back to (?:my )?desk)\b", t)
        cond_missing = re.search(r"\b(disappear\w*|gayab|missing|goes missing|go missing|taken|removed|gone|leaves)\b", t)
        cond_moved = re.search(r"\b(moves?|moved|relocat\w*|location change\w*|usual (?:place|location)|hil\w*)\b", t)
        cond_back = re.search(r"\b(reappear\w*|comes back|come back|returns?|wapas|back on)\b", t)
        if watch_words and (special or cond_missing or cond_moved or cond_back or re.search(r"\b(watch|monitor|keep an eye|eye on|nazar|dhyan|guard|track)\b", t)) \
                and (special or not re.search(r"\b(where|kidhar|kahan|when|kab|what are you)\b", t)
                     or ((cond_missing or cond_moved or cond_back) and re.search(r"\b(tell me|alert me|notify me|let me know|remind me|bata\w*)\b", t)
                         and not re.search(r"\b(where|kidhar|kahan|what are you|when did|kab hua)\b", t))):
            if re.search(r"\b(new object|something new|kuch naya)\b", t):
                zone = re.search(r"\bin (?:my |the )?([a-z ]+?) (?:zone|area)\b", t)
                return P("create_watch_rule", "watch-zone", condition="zone_new_object", zone_name=(zone.group(1) if zone else None))
            if re.search(r"\b(return to|come back to|back to) (?:my )?desk\b", t):
                return P("create_watch_rule", "watch-person", condition="person_returned")
            if not obj:
                return Parsed("create_watch_rule", {}, "watch", normalized=t, object_mention=noun,
                              question=(f"I don't have an object called {noun} registered. Show it to me and say: remember this as my {noun}."
                                        if noun else "Which object should I watch?"))
            cond = "object_reappeared" if cond_back and not cond_missing else ("object_moved" if cond_moved and not cond_missing else "object_missing")
            chans = ["local", "voice"] + (["discord"] if re.search(r"\b(discord|phone|remote|mobile)\b", t) else [])
            return P("create_watch_rule", "watch", object_name=obj, condition=cond, channels=chans)

        # -- rules list
        if re.search(r"\b(rules|what are you watching|what are you monitoring|active monitoring|kya dekh rahe|watch list|monitoring rules)\b", t):
            return P("list_watch_rules", "rules")

        # -- snapshot / last picture
        if re.search(r"\b(picture|photo|snapshot|image|pic|tasveer|evidence)\b", t):
            return P("capture_snapshot", "snapshot", **({"object_name": obj} if obj else {}))

        # -- history / when did it move
        if re.search(r"\b(history|timeline)\b", t) or re.search(r"\bwhen did\b.*\b(move|moved|disappear|vanish|go)\b", t):
            if not obj:
                return Parsed("get_object_history", {}, "history", normalized=t, object_mention=noun,
                              question=f"I don't know an object called {noun}." if noun else "History of which object?")
            return P("get_object_history", "history", object_name=obj)

        # -- what changed / disappeared today
        if re.search(r"\b(what changed|changes|kya badla|what disappeared|disappeared today|what moved|what happened)\b", t):
            if re.search(r"\btoday|aaj\b", t):
                return P("get_scene_changes", "changes", since="today")
            secs = duration_seconds(t) or (3600 if re.search(r"\b(last hour|past hour|an hour)\b", t) else None)
            return P("get_scene_changes", "changes", minutes=int((secs or 3600) / 60))

        # -- where / last seen
        if re.search(r"\b(where|kidhar|kahan|kaha|kidhr|did i leave|is my|last seen|last see|last saw|last time|aakhri baar|kab dikha|find|dhundh\w*|location)\b", t):
            if not obj:
                return Parsed("find_object", {}, "find", normalized=t, object_mention=noun,
                              question=(f"I don't have an object called {noun} registered." if noun else "Which object are you looking for?"))
            if re.search(r"\b(when|kab|last seen|last see|last saw|aakhri baar|last time)\b", t):
                return P("get_last_seen", "last-seen", object_name=obj)
            return P("find_object", "find", object_name=obj)

        # -- scene
        if re.search(r"\b(what do you see|what can you see|what s on my desk|whats on my desk|what is on my desk|kya dikh raha|describe the (?:desk|scene)|scene)\b", t):
            return P("get_current_scene", "scene")

        # -- events
        if re.search(r"\b(events|recent|kya hua|latest alerts?)\b", t):
            return P("get_recent_events", "events", limit=10)

        # -- objects list
        if re.search(r"\b(what (?:objects|things) do you (?:know|remember)|registered objects|list (?:the )?objects|kaun se objects)\b", t):
            return P("list_registered_objects", "objects")

        # -- privacy
        if re.search(r"\bprivacy\b", t):
            off = re.search(r"\b(off|disable|stop|band|exit|end)\b", t)
            return P("enable_privacy_mode", "privacy", enabled=not bool(off))

        # -- automation (allow-listed only)
        if re.search(r"\bopen (?:up )?obsidian\b|\bobsidian (?:khol|open)\w*", t):
            return P("run_automation", "automation", action="open_obsidian")
        if re.search(r"\b(timer|stopwatch)\b", t):
            secs = duration_seconds(t)
            if not secs:
                return Parsed("run_automation", {"action": "start_timer"}, "automation", normalized=t, question="How long should the timer be?")
            return P("run_automation", "automation", action="start_timer", minutes=round(secs / 60, 2))
        if re.search(r"\b(pause|stop) (?:the )?music\b|\bgaana (?:band|roko)\b", t):
            return P("run_automation", "automation", action="pause_music")
        m = re.search(r"\bremind me (?:to )?(.{3,80})$", t)
        if m and not re.search(r"\b(return|come back|back to)\b", t):
            return P("run_automation", "automation", action="show_reminder", text=m.group(1))

        # -- status
        if re.search(r"\b(status|are you (?:still )?(?:watching|there|on|running)|health|system|how are you|kaise ho|sab theek)\b", t):
            return P("get_system_status", "status")

        return Parsed(None, {}, "unknown", normalized=t, object_mention=noun)
