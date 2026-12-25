"""Issue #2: ECHO must not perform the opposite of what was said.

Two failure modes were measured with scripts/polarity_bench.py (synthetic voices):

1. Intent routing: a garbled stop verb ("quiz watching my wallet", "the weather dog monitoring my phone") left a bare
   watch verb, and the parser created a rule. A watch verb alone is no longer evidence of START.
2. Transcription: Whistle confidently heard "stop" as "start". Text alone cannot detect that, so a rule change
   heard by Whistle is acted on only when a second recogniser reads the same action.
"""
from __future__ import annotations

import numpy as np

from backend.agent.parser import CommandParser

from .test_phantom_bridge import StubWhistle


def object_rules(app):
    return [r for r in app.rules.list() if r.target_type == "object"]


def P():
    return CommandParser([("phone", []), ("spongebob", ["sponge bob"]), ("wallet", [])])


def audio():
    return (0.1 * np.sin(np.arange(16000) / 16000 * 2 * np.pi * 220)).astype(np.float32)


def test_a_watch_verb_without_a_start_phrase_asks_instead_of_creating():
    # what a misheard "stop/quit watching" looks like: the leading verb is garbled, the watch verb survives
    for lead in ["quiz", "quick", "with", "the weather dog", "residues", "storm", "god", "is", "was dot", ""]:
        for verb in ["watching", "monitoring", "tracking", "guarding", "protecting"]:
            for ref, obj in [("my phone", "phone"), ("spongebob", "spongebob"), ("my wallet", "wallet")]:
                t = f"echo {lead} {verb} {ref}".replace("  ", " ")
                r = P().parse(t)
                assert not r.ok and r.question and "start or stop" in r.question, (t, r)
                assert r.intent == "polarity-unclear"


def test_bare_eye_on_is_not_a_start_phrase():
    r = P().parse("echo the weather will be in an eye on my phone")
    assert not r.ok and r.intent == "polarity-unclear"


def test_explicit_start_phrases_still_create_rules():
    for t, obj in [("echo start watching my phone", "phone"), ("echo keep monitoring my phone", "phone"),
                   ("echo please begin watching my wallet", "wallet"), ("echo watch my wallet for me", "wallet"),
                   ("echo monitor the phone", "phone"), ("echo protect spongebob", "spongebob"),
                   ("echo keep an eye on my phone", "phone"), ("echo track my wallet", "wallet"),
                   ("echo could you please keep watching my phone while i am away", "phone"),
                   ("echo mera phone dekhte raho", "phone"), ("echo phone pe nazar rakho", "phone"),
                   ("echo phone ki nigrani shuru karo", "phone")]:
        r = P().parse(t)
        assert r.ok and r.tool == "create_watch_rule" and r.args["object_name"] == obj, (t, r)


def test_conditional_alerts_still_create_rules_without_a_start_word():
    for t, cond in [("echo tell me if my wallet goes missing", "object_missing"),
                    ("echo let me know when my phone is moved", "object_moved"),
                    ("echo agar mera wallet gayab ho jaaye toh bata dena", "object_missing")]:
        r = P().parse(t)
        assert r.ok and r.tool == "create_watch_rule" and r.args["condition"] == cond, (t, r)


def test_a_lost_negation_before_anymore_asks_instead_of_creating():
    # measured: "don't watch my phone anymore" heard as "echo does watch my phone anymore" / "resumed watch ... any more"
    for t in ["echo does watch my phone anymore", "echo resumed watch my phone any more",
              "echo the one we watch my phone no more"]:
        r = P().parse(t)
        assert not r.ok and r.question, (t, r)


def test_a_watch_verb_later_in_the_sentence_is_not_a_start():
    # measured: "end the watch on my phone" transcribed as "and watch on my phone" created a rule
    for t in ["echo and watch on my phone", "echo i want you to watch my phone", "echo turn on monitoring for my wallet"]:
        r = P().parse(t)
        assert not r.ok and r.intent == "polarity-unclear", (t, r)
    for t in ["echo watch my wallet for me", "echo please watch my phone", "echo could you watch spongebob for a while",
              "echo can you monitor the phone"]:
        r = P().parse(t)
        assert r.ok and r.tool == "create_watch_rule", (t, r)


def test_more_ways_of_saying_stop():
    for t, obj in [("echo end the watch on my phone", "phone"), ("echo turn off monitoring for spongebob", "spongebob"),
                   ("echo turned off monitoring for spongebob", "spongebob"), ("echo no need to watch my phone anymore", "phone"),
                   ("echo switch off watching my wallet", "wallet"), ("echo disable the alert for my phone", "phone")]:
        r = P().parse(t)
        assert r.ok and r.tool == "delete_watch_rule" and r.args.get("object_name") == obj, (t, r)


def test_stop_phrases_are_unchanged():
    for t, obj in [("echo stop monitoring spongebob", "spongebob"), ("echo quit watching my wallet", "wallet"),
                   ("echo don't watch my phone anymore", "phone"), ("echo stop keeping an eye on my phone", "phone"),
                   ("echo phone dekhna band karo", "phone")]:
        r = P().parse(t)
        assert r.ok and r.tool == "delete_watch_rule" and r.args.get("object_name") == obj, (t, r)


class Named(StubWhistle):
    def __init__(self, text, name, **kw):
        super().__init__(text, **kw)
        self.name, self.label = name, f"STUB {name}"


def whistle_mode(app, monkeypatch, heard, second):
    from backend import config
    monkeypatch.setattr(config, "SPEECH", "whistle")
    for name in ("phone", "spongebob"):
        app.store.create_object(name)
    app.monitor.load_objects()
    app.stt.primary = Named(heard, "whistle")
    app.stt.fallback = Named(second, "whisper-small") if second is not None else None


def test_whistle_inversion_is_caught_by_the_second_recogniser(app, monkeypatch):
    """The measured case: "stop monitoring SpongeBob" heard by Whistle as "start monitoring Spongebob"."""
    whistle_mode(app, monkeypatch, "Echo, start monitoring Spongebob.", "Echo, stop monitoring SpongeBob.")
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert out.get("tool") is None and "start or stop" in out["reply"]
    assert not object_rules(app)
    v = next(s for s in out["trace"] if s["step"] == "VERIFY")
    assert v["agrees"] is False and v["tool"] == "delete_watch_rule"


def test_garbled_second_opinion_also_blocks_the_change(app, monkeypatch):
    whistle_mode(app, monkeypatch, "Echo, start monitoring Spongebob.", "Echo, the word of monitoring Spongebob.")
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert out.get("tool") is None and not object_rules(app)


def test_agreeing_recognisers_act(app, monkeypatch):
    whistle_mode(app, monkeypatch, "Echo, start monitoring Spongebob.", "Echo, start monitoring SpongeBob.")
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert out["tool"] == "create_watch_rule" and out["ok"]
    assert any(r.target_name == "spongebob" for r in object_rules(app))


def test_read_only_commands_are_not_double_checked(app, monkeypatch):
    whistle_mode(app, monkeypatch, "Echo, what are you watching?", "something else entirely")
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert out["tool"] == "list_watch_rules" and app.stt.fallback.calls == 0


def test_garbled_whistle_text_gets_a_second_chance_from_whisper(app, monkeypatch):
    """Polarity-unclear text from Whistle is retried with Whisper small instead of being guessed."""
    whistle_mode(app, monkeypatch, "Echo, quiz watching my phone.", "Echo, quit watching my phone.")
    orch = app.orchestrator
    orch.handle_text("watch my phone", source="text")
    out = orch.handle_audio(audio(), "voice", "test")
    assert out["tool"] == "delete_watch_rule" and out["ok"], out
    assert not object_rules(app)


def test_whisper_small_is_the_default_when_installed(app, monkeypatch):
    from backend import config
    monkeypatch.setattr(config, "SPEECH", "whisper-small")
    app.store.create_object("phone")
    app.monitor.load_objects()
    app.stt.primary = Named("Echo, start watching my phone.", "whistle")
    app.stt.fallback = Named("Echo, stop watching my phone.", "whisper-small")
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert app.stt.primary.calls == 0 and out["stt_model"] == "whisper-small"
    assert out["tool"] == "delete_watch_rule"


def test_without_whisper_installed_whistle_is_used_unverified(app, monkeypatch):
    """Documented limitation: with ECHO_HINGLISH_FALLBACK=off there is no second recogniser to check against."""
    whistle_mode(app, monkeypatch, "Echo, start monitoring Spongebob.", None)
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert out["tool"] == "create_watch_rule"
    assert not any(s["step"] == "VERIFY" for s in out["trace"])


def test_a_stop_without_an_object_never_guesses_the_rule(app):
    """An incomplete "stop watching" used to delete the only rule, which on a fresh install is the built-in
    camera-failure alert."""
    orch = app.orchestrator
    before = len(app.rules.list())
    assert before >= 1                                  # the built-in system rule
    out = orch.handle_text("echo stop watching", source="text")
    assert len(app.rules.list()) == before and "which rule" in out["reply"].lower()
    app.store.create_object("phone")
    app.monitor.load_objects()
    orch.handle_text("watch my phone", source="text")
    n = len(app.rules.list())
    orch.handle_text("echo stop watching", source="text")
    assert len(app.rules.list()) == n                   # still asks which rule
    orch.handle_text("echo stop watching my phone", source="text")
    assert len(app.rules.list()) == n - 1


def test_two_wake_words_in_one_rule_change_ask_again(app, monkeypatch):
    """Measured with a second voice leaking in: Whisper transcribed the leaked command, often looping
    ("echo, keep an eye on my wallet, please echo, keep an eye on my wallet ...")."""
    from backend import config
    monkeypatch.setattr(config, "SPEECH", "whisper-small")
    app.store.create_object("wallet")
    app.monitor.load_objects()
    app.stt.fallback = Named("echo keep an eye on my wallet please echo keep an eye on my wallet please", "whisper-small")
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert out.get("tool") is None and "more than one command" in out["reply"]
    assert not object_rules(app)
    app.stt.fallback = Named("echo, keep an eye on my wallet, please", "whisper-small")
    out = app.orchestrator.handle_audio(audio(), "voice", "test")
    assert out["tool"] == "create_watch_rule" and out["ok"]
