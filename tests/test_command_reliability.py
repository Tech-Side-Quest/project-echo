"""EP.006 physical-test follow-up: command interpretation independent of speech recognition.

Observed on 2026-12-24 with real speakers: "Echo, start watching my phone." was transcribed exactly, yet no
tool ran. The watch pattern matched "watch" but not "watching"; Needle then offered delete_watch_rule (the
opposite) and asked for confirmation. These tests vary verb form, word order and object rather than pinning
sentences, and include the cases that must NOT act.
"""
from __future__ import annotations

from backend.agent.parser import CommandParser, normalize, polarity

from .test_phantom_bridge import StubWhistle, pcm, setup


def P():
    return CommandParser([("phone", []), ("spongebob", ["sponge bob"]), ("wallet", [])])


def test_inflected_watch_verbs_create_rules():
    for verb in ["watching", "monitoring", "tracking", "protecting", "guarding"]:
        for lead in ["start", "keep", "begin", "please start"]:
            for obj, ref in [("phone", "my phone"), ("wallet", "the wallet"), ("spongebob", "spongebob")]:
                t = f"echo, {lead} {verb} {ref}"
                r = P().parse(t)
                assert r.ok and r.tool == "create_watch_rule" and r.args["object_name"] == obj, (t, r)


def test_natural_phrasings():
    cases = {"echo keep an eye on my phone": ("create_watch_rule", "phone"),
             "echo monitor the phone": ("create_watch_rule", "phone"),
             "echo protect spongebob": ("create_watch_rule", "spongebob"),
             "echo mera phone dekhte raho": ("create_watch_rule", "phone"),
             "echo phone pe nazar rakho": ("create_watch_rule", "phone"),
             "echo stop watching my phone": ("delete_watch_rule", "phone"),
             "echo please stop keeping an eye on the wallet": ("delete_watch_rule", "wallet"),
             "echo phone dekhna band karo": ("delete_watch_rule", "phone")}
    for t, (tool, obj) in cases.items():
        r = P().parse(t)
        assert r.ok and r.tool == tool and r.args.get("object_name") == obj, (t, r)


def test_stop_without_an_object_defers_to_the_rule_list():
    r = P().parse("echo, you can stop monitoring now")
    assert r.ok and r.tool == "delete_watch_rule" and r.args == {}


def test_start_and_stop_in_one_transcript_never_acts():
    for t in ["echo start watching my phone stop watching my phone", "echo stop watching my phone start watching my phone",
              "echo don't stop watching my phone", "echo keep an eye on the wallet, stop monitoring the wallet"]:
        assert polarity(normalize(t)) == "both", t
        r = P().parse(t)
        assert not r.ok and r.question, (t, r)


def test_status_and_list_questions_are_not_commands():
    assert P().parse("echo are you still watching").tool == "get_system_status"
    assert P().parse("echo what are you watching").tool == "list_watch_rules"


def test_object_called_phone_does_not_switch_on_discord():
    assert "discord" not in P().parse("echo start watching my phone").args["channels"]
    assert "discord" in P().parse("echo watch my wallet and tell me on my phone").args["channels"]
    assert "discord" in P().parse("echo watch my phone and tell me on discord").args["channels"]


class StubNeedle:
    def __init__(self, tool, args, decision="confirm", confidence=0.14):
        self.out = {"ok": True, "tool": tool, "args": args, "decision": decision, "confidence": confidence, "ms": 1.0}

    def route(self, text, names):
        return dict(self.out)


def test_needle_is_never_followed_into_the_opposite_action(app):
    app.store.create_object("phone")
    app.monitor.load_objects()
    app.stt.fallback = None
    for text, tool in [("echo start sucking my phone", "delete_watch_rule"), ("echo stop sucking my phone", "create_watch_rule"),
                       ("echo starts with you michael", "delete_watch_rule")]:
        app.stt.primary = StubWhistle(text)
        app.needle = StubNeedle(tool, {"object_name": "phone"}, decision="execute", confidence=0.95)
        out = app.orchestrator.handle_audio(np_pcm(), "voice", "test")
        assert out.get("tool") is None and app.orchestrator.pending is None, (text, out)
        assert "start or stop" in (out.get("reply") or "")


def test_phantom_input_cannot_add_discord_unless_enabled(app):
    b = setup(app, "echo watch my wallet and tell me on discord")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm()})
    assert r["routed"] and r["tool"] == "create_watch_rule"
    rule = next(x for x in app.rules.list() if x.target_name == "wallet")
    assert "discord" not in [c.value for c in rule.channels]
    assert any(s.get("step") == "POLICY" for s in r["trace"])
    app.rules.delete(rule.id, "test")
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm(), "allow_discord": True})
    rule = next(x for x in app.rules.list() if x.target_name == "wallet")
    assert "discord" in [c.value for c in rule.channels]


def np_pcm():
    import numpy as np
    return (0.1 * np.sin(np.arange(16000) / 16000 * 2 * np.pi * 220)).astype(np.float32)


def test_inflected_stop_words_never_become_watch_commands():
    """ASR often returns "stopped" for "stop" (seen with Whistle on several voices): it must still mean stop."""
    for t in ["echo stopped watching my phone", "echo stopped protecting spongebob", "echo stopping monitoring the wallet",
              "echo cancelled watching my phone"]:
        r = P().parse(t)
        assert r.tool == "delete_watch_rule", (t, r)


def test_devanagari_wake_word_and_hindi_vocabulary():
    from backend.agent.orchestrator import addressed_to_echo
    assert addressed_to_echo("इको, मेरे फ़ोन की निगरानी शुरू करो।") and addressed_to_echo("Echo, phone देखना बंद करो.")
    assert not addressed_to_echo("मेरा फ़ोन चार्ज हो रहा है।")
    assert P().parse("इको, मेरे फ़ोन की निगरानी शुरू करो।").tool == "create_watch_rule"
    assert P().parse("इको, फ़ोन की निगरानी बंद करो।").tool == "delete_watch_rule"
    assert P().parse("Echo, phone देखना बंद करो.").tool == "delete_watch_rule"


def test_requested_backend_is_used_and_missing_one_falls_back_visibly(app):
    b = setup(app, "echo watch my wallet")
    class Named(StubWhistle):
        name, label = "whisper-turbo", "STUB turbo"
    app.stt.optional = {"whisper-turbo": Named("echo stop watching my wallet")}
    b.update("s1", 1, 1, "mouse", "SELECTED")
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm(), "asr": "whisper-turbo"})
    assert r["stt_model"] == "whisper-turbo" and r["transcript"] == "echo stop watching my wallet"
    assert app.stt.primary.calls == 0
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm(), "asr": "not-installed"})
    assert r["stt_model"] == "whistle"
    assert any("not installed" in (s.get("note") or "") for s in r["trace"])
