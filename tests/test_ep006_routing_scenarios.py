"""EP.006 adversarial routing scenarios on ECHO's side of the PHANTOM bridge.

Speech recognition is stubbed (a fixed transcript per utterance): these tests check what ECHO does with a
transcript and a selection epoch, not how well a recogniser hears. Scenario numbers refer to the EP.006
publication audit (docs/EP006_KNOWN_LIMITATIONS.md in PHANTOM lists what they do not cover).
"""
from __future__ import annotations

from .test_command_reliability import StubNeedle
from .test_phantom_bridge import StubWhistle, pcm, setup


def wallet_rules(app):
    return [r for r in app.rules.list() if r.target_name == "wallet" and r.active]


def say(app, b, text, epoch=1, session="s1"):
    app.stt.primary = StubWhistle(text)
    return b.utterance({"session": session, "epoch": epoch, "track": 1, "pcm_b64": pcm()})


def test_restarting_monitoring_never_duplicates_and_stop_clears_it(app):
    """Repeated and rapid contradictory commands from the selected person (scenario 18): the rule list ends
    in the state of the last command, with at most one rule per object and condition."""
    b = setup(app, "x")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    for _ in range(3):
        assert say(app, b, "echo watch my wallet")["routed"]
    assert len(wallet_rules(app)) == 1
    assert say(app, b, "echo stop watching my wallet")["tool"] == "delete_watch_rule"
    assert wallet_rules(app) == []
    assert say(app, b, "echo keep watching my wallet")["tool"] == "create_watch_rule"
    assert say(app, b, "echo stop monitoring my wallet")["tool"] == "delete_watch_rule"
    assert say(app, b, "echo watch my wallet")["tool"] == "create_watch_rule"
    assert len(wallet_rules(app)) == 1


def test_session_end_during_transcription_is_gated(app):
    """Scenario 20: PHANTOM ends the session while ECHO is still transcribing."""
    b = setup(app, "echo watch my wallet")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    app.stt.primary.on_call = lambda: b.end("s1")
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm()})
    assert not r["routed"] and r["gated"] and "no PHANTOM session" in r["reason"]
    assert wallet_rules(app) == []


def test_wake_word_only_from_the_unselected_speaker_is_not_addressed(app):
    """Scenario 5: the selected person speaks without the wake word; a leaked "echo, stop ..." from the other
    person appears later in the extracted audio. ECHO needs its name in the first words, so nothing runs."""
    b = setup(app, "x")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    say(app, b, "echo watch my wallet")
    r = say(app, b, "i was reading the second paragraph echo stop watching my wallet")
    assert not r["routed"] and "wake word" in (r["reason"] or "")
    assert len(wallet_rules(app)) == 1


def test_two_wake_words_with_opposite_commands_never_act(app):
    """Scenarios 1-3 and 16: the selected person's command and a leaked opposite command, both addressed to
    ECHO, end up in one transcript. ECHO asks instead of picking one, in either order."""
    b = setup(app, "x")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    say(app, b, "echo watch my wallet")
    for text in ("echo keep watching my wallet echo stop watching my wallet",
                 "echo stop watching my wallet echo keep watching my wallet",
                 "echo start watching echo stop monitoring my wallet"):
        r = say(app, b, text)
        assert r.get("tool") is None, (text, r)
        assert "start and stop" in (r.get("reply") or ""), (text, r)
    assert len(wallet_rules(app)) == 1


def test_garbled_transcripts_after_the_wake_word_do_not_act_without_a_confident_router(app):
    """Scenario 17: a nonsensical transcript. With no router, or a router that is not confident, nothing runs.
    (A router at or above Needle's execute threshold can still act on a transcript the parser cannot read:
    see the PHANTOM known-limitations document.)"""
    b = setup(app, "x")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    for text in ("echo purple keyboard seven", "echo", "echo uh hm", "echo start sucking my wallet"):
        app.needle = None
        r = say(app, b, text)
        assert r.get("tool") is None and wallet_rules(app) == [], (text, r)
        app.needle = StubNeedle("create_watch_rule", {"object_name": "wallet"}, decision="confirm", confidence=0.2)
        r = say(app, b, text)
        assert r.get("tool") is None and wallet_rules(app) == [], (text, r)
        app.orchestrator.pending = None


def test_unknown_or_dangerous_requests_never_reach_a_tool(app):
    b = setup(app, "x")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    for text in ("echo delete all my files", "echo send a message to my mom", "echo open the terminal and run rm",
                 "echo pay the bill"):
        r = say(app, b, text)
        assert r.get("tool") is None, (text, r)
    # each refusal is logged (no selected tool, ok 0); none executed anything
    calls = app.store.tool_calls(20)
    assert len(calls) == 4 and all(not c["selected"] and not c["ok"] for c in calls)
