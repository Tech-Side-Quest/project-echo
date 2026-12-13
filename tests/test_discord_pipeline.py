"""End-to-end Discord alerts: SYNTHETIC frames -> state machine -> watch rule -> outbox -> webhook channel.

The HTTP layer is a MOCK (urlopen is replaced), so these tests never send anything to Discord. They check that a
real state-machine event (not a manual call) produces exactly one webhook POST, and that failures stay contained.
"""
import io
import json
import urllib.error

import pytest

from backend import config
from backend.core import clock
from backend.notifications import discord_bot as D
from backend.rules.schema import Channel, Condition, Rule

from tests.conftest import desk_frame, with_object
from tests.test_monitor_pipeline import BOX, HAND, step

FAKE = "https://discord.com/api/webhooks/123456789012345678/MOCK_token_abcdefghijklmnopqrstuvwxyz0123456789"


class Resp:
    status = 200

    def __init__(self, n):
        self._b = json.dumps({"id": str(1000 + n)}).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def hook(app, monkeypatch):
    """Webhook mode with a MOCK endpoint. ``hook.sent`` holds every POST body; ``hook.fail`` makes the next POSTs fail."""
    for k in ("ECHO_DISCORD_TOKEN", "ECHO_DISCORD_GUILD_ID", "ECHO_DISCORD_ALLOWED_USER_IDS", "ECHO_DISCORD_ALERTS_CHANNEL_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ECHO_DISCORD_WEBHOOK_URL", FAKE)
    c = config.discord_config()
    app.discord_cfg = c
    app.discord.cfg = c
    app.discord.status = "webhook"

    class H:
        sent: list = []
        fail = None
    H.sent = []

    def urlopen(req, timeout):
        assert req.full_url == FAKE + "?wait=true"
        H.sent.append(json.loads(req.data))
        if H.fail:
            raise H.fail(req)
        return Resp(len(H.sent))
    monkeypatch.setattr(D.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    monkeypatch.setattr(clock, "now", lambda: NOW[0])          # the outbox runs on the same (synthetic) time as the frames
    return H


NOW = [0.0]


def _scene(app, name="sponge bhai", channels=(Channel.discord,), cooldown=0.0):
    bg = desk_frame()
    scene = with_object(bg, BOX)
    rel = app.monitor._save_image(bg, "background", None, 1.0)
    app.monitor.apply_profile(app.store.save_profile(app.monitor.camera_id, "t", None, bg.shape[1], bg.shape[0], rel))
    oid = app.monitor.enroll(name, scene, BOX, None, None, True, 2.0)["object_id"]
    app.rules.create(Rule(name="w", target_type="object", target_id=oid, target_name=name, condition=Condition.object_missing,
                          channels=list(channels), cooldown_s=cooldown))
    return oid, bg, scene


def _run(app, img, t, n, dets=()):
    for _ in range(n):
        NOW[0] = t
        step(app, img, t, dets)
        app.outbox.dispatch_once(t)              # what the outbox thread does every second
        t += 0.5
    return t


def _discord(app):
    return [n for n in app.store.notifications() if n["channel"] == "discord"]


def test_removal_sends_exactly_one_webhook_message_from_the_state_machine(app, hook):
    oid, bg, scene = _scene(app)
    t = _run(app, scene, 3.0, 4)
    assert app.monitor.object_state(oid) == "PRESENT" and hook.sent == []
    t = _run(app, bg, t, 25)                                                    # removed: the empty desk is visible
    assert app.monitor.object_state(oid) == "CONFIRMED_MISSING"
    assert len(hook.sent) == 1                                                  # one event -> one POST
    msg = hook.sent[0]
    assert msg["username"] == "ECHO" and msg["allowed_mentions"] == {"parse": []}
    first, facts = msg["content"].split("\n")
    assert "Sponge Bhai" in first and first.endswith("💀")
    assert facts.startswith("Not visible (spot empty)") and "last seen" in facts
    assert "stolen" not in msg["content"].lower() and "MOCK_token" not in json.dumps(app.store.notifications())
    n = _discord(app)
    assert len(n) == 1 and n[0]["status"] == "delivered" and n[0]["payload"]["receipt"]["http_status"] == 200
    ev = app.store.events(kind="object_missing")[0]
    assert n[0]["event_id"] == ev["id"] and n[0]["dedupe_key"].endswith(":discord")
    t = _run(app, bg, t, 40)                                                    # still gone: no repeat on later observations
    assert len(hook.sent) == 1 and len(_discord(app)) == 1
    t = _run(app, scene, t, 5)                                                  # back: incident closed, rule eligible again
    assert app.monitor.object_state(oid) == "PRESENT"
    t = _run(app, bg, t, 25)
    assert len(hook.sent) == 2                                                  # a new incident is a new message


def test_covered_object_message_says_not_visible_never_taken(app, hook):
    oid, bg, scene = _scene(app, name="wallet")
    hand = bg.copy()
    hand[150:300, 240:400] = (120, 150, 200)
    t = _run(app, scene, 3.0, 4)
    t = _run(app, hand, t, 30, [HAND])
    assert app.monitor.object_state(oid) == "OCCLUSION_POSSIBLE" and len(hook.sent) == 1
    content = hook.sent[0]["content"]
    assert "Not visible (spot covered)" in content and "ले गया" not in content and "उठा" not in content


def test_cooldown_suppresses_a_second_incident_on_discord(app, hook):
    oid, bg, scene = _scene(app, cooldown=3600)
    t = _run(app, scene, 3.0, 4)
    t = _run(app, bg, t, 25)
    t = _run(app, scene, t, 5)
    t = _run(app, bg, t, 25)
    assert len(app.store.events(kind="object_missing")) == 2 and len(hook.sent) == 1


@pytest.mark.parametrize("channels", [(Channel.local,), (Channel.voice,), (Channel.discord,), (Channel.local, Channel.voice),
                                      (Channel.local, Channel.discord), (Channel.voice, Channel.discord),
                                      (Channel.local, Channel.voice, Channel.discord)])
def test_every_channel_combination_enqueues_exactly_those_channels(app, hook, channels):
    oid, bg, scene = _scene(app, channels=channels)
    t = 3.0
    for img, n in ((scene, 4), (bg, 25)):
        for _ in range(n):
            step(app, img, t); t += 0.5                                         # no dispatch: local/voice would act for real
    got = sorted(n["channel"] for n in app.store.notifications() if (n.get("payload") or {}).get("kind") == "object_missing")
    assert got == sorted(c.value for c in channels)


def test_without_discord_configured_local_monitoring_and_alerts_still_work(app, monkeypatch):
    monkeypatch.delenv("ECHO_DISCORD_WEBHOOK_URL", raising=False)
    calls = []
    monkeypatch.setattr(D.urllib.request, "urlopen", lambda *a, **k: calls.append(a))
    oid, bg, scene = _scene(app, channels=(Channel.local, Channel.discord))
    assert not app.discord_cfg.configured
    t = 3.0
    for img, n in ((scene, 4), (bg, 25)):
        for _ in range(n):
            step(app, img, t); t += 0.5
    assert app.monitor.object_state(oid) == "CONFIRMED_MISSING"
    by = {n["channel"]: n for n in app.store.notifications()}
    assert by["local"]["status"] == "pending" and by["discord"]["status"] == "suppressed"
    assert "not configured" in by["discord"]["status_reason"] and calls == []


def test_server_error_is_retried_with_backoff_not_in_a_loop(app, hook):
    hook.fail = lambda req: urllib.error.HTTPError(req.full_url, 503, "x", {}, io.BytesIO(b"{}"))
    oid, bg, scene = _scene(app)
    t = _run(app, scene, 3.0, 4)
    t = _run(app, bg, t, 25)                                                    # ~12 s of dispatch ticks after the event
    n = _discord(app)[0]
    assert n["status"] == "pending" and n["last_error"] == "Discord webhook HTTP 503"
    assert len(hook.sent) <= 3                                                  # 2 s, 4 s, 8 s backoff: not one per tick
    assert app.monitor.object_state(oid) == "CONFIRMED_MISSING"                 # perception unaffected


def test_rejected_webhook_fails_once_with_a_sanitized_error(app, hook):
    hook.fail = lambda req: urllib.error.HTTPError(req.full_url, 404, "Unknown Webhook " + req.full_url, {}, io.BytesIO(b"{}"))
    oid, bg, scene = _scene(app)
    t = _run(app, scene, 3.0, 4)
    t = _run(app, bg, t, 40)
    n = _discord(app)[0]
    assert n["status"] == "failed" and len(hook.sent) == 1
    assert n["last_error"] == "Discord webhook HTTP 404" and "MOCK_token" not in json.dumps(n)
    assert app.discord.status == "error" and "MOCK_token" not in app.discord.detail


def test_timeout_after_sending_is_not_retried_to_avoid_a_duplicate(app, hook):
    hook.fail = lambda req: TimeoutError("timed out")
    oid, bg, scene = _scene(app)
    t = _run(app, scene, 3.0, 4)
    t = _run(app, bg, t, 40)
    n = _discord(app)[0]
    assert n["status"] == "failed" and len(hook.sent) == 1 and "outcome unknown" in n["last_error"]


def test_no_internet_before_sending_is_retried(app, hook):
    hook.fail = lambda req: urllib.error.URLError(OSError("nodename nor servname provided"))
    oid, bg, scene = _scene(app)
    t = _run(app, scene, 3.0, 4)
    t = _run(app, bg, t, 25)
    n = _discord(app)[0]
    assert n["status"] == "pending" and n["last_error"].startswith("cannot reach Discord") and n["attempts"] >= 1


def test_rate_limit_waits_for_retry_after(app, hook):
    hook.fail = lambda req: urllib.error.HTTPError(req.full_url, 429, "x", {}, io.BytesIO(b'{"retry_after": 30}'))
    oid, bg, scene = _scene(app)
    t = _run(app, scene, 3.0, 4)
    t = _run(app, bg, t, 25)
    n = _discord(app)[0]
    assert n["status"] == "pending" and len(hook.sent) == 1                    # ~12 s passed, Discord asked for 30 s
    assert n["next_attempt_at"] > t


def test_secrets_are_masked_and_redacted():
    c = config.DiscordConfig(webhook_url=FAKE)
    assert c.webhook_hint == "discord.com/api/webhooks/…5678/••••••" and "MOCK" not in c.webhook_hint
    assert config.redact(f"boom at {FAKE}?wait=true") == "boom at [redacted]"
    assert config.redact("Discord webhook HTTP 404") == "Discord webhook HTTP 404"
    assert config.DiscordConfig().webhook_hint is None


def test_lock_screen_text_uses_stored_facts_only():
    item = {"id": 1, "title": "x", "payload": {"kind": "object_missing", "spoken": "भाई, power bank नहीं दिख रहा। Last seen, 7:42 PM.",
                                              "facts": {"name": "power bank", "cause": "no match", "last_seen_clock": "7:42 PM"}}}
    assert D.webhook_content(item) == "भाई, Power Bank नहीं दिख रहा। 💀\nNot visible · last seen 7:42 PM"
    back = {"id": 2, "title": "x", "payload": {"kind": "object_reappeared", "spoken": "भाई, मिल गया। Case closed.",
                                               "facts": {"name": "wallet", "absent_for": "3 min"}}}
    assert D.webhook_content(back) == "भाई, मिल गया। Case closed.\nVisible again after 3 min"


def test_deleting_an_object_retires_its_watch_rules(app):
    oid, bg, scene = _scene(app, channels=(Channel.local, Channel.discord))
    other = app.rules.create(Rule(name="cam", target_type="system", condition=Condition.camera_failure, channels=[Channel.local]))
    assert app.store.delete_object(oid)["rules"] == 1
    left = app.rules.list()
    assert not [r for r in left if r.target_id == oid] and other.id in [r.id for r in left]   # system rules untouched


def test_a_second_box_of_the_object_itself_is_not_a_neighbour(app):
    from backend.perception.mirage import Detection
    me = [0.40, 0.50, 0.55, 0.70]
    dets = [Detection(0, "smartphone", 0.6, [0.41, 0.52, 0.57, 0.71]),       # the same phone, box slightly offset
            Detection(1, "cup", 0.7, [0.60, 0.50, 0.70, 0.66])]               # a real neighbour
    assert [n["label"] for n in app.monitor._nearby(me, dets)] == ["cup"]
