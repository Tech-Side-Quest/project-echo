"""Discord webhook delivery with a MOCK HTTP layer: nothing is sent to Discord by these tests."""
import io
import json
import urllib.error

import pytest

from backend import config
from backend.notifications import discord_bot as D
from backend.notifications.outbox import DeliveryError

FAKE = "https://discord.com/api/webhooks/123456789012345678/MOCK_token_abcdefghijklmnopqrstuvwxyz0123456789"


class Resp:
    def __init__(self, status=200, body=b'{"id": "999"}'):
        self.status, self._b = status, body

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def cfg(monkeypatch, url=FAKE):
    for k in ("ECHO_DISCORD_TOKEN", "ECHO_DISCORD_GUILD_ID", "ECHO_DISCORD_ALLOWED_USER_IDS", "ECHO_DISCORD_ALERTS_CHANNEL_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ECHO_DISCORD_WEBHOOK_URL", url)
    return config.discord_config()


def bridge(c):
    return D.DiscordBridge(c, execute_tool=lambda *a: {}, ask=lambda *a: {}, audit=lambda *a: None)


def test_webhook_url_is_validated_and_never_shown(monkeypatch):
    c = cfg(monkeypatch)
    assert c.mode == "webhook" and c.configured and not c.bot_configured and c.missing() == []
    assert "MOCK_token" not in repr(c)
    b = bridge(c)
    assert "MOCK_token" not in json.dumps(b.info()) and b.available() == (True, "")
    for bad in ("http://discord.com/api/webhooks/1234567/abcdefghijklmnopqrstuvwxyz", "https://evil.example/api/webhooks/123456/abcdefghijklmnopqrstuvwxyz",
                "https://discord.com/api/webhooks/123456/abc?x=1", FAKE + "/../../x"):
        c2 = cfg(monkeypatch, bad)
        assert c2.mode == "off" and not c2.configured and c2.webhook_url == "" and c2.webhook_invalid


def test_one_post_per_delivery_as_echo_without_mentions(monkeypatch):
    sent = []

    def urlopen(req, timeout):
        sent.append((req.full_url, json.loads(req.data)))
        return Resp()
    monkeypatch.setattr(D.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    b = bridge(cfg(monkeypatch))
    out = b.deliver({"id": 7, "title": "Wallet no longer visible", "body": "Object: Wallet\nWhy: not found by the camera",
                     "payload": {"kind": "object_missing", "spoken": "भाई, वॉलेट गायब है!", "flavour": ""}})
    assert out == {"via": "discord webhook", "http_status": 200, "message_id": "999"}
    assert len(sent) == 1
    url, body = sent[0]
    assert url == FAKE + "?wait=true"
    assert body["username"] == "ECHO" and body["allowed_mentions"] == {"parse": []}
    assert body["content"] == "भाई, वॉलेट गायब है! 💀\nNot visible" and body["embeds"][0]["fields"][0] == {"name": "Object", "value": "Wallet", "inline": False}


def test_plain_text_message_has_no_metadata(monkeypatch):
    sent = []
    monkeypatch.setattr(D.urllib.request, "urlopen", lambda req, timeout: sent.append(json.loads(req.data)) or Resp())
    b = bridge(cfg(monkeypatch))
    res = b.post_webhook({"content": "भाई, Sponge Bhai गायब है! 💀"})
    assert res["http_status"] == 200 and sent == [{"content": "भाई, Sponge Bhai गायब है! 💀", "username": "ECHO",
                                                   "allowed_mentions": {"parse": []}}]


@pytest.mark.parametrize("code,retryable", [(404, False), (401, False), (429, True), (500, True), (400, False)])
def test_http_errors_report_status_only(monkeypatch, code, retryable):
    def urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(b'{"retry_after": 1.5}'))
    monkeypatch.setattr(D.urllib.request, "urlopen", urlopen)
    b = bridge(cfg(monkeypatch))
    with pytest.raises(DeliveryError) as e:
        b.post_webhook({"content": "x"})
    assert str(e.value) == f"Discord webhook HTTP {code}" and e.value.retryable is retryable
    assert "MOCK_token" not in str(e.value) and "MOCK_token" not in b.detail


def test_offline_is_retryable_and_does_not_name_the_url(monkeypatch):
    def urlopen(req, timeout):
        raise urllib.error.URLError(OSError("nodename nor servname provided"))
    monkeypatch.setattr(D.urllib.request, "urlopen", urlopen)
    with pytest.raises(DeliveryError) as e:
        bridge(cfg(monkeypatch)).post_webhook({"content": "x"})
    assert e.value.retryable and "MOCK_token" not in str(e.value) and "discord.com/api" not in str(e.value)


def test_watch_rule_with_discord_is_accepted_in_webhook_mode(app, monkeypatch):
    c = cfg(monkeypatch)
    app.discord_cfg = c
    app.discord.cfg = c
    app.discord.status = "webhook"
    oid = app.store.create_object("sponge bhai", category=None, aliases=[], matching={})["id"]
    app.monitor._load_object(app.store.get_object(oid), 1.0)
    from backend.agent.tools import Ctx
    out = app.registry.execute("create_watch_rule", {"object_name": "sponge bhai", "condition": "object_missing",
                                                     "channels": ["discord", "local"]}, Ctx("text"))
    assert out.ok, out
    assert out.result.get("warning") is None and "discord" in out.result["rule"]["channels"]
