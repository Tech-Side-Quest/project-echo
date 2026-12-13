import asyncio

import numpy as np
import pytest

from backend.audio.capture import Microphone
from backend.config import DiscordConfig
from backend.notifications.discord_bot import DiscordBridge


def test_mic_drops_input_while_echo_speaks():
    speaking = {"v": True}
    mic = Microphone(is_speaking=lambda: speaking["v"])
    mic.begin = Microphone.begin.__get__(mic)
    mic.stream = object()
    mic.begin()
    block = (np.ones((512, 1), np.float32) * 0.1)
    for _ in range(20):
        mic._callback(block, 512, None, None)
    assert mic.dropped_while_speaking == 20 and mic.end() is None      # nothing ECHO said was captured
    speaking["v"] = False
    mic.begin()
    for _ in range(20):
        mic._callback(block, 512, None, None)
    assert mic.end() is not None


def test_self_echo_transcript_is_ignored(app):
    import time
    app.tts.last_text = "Your wallet is on the desk"
    app.tts.last_end_mono = time.monotonic()
    assert app.orchestrator._is_echo("your wallet is on the desk")
    assert not app.orchestrator._is_echo("where is my keys")


def test_discord_authorization():
    cfg = DiscordConfig(token="x", guild_id=1, allowed_user_ids=frozenset({42}), alerts_channel_id=10, chat_channel_id=11)
    b = DiscordBridge(cfg, execute_tool=lambda *a: {}, ask=lambda *a: {}, audit=lambda *a: None)
    assert b.authorized(42, 1, 11)[0]
    assert not b.authorized(7, 1, 11)[0]          # unknown user
    assert not b.authorized(42, 2, 11)[0]         # other server
    assert not b.authorized(42, 1, 99)[0]         # other channel
    assert not b.authorized(None, 1, 11)[0]


def test_discord_unconfigured_is_never_available():
    b = DiscordBridge(DiscordConfig(), execute_tool=lambda *a: {}, ask=lambda *a: {}, audit=lambda *a: None)
    assert b.status == "disabled" and not b.available()[0]


def test_discord_delivery_with_mock_client(monkeypatch):
    """MOCK transport: proves the outbox->bridge path and error mapping, NOT real delivery."""
    import discord
    cfg = DiscordConfig(token="x", guild_id=1, allowed_user_ids=frozenset({42}), alerts_channel_id=10)
    b = DiscordBridge(cfg, execute_tool=lambda *a: {}, ask=lambda *a: {}, audit=lambda *a: None)
    loop = asyncio.new_event_loop()
    import threading
    threading.Thread(target=loop.run_forever, daemon=True).start()

    class Msg:
        id = 777

    class Ch:
        async def send(self, embed=None, files=None):
            self.embed = embed
            return Msg()

    ch = Ch()

    class Client:
        def get_channel(self, cid):
            return ch
    b.loop, b.client, b.status = loop, Client(), "connected"
    r = b.deliver({"id": 1, "title": "BHAI, WALLET GAYAB HAI.", "body": "Object: Wallet\nLast seen: 19:14", "payload": {"kind": "object_missing"}})
    assert r["message_id"] == "777" and ch.embed.title.startswith("BHAI")
    loop.call_soon_threadsafe(loop.stop)


@pytest.fixture
def client(app):
    from fastapi.testclient import TestClient
    from backend.app import create_app
    with TestClient(create_app(app, start=False), base_url="http://127.0.0.1:8765") as c:
        yield c


def test_web_rejects_foreign_host_and_origin(client):
    assert client.get("/api/settings").status_code == 200
    assert client.get("/api/settings", headers={"host": "evil.example"}).status_code == 403
    r = client.post("/api/command", json={"text": "status"}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403
    r = client.post("/api/command", json={"text": "what are you watching"}, headers={"origin": "http://127.0.0.1:8765"})
    assert r.status_code == 200 and r.json()["tool"] == "list_watch_rules"


def test_web_snapshot_and_delete_endpoints(client):
    assert client.get("/api/snapshots/999").status_code == 404
    assert client.post("/api/privacy/delete", json={"what": "all"}).json()["error"]          # needs typed confirmation
    assert "objects" in client.post("/api/privacy/delete", json={"what": "all", "confirm": "DELETE"}).json()
