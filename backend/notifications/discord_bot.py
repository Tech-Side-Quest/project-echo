"""Discord bridge: a real bot account (never a self-bot), run locally over the Gateway.

* Proactive alerts: the outbox calls :meth:`deliver` to post into #echo-alerts.
* Remote commands: guild-scoped slash commands (/status, /find, /watch, ...).
  Each one is authorised (allowed user id + configured guild + configured
  channel) and then executed through the SAME tool registry the voice and
  dashboard interfaces use (``execute_tool``) — no logic lives in handlers.
* Natural language: ``/ask`` (no privileged intent needed) and @mentions in
  #echo-chat (Discord delivers the content of messages that mention the bot
  without the privileged Message Content intent).

Webhook mode (``ECHO_DISCORD_WEBHOOK_URL``): alerts only. The same outbox channel posts
to a channel webhook over HTTPS as "ECHO", with mentions disabled. No bot, no
commands. The URL is a secret: it is read from .env and never logged, returned or
stored; errors are reported by HTTP status only.

Intents requested: guilds + guild_messages (neither is privileged).
Text arriving from Discord is untrusted input: it only ever becomes a tool
request that the registry validates and permission-checks.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

from ..config import DiscordConfig
from .outbox import DeliveryError

log = logging.getLogger("echo.discord")

WEBHOOK_NAME = "ECHO"
WEBHOOK_TIMEOUT_S = 15

COLORS = {"object_missing": 0xFF7676, "missing_unconfirmed": 0xFFD166, "object_reappeared": 0xB9EDC0, "object_moved": 0xA8D8FF,
          "camera_unavailable": 0xFF7676, "camera_restored": 0xB9EDC0, "occlusion_prolonged": 0xFFD166}


_LAST_SEEN_SUFFIX = re.compile(r"\s*Last seen, [^.]*\.$")


def webhook_content(item: dict) -> str:
    """The text a phone shows on its lock screen: the Hinglish line, then one short line of stored facts.

    Facts come only from the event (``payload.facts``); nothing is estimated. Nothing here says "stolen": the line pool
    already limits "taken" wording to cases with visual removal evidence."""
    payload = item.get("payload") or {}
    kind = payload.get("kind", "")
    f = payload.get("facts") or {}
    line = _LAST_SEEN_SUFFIX.sub("", (payload.get("spoken") or item.get("title") or "").strip())
    name = (f.get("name") or "").strip()
    if name and name == name.lower():                       # names are stored lower-case: "sponge bhai" -> "Sponge Bhai"
        line = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", name.title(), line)
    if kind == "object_missing":
        line += " 💀"
    parts = []
    if kind in ("object_missing", "missing_unconfirmed"):
        parts.append({"occlusion": "Not visible (spot covered)", "location empty": "Not visible (spot empty)"}
                     .get(f.get("cause") or "", "Not visible") + (" · unconfirmed" if kind == "missing_unconfirmed" else ""))
        if f.get("last_seen_clock"):
            parts.append(f"last seen {f['last_seen_clock']}")
        loc = f.get("zone") or (f"near the {f['near']}" if f.get("near") else None)
        if loc:
            parts.append(loc)
    elif kind == "object_reappeared":
        parts.append("Visible again" + (f" after {f['absent_for']}" if f.get("absent_for") else ""))
    return (line + ("\n" + " · ".join(parts) if parts else ""))[:1900]


class DiscordBridge:
    name = "discord"

    def __init__(self, cfg: DiscordConfig, execute_tool: Callable[..., dict], ask: Callable[..., dict],
                 audit: Callable[[str, str, dict], None], on_status: Callable[[str, str], None] | None = None,
                 evidence_allowed: Callable[[], bool] = lambda: False, remote_snapshots_allowed: Callable[[], bool] = lambda: False,
                 read_file: Callable[[str], bytes | None] = lambda p: None) -> None:
        self.cfg = cfg
        self.execute_tool = execute_tool
        self.ask = ask
        self.audit = audit
        self.on_status = on_status or (lambda s, d: None)
        self.evidence_allowed = evidence_allowed
        self.remote_snapshots_allowed = remote_snapshots_allowed
        self.read_file = read_file
        if cfg.mode == "webhook":
            self.status, self.detail = "webhook", "alerts via channel webhook (no commands)"
        else:
            self.status, self.detail = ("disabled", "not configured: " + ", ".join(cfg.missing())) if not cfg.configured else ("stopped", "")
        self.loop: asyncio.AbstractEventLoop | None = None
        self.client = None
        self._thread: threading.Thread | None = None
        self._last_send = 0.0
        self.bot_user: str | None = None
        self.sent = 0
        self.rejected = 0

    # ------------------------------------------------------------------ lifecycle
    def _set(self, status: str, detail: str = "") -> None:
        self.status, self.detail = status, detail
        try:
            self.on_status(status, detail)
        except Exception:
            pass

    def start(self) -> None:
        if self.cfg.mode == "webhook":
            self._set("webhook", "alerts via channel webhook (no commands)")
            return
        if not self.cfg.configured:
            self._set("disabled", "not configured: " + ", ".join(self.cfg.missing()))
            return
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="discord", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self.client and self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.client.close(), self.loop)

    def _run(self) -> None:
        import discord
        from discord import app_commands

        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        intents = discord.Intents.none()
        intents.guilds = True
        intents.guild_messages = True
        bridge = self
        guild_obj = discord.Object(id=self.cfg.guild_id)

        class EchoClient(discord.Client):
            def __init__(self) -> None:
                super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
                self.tree = app_commands.CommandTree(self)

            async def setup_hook(self) -> None:
                bridge._register_commands(self.tree, guild_obj)
                synced = await self.tree.sync(guild=guild_obj)
                log.info("synced %d slash commands to the guild", len(synced))

            async def on_ready(self) -> None:
                bridge.bot_user = str(self.user)
                bridge._set("connected", f"as {self.user}")

            async def on_disconnect(self) -> None:
                bridge._set("offline", "gateway disconnected (network?) — alerts stay queued")

            async def on_resumed(self) -> None:
                bridge._set("connected", f"as {self.user} (resumed)")

            async def on_message(self, message) -> None:
                await bridge._on_message(message)

        self.client = EchoClient()
        self._set("connecting", "logging in")
        backoff = 5.0
        while True:
            try:
                self.loop.run_until_complete(self.client.start(self.cfg.token, reconnect=True))
                break
            except discord.LoginFailure as exc:
                self._set("error", f"login failed: {exc} (check ECHO_DISCORD_TOKEN)")
                return
            except discord.PrivilegedIntentsRequired as exc:
                self._set("error", f"privileged intent required: {exc}")
                return
            except Exception as exc:   # network down at start-up: keep trying, alerts stay queued meanwhile
                self._set("offline", f"cannot reach Discord: {type(exc).__name__}; retrying in {int(backoff)} s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 120)
                self.client = EchoClient()

    # ------------------------------------------------------------------ authorisation
    def authorized(self, user_id: int | None, guild_id: int | None, channel_id: int | None) -> tuple[bool, str]:
        if user_id is None or user_id not in self.cfg.allowed_user_ids:
            return False, "user not in ECHO_DISCORD_ALLOWED_USER_IDS"
        if guild_id != self.cfg.guild_id:
            return False, "not the configured private server"
        allowed_channels = {c for c in (self.cfg.alerts_channel_id, self.cfg.chat_channel_id, self.cfg.events_channel_id) if c}
        if allowed_channels and channel_id not in allowed_channels:
            return False, "not an ECHO channel"
        return True, ""

    async def _check(self, interaction) -> bool:
        ok, why = self.authorized(getattr(interaction.user, "id", None), interaction.guild_id, interaction.channel_id)
        name = interaction.command.name if interaction.command else "?"
        if not ok:
            self.rejected += 1
            self.audit("discord", "command.rejected", {"user_id": str(getattr(interaction.user, "id", "")), "command": name, "why": why})
            await interaction.response.send_message("Not authorised for ECHO.", ephemeral=True)
            return False
        self.audit("discord", "command.accepted", {"user_id": str(interaction.user.id), "command": name})
        return True

    # ------------------------------------------------------------------ slash commands
    def _register_commands(self, tree, guild) -> None:
        from discord import app_commands
        bridge = self

        async def run_tool(interaction, tool: str, args: dict, ephemeral: bool = False):
            if not await bridge._check(interaction):
                return
            await interaction.response.defer(thinking=True, ephemeral=ephemeral)
            res = await asyncio.to_thread(bridge.execute_tool, tool, args, "discord", f"discord:{interaction.user.id}")
            await bridge._followup(interaction, res)

        @tree.command(name="status", description="What ECHO is watching right now", guild=guild)
        async def status(interaction):
            await run_tool(interaction, "get_system_status", {})

        @tree.command(name="health", description="Camera, models and resource health", guild=guild)
        async def health(interaction):
            await run_tool(interaction, "get_system_status", {"detail": True})

        @tree.command(name="find", description="Where is an object? (last confirmed sighting)", guild=guild)
        @app_commands.describe(object="registered object name, e.g. wallet")
        async def find(interaction, object: str):
            await run_tool(interaction, "find_object", {"object_name": object})

        @tree.command(name="watch", description="Alert me here if an object disappears", guild=guild)
        @app_commands.describe(object="registered object name")
        async def watch(interaction, object: str):
            await run_tool(interaction, "create_watch_rule", {"object_name": object, "condition": "object_missing",
                                                              "channels": ["discord", "local"]})

        @tree.command(name="unwatch", description="Stop watching an object", guild=guild)
        async def unwatch(interaction, object: str):
            await run_tool(interaction, "delete_watch_rule", {"object_name": object})

        @tree.command(name="rules", description="Active monitoring rules", guild=guild)
        async def rules(interaction):
            await run_tool(interaction, "list_watch_rules", {})

        @tree.command(name="history", description="Recent history of an object", guild=guild)
        async def history(interaction, object: str):
            await run_tool(interaction, "get_object_history", {"object_name": object})

        @tree.command(name="events", description="Recent events", guild=guild)
        async def events(interaction):
            await run_tool(interaction, "get_recent_events", {"limit": 10})

        @tree.command(name="snapshot", description="Last confirmed picture of an object (if remote snapshots are enabled)", guild=guild)
        async def snapshot(interaction, object: str):
            await run_tool(interaction, "capture_snapshot", {"object_name": object, "remote": True})

        @tree.command(name="privacy", description="Turn privacy mode on or off", guild=guild)
        @app_commands.choices(mode=[app_commands.Choice(name="on", value="on"), app_commands.Choice(name="off", value="off")])
        async def privacy(interaction, mode: app_commands.Choice[str]):
            await run_tool(interaction, "enable_privacy_mode", {"enabled": mode.value == "on"})

        @tree.command(name="ask", description="Ask ECHO in plain words, e.g. 'mera wallet kidhar hai?'", guild=guild)
        async def ask(interaction, text: str):
            if not await bridge._check(interaction):
                return
            await interaction.response.defer(thinking=True)
            res = await asyncio.to_thread(bridge.ask, text, "discord", f"discord:{interaction.user.id}")
            await bridge._followup(interaction, res)

        @tree.command(name="help", description="What ECHO can do from Discord", guild=guild)
        async def help_(interaction):
            if not await bridge._check(interaction):
                return
            await interaction.response.send_message(
                "**ECHO remote commands**\n`/status` `/health` `/find object` `/watch object` `/unwatch object` `/rules` "
                "`/history object` `/events` `/snapshot object` `/privacy on|off` `/ask text`\n"
                "Answers come from ECHO's stored observations on the MacBook. ECHO can say an object is no longer visible; "
                "it cannot say who moved it.", ephemeral=True)

    async def _on_message(self, message) -> None:
        if message.author.bot or self.client is None or self.client.user is None:
            return
        if self.client.user not in message.mentions:
            return
        ok, why = self.authorized(message.author.id, message.guild.id if message.guild else None, message.channel.id)
        if not ok:
            self.rejected += 1
            self.audit("discord", "message.rejected", {"user_id": str(message.author.id), "why": why})
            return
        text = message.content.replace(f"<@{self.client.user.id}>", "").replace(f"<@!{self.client.user.id}>", "").strip()
        if not text:
            return
        res = await asyncio.to_thread(self.ask, text, "discord", f"discord:{message.author.id}")
        await message.reply(self._text(res)[:1900], mention_author=False)

    @staticmethod
    def _text(res: dict) -> str:
        return res.get("reply") or res.get("message") or res.get("error") or "Done."

    async def _followup(self, interaction, res: dict) -> None:
        import discord
        files = []
        img = (res.get("result") or {}).get("image_path") if isinstance(res.get("result"), dict) else None
        if img and self.remote_snapshots_allowed():
            data = self.read_file(img)
            if data:
                files.append(discord.File(io.BytesIO(data), filename="echo-evidence.jpg"))
        await interaction.followup.send(self._text(res)[:1900], files=files)

    # ------------------------------------------------------------------ outbox channel
    def available(self) -> tuple[bool, str]:
        if not self.cfg.configured:
            return False, "Discord not configured"
        if self.cfg.mode == "webhook":
            return True, ""                      # no connection to keep; network errors are retried by the outbox
        if self.status != "connected" or self.client is None or self.loop is None:
            return False, f"Discord {self.status}: {self.detail}"
        return True, ""

    def deliver(self, item: dict) -> dict:
        if self.cfg.mode == "webhook":
            return self._deliver_webhook(item)
        import discord
        if self.loop is None or self.client is None:
            raise DeliveryError("bot not running")
        wait = 1.0 - (time.monotonic() - self._last_send)      # local pacing on top of discord.py's rate-limit handling
        if wait > 0:
            time.sleep(wait)
        fut = asyncio.run_coroutine_threadsafe(self._send_alert(item), self.loop)
        try:
            msg_id = fut.result(timeout=20)
        except discord.Forbidden as exc:
            raise DeliveryError(f"missing permission in the alerts channel: {exc}", retryable=False)
        except discord.NotFound as exc:
            raise DeliveryError(f"alerts channel not found: {exc}", retryable=False)
        except discord.HTTPException as exc:
            retry_after = getattr(exc, "retry_after", None)
            raise DeliveryError(f"Discord HTTP {exc.status}: {exc.text[:120]}", retryable=exc.status >= 429, retry_after=retry_after)
        except Exception as exc:
            fut.cancel()
            raise DeliveryError(f"{type(exc).__name__}: {exc}")
        self._last_send = time.monotonic()
        self.sent += 1
        return {"via": "discord", "message_id": str(msg_id)}

    async def _send_alert(self, item: dict) -> int:
        import discord
        channel = self.client.get_channel(self.cfg.alerts_channel_id) or await self.client.fetch_channel(self.cfg.alerts_channel_id)
        payload = item.get("payload") or {}
        kind = payload.get("kind", "")
        embed = discord.Embed(title=item["title"][:250], description=(payload.get("flavour") or "")[:1000], color=COLORS.get(kind, 0xE5FA42))
        for line in item["body"].split("\n")[:12]:
            if ": " in line:
                k, v = line.split(": ", 1)
                embed.add_field(name=k[:250], value=v[:1000] or "—", inline=False)
        embed.set_footer(text=f"ECHO · local agent · notification #{item['id']}")
        files = []
        if self.evidence_allowed() and payload.get("evidence"):
            for i, rel in enumerate(payload["evidence"][:2]):
                data = self.read_file(rel)
                if data:
                    files.append(discord.File(io.BytesIO(data), filename=f"evidence-{i + 1}.jpg"))
        msg = await channel.send(embed=embed, files=files)
        return msg.id

    # ------------------------------------------------------------------ webhook
    def _deliver_webhook(self, item: dict) -> dict:
        payload = item.get("payload") or {}
        kind = payload.get("kind", "")
        body = {"content": webhook_content(item)}
        if kind not in ("manual", "webhook_test"):
            fields = [{"name": k[:250], "value": v[:1000] or "—", "inline": False}
                      for k, v in (ln.split(": ", 1) for ln in item.get("body", "").split("\n")[:12] if ": " in ln)]
            body["embeds"] = [{"title": item["title"][:250], "description": (payload.get("flavour") or "")[:1000],
                               "color": COLORS.get(kind, 0xE5FA42), "fields": fields,
                               "footer": {"text": f"ECHO · local agent · notification #{item['id']}"}}]
        wait = 1.0 - (time.monotonic() - self._last_send)
        if wait > 0:
            time.sleep(wait)
        res = self.post_webhook(body)
        self.sent += 1
        return {"via": "discord webhook", "http_status": res["http_status"], "message_id": res.get("message_id")}

    def post_webhook(self, body: dict) -> dict:
        """One HTTPS POST to the configured webhook. No retry here (the outbox decides), so one call = at most one message."""
        if not self.cfg.webhook_url:
            raise DeliveryError("Discord webhook not configured", retryable=False)
        data = json.dumps({**body, "username": WEBHOOK_NAME, "allowed_mentions": {"parse": []}}).encode("utf-8")
        req = urllib.request.Request(self.cfg.webhook_url + "?wait=true", data=data, method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": "ECHO-local-agent/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=WEBHOOK_TIMEOUT_S) as r:       # nosec: fixed https host, validated in config
                status, raw = r.status, r.read()
        except urllib.error.HTTPError as exc:                                      # the message never names the URL
            retry_after = None
            try:
                retry_after = float(json.loads(exc.read() or b"{}").get("retry_after"))
            except Exception:
                try:
                    retry_after = float((exc.headers or {}).get("Retry-After"))
                except Exception:
                    pass
            if exc.code in (401, 403, 404):
                self._set("error", f"webhook rejected: HTTP {exc.code} (deleted or wrong URL?)")
            raise DeliveryError(f"Discord webhook HTTP {exc.code}", retryable=exc.code == 429 or exc.code >= 500,
                                retry_after=retry_after) from None
        except urllib.error.URLError as exc:
            # raised while connecting / sending (DNS, no internet, refused): Discord cannot have posted it, so a retry is safe
            raise DeliveryError(f"cannot reach Discord: {type(exc.reason).__name__}") from None
        except (TimeoutError, OSError) as exc:
            # the request went out but no answer came back: Discord may already have posted it. Retrying could post it
            # twice, so this attempt is recorded as failed with the outcome unknown instead.
            raise DeliveryError(f"no answer from Discord ({type(exc).__name__}); outcome unknown, not retried to avoid a duplicate",
                                retryable=False) from None
        self._last_send = time.monotonic()
        if self.status != "webhook":
            self._set("webhook", "alerts via channel webhook (no commands)")
        msg_id = None
        try:
            msg_id = json.loads(raw or b"{}").get("id")
        except Exception:
            pass
        return {"http_status": status, "message_id": msg_id}

    def info(self) -> dict:
        return {"status": self.status, "detail": self.detail, "configured": self.cfg.configured, "missing": self.cfg.missing(), "mode": self.cfg.mode,
                "webhook": self.cfg.webhook_hint,
                "bot_user": self.bot_user, "sent": self.sent, "rejected": self.rejected,
                "allowed_users": len(self.cfg.allowed_user_ids)}
