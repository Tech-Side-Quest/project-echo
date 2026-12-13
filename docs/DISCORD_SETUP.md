# Discord setup for ECHO

You don't need Discord to use ECHO. Without it, ECHO runs fully offline: alerts go to the dashboard, to macOS notifications and to voice. Discord adds two things:

- remote alerts in a private channel;
- remote slash commands.

**Discord needs an internet connection.** When the MacBook is offline, Discord alerts stay in ECHO's outbox as `pending` and are retried when the connection returns. The dashboard shows them as pending. ECHO never reports an alert as delivered unless Discord returned a message id.

## What ECHO uses (and doesn't use)

| ECHO uses | ECHO never uses |
|---|---|
| A **bot application** you create, in a **private server** you own | A self-bot, or automation of your personal Discord account |
| Guild-scoped slash commands (`/status`, `/find`, `/watch`, `/unwatch`, `/rules`, `/history`, `/events`, `/snapshot`, `/privacy`, `/health`, `/ask`, `/help`) | DMs to other people, public servers, or mass messages |
| The non-privileged intents `guilds` and `guild_messages` | Privileged intents (Message Content, Server Members, Presence) |
| Text-only alerts by default | Photo uploads, unless you switch them on in Settings |

Every remote command passes three checks: your user id is in the allowlist, the server id matches, and the channel is one of the configured channels. Anything else is refused, recorded in the audit log, and gets no reply. Remote commands also go through the same tool registry as voice commands. They can't reach a shell or files, and consequential actions still need confirmation.

## Quick option: a channel webhook (alerts only)

If you only want alerts, not remote commands, a webhook is enough. There is no bot to create.

1. In your private server, open the alerts channel's settings, then **Integrations → Webhooks → New Webhook**. Name it `ECHO`, then **Copy Webhook URL**.
2. Put the URL in `.env` (git-ignored; `chmod 600 .env`):
   ```
   ECHO_DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/…
   ```
3. Restart ECHO. The header chip shows `DISCORD webhook · alerts`.

Watch rules with the Discord channel then post there, for example "agar mera wallet gayab ho jaaye toh Discord pe bata dena". Each message is the spoken Hinglish line plus the facts, sent as "ECHO" with all mentions disabled. Photos are not sent in webhook mode. If both a webhook and a bot are configured, alerts use the webhook.

The URL is a secret: anyone who has it can post to that channel. ECHO accepts only a `discord.com/api/webhooks/…` URL. It never logs, displays or stores the URL, and errors show only the HTTP status. If the URL leaks, delete the webhook in Discord, create a new one, and update `.env`.

## 1. Create a private server

In Discord, click **+** → **Create My Own** → **For me and my friends**. Name it, for example "ECHO desk".

Create three text channels: `#echo-alerts`, `#echo-chat` and `#echo-events`. Only `#echo-alerts` is required.

Don't invite anyone else to this server.

## 2. Create the bot application

1. Go to https://discord.com/developers/applications → **New Application** → name it "ECHO".
2. Open **Bot**:
   - Leave every **Privileged Gateway Intent** off (Presence, Server Members, Message Content). ECHO doesn't need them. A bot still receives the text of messages that @mention it.
   - Turn **Public Bot** off, so only you can add it to servers.
   - Click **Reset Token** and copy the token. **Don't paste it into chat, an issue, a commit or any file except `.env`** (see step 4).
3. Open **OAuth2 → URL Generator**:
   - **Scopes:** `bot`, `applications.commands`.
   - **Bot permissions:** `View Channels`, `Send Messages`, `Embed Links`, `Read Message History`. Add `Attach Files` only if you plan to turn on evidence uploads or remote snapshots.
   - Open the generated URL, choose your private server, and authorise.

## 3. Collect the ids

In Discord, open **User Settings → Advanced** and turn on **Developer Mode**. Then right-click to copy each id:

| Value | Where to copy it |
|---|---|
| Server id | Right-click the server icon → **Copy Server ID** |
| Your user id | Right-click your name → **Copy User ID** |
| Channel ids | Right-click `#echo-alerts`, `#echo-chat` and `#echo-events` → **Copy Channel ID** |

## 4. Put the values in `.env` (local, git-ignored, mode 600)

`./setup.sh` creates `.env` from `.env.example` with permissions `600`, so only your macOS user can read it. Open it in a local editor:

```bash
open -e .env      # or: nano .env
```

Fill in:

```
ECHO_DISCORD_TOKEN=<the bot token>
ECHO_DISCORD_GUILD_ID=<server id>
ECHO_DISCORD_ALLOWED_USER_IDS=<your user id>
ECHO_DISCORD_ALERTS_CHANNEL_ID=<#echo-alerts id>
ECHO_DISCORD_CHAT_CHANNEL_ID=<#echo-chat id>
ECHO_DISCORD_EVENTS_CHANNEL_ID=<#echo-events id>
```

Then check:

```bash
ls -l .env                 # should read -rw-------
git check-ignore .env      # should print .env (it is ignored)
```

`.env.example` must keep only empty placeholders. If a token is ever exposed, click **Reset Token** in the developer portal right away; the old token stops working.

## 5. Start ECHO and check the connection

```bash
./start.sh
```

The preflight says whether Discord is configured. It never prints the token. On the dashboard, the **DISCORD** chip in the header shows one of these:

- `not configured` (`GET /api/status` lists the missing variable names under `discord.missing`);
- `connecting`;
- `connected · <bot name>`;
- `offline` (cannot reach Discord, retrying), or `error`, for example `login failed …` or `privileged intent required …`.

`/health` in Discord and `GET /api/status` on the dashboard show the same information.

## 6. Live test (needed before you rely on Discord)

ECHO's automated tests use a **mock** Discord transport, clearly labelled MOCK in `tests/test_audio_discord_web.py`. Those tests prove the outbox, retry and authorisation logic. They don't prove that a real message reaches your phone. Run this once:

1. In `#echo-chat`, type `/health`. You should get ECHO's health summary.
2. Type `/status`, then `/find wallet` (after enrolling the wallet). The answers should match the dashboard.
3. From a second Discord account that is **not** in the allowlist (if you have one), run `/status`. You should get no answer, and **Audit** on the dashboard should show `discord · command.rejected` (slash command) or `message.rejected` (@mention).
4. Create a rule with Discord as a channel. For example, say "agar mera wallet gayab ho jaaye toh Discord pe bata dena", or run `/watch wallet`. Then remove the wallet from the desk. After about 8 to 10 seconds the dashboard's Notifications panel should show the Discord item go from `pending` to `delivered` with a message id, and the alert should appear in `#echo-alerts` on your phone.
5. Offline check: turn Wi-Fi off and remove the wallet again. The local and voice alerts still fire. The Discord item stays `pending`, with a retry time. Turn Wi-Fi back on: the item is delivered, or marked `expired` if the wallet came back first and the alert went stale.

Until step 4 has worked on your own setup, treat Discord delivery as **not yet tested**.

## 7. Options (dashboard → Settings)

| Setting | Default | Effect |
|---|---|---|
| Discord alerts | on | Rules with the Discord channel enqueue a Discord alert |
| Evidence uploads | **off** | Attaches up to 2 cropped evidence images (the object region, not the full frame) to alerts |
| Remote snapshots | **off** | Allows `/snapshot <object>`, which returns the last stored crop of that object |
| Privacy mode | off | Pauses the camera and blocks camera tools remotely as well |

Alerts say what the camera saw, for example "no longer visible on the desk since 14:02". They never say who took something; ECHO doesn't identify people.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `login failed … (check ECHO_DISCORD_TOKEN)` | Token copied wrong or reset | Reset the token, paste it again into `.env`, restart |
| `privileged intent required` | Code changed to request a privileged intent | ECHO only asks for `guilds` + `guild_messages`; revert the change |
| Slash commands don't appear | Bot was invited without `applications.commands`, or the guild id is wrong | Re-invite with both scopes; check `ECHO_DISCORD_GUILD_ID` |
| `missing permission in the alerts channel` (item `failed`, not retried) | Bot role can't send in `#echo-alerts` | Give the bot View, Send and Embed in that channel |
| Items stay `pending` | Offline, or Discord is rate-limiting | They retry with exponential backoff; check Wi-Fi |
| A command gets no reply | Your id isn't in `ECHO_DISCORD_ALLOWED_USER_IDS`, or the command was sent in another channel or server | Check the audit log for `rejected` and the reason |
