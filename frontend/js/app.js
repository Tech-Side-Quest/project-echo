// ECHO dashboard. Everything shown here comes from the local backend (REST + one WebSocket).
// Nothing is interpolated or invented client-side: boxes are drawn from the last real observation,
// and the HUD states how old that observation is relative to the preview frame under it.

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
let TZ = "Asia/Kolkata";   // replaced by the server's ECHO_DISPLAY_TZ on the first status load
const fmtT = (t) => (t ? new Date(t * 1000).toLocaleTimeString("en-GB", { hour12: false, timeZone: TZ }) : "—");
const ago = (t) => {
  if (!t) return "—";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 5 ? "just now" : s < 60 ? `${Math.floor(s)} s ago` : s < 3600 ? `${Math.floor(s / 60)} min ago` : `${(s / 3600).toFixed(1)} h ago`;
};
const STATE_COLOR = { PRESENT: "#B9EDC0", REAPPEARED: "#B9EDC0", MOVED: "#A8D8FF", OCCLUSION_POSSIBLE: "#FFD166", MISSING_CANDIDATE: "#FFD166",
  CONFIRMED_MISSING: "#FF7676", CAMERA_UNAVAILABLE: "#FF7676", UNKNOWN: "#D6D3CB", ENROLLED: "#B8B5F5" };
const STATE_LABEL = { PRESENT: "PRESENT", REAPPEARED: "REAPPEARED", MOVED: "MOVED", OCCLUSION_POSSIBLE: "OCCLUSION POSSIBLE",
  MISSING_CANDIDATE: "MISSING CANDIDATE", CONFIRMED_MISSING: "CONFIRMED MISSING", CAMERA_UNAVAILABLE: "CAMERA UNAVAILABLE", UNKNOWN: "UNKNOWN", ENROLLED: "ENROLLED" };

const S = { status: null, settings: null, objects: [], rules: [], events: [], notes: [], perception: null, frame: null, frameMeta: null,
  metrics: null, levels: new Array(160).fill(0), micState: "—", speaking: false, enrollment: null, evFilter: "all", traceId: null };

async function api(path, opts = {}) {
  const o = { headers: { "Content-Type": "application/json" }, ...opts };
  if (o.body && typeof o.body !== "string") o.body = JSON.stringify(o.body);
  const r = await fetch(path, o);
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.detail) || r.statusText);
  return data;
}

function toast(msg, kind = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $("#toasts").appendChild(el);
  setTimeout(() => el.remove(), kind === "alert" ? 9000 : 4500);
}

// ------------------------------------------------------------------ websocket
let ws;
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (m) => {
    const { topic, data } = JSON.parse(m.data);
    onTopic(topic, data);
  };
  ws.onclose = () => setTimeout(connect, 1200);
}

let refreshTimer = null;
function softRefresh() {
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(loadState, 250);
}

function onTopic(topic, d) {
  switch (topic) {
    case "frame": {
      const img = new Image();
      img.onload = () => { S.frame = img; S.frameMeta = d; };
      img.src = "data:image/jpeg;base64," + d.jpeg;
      break;
    }
    case "perception":
      if (d.cleared) S.frame = null;               // camera switched: drop the old view and its boxes
      S.perception = d;
      if (d.objects) mergeObjectViews(d.objects);
      break;
    case "level":
      S.levels.push(d.level); S.levels.shift(); S.micState = d.state;
      break;
    case "speaking":
      S.speaking = d.speaking;
      $("#voiceState").textContent = d.speaking ? `ECHO speaking (mic suppressed): “${d.text}”` : "listening (push-to-talk)";
      if (!d.speaking) vlSoon();
      break;
    case "trace": renderTraceStep(d); break;
    case "event":
      S.events.unshift(d); S.events = S.events.slice(0, 80); renderEvents();
      if (d.severity === "alert") toast(`${d.summary}`, "alert");
      softRefresh();
      break;
    case "transition": softRefresh(); break;
    case "notification": upsertNote(d); break;
    case "metrics": S.metrics = d; renderPerf(); break;
    case "rules": case "objects": case "calibration": case "settings": case "privacy": case "discord": case "boot": case "camera": softRefresh(); break;
    case "enrollment": if (d && d.candidates) showCandidates(d); break;
    case "rule_decisions": softRefresh(); break;
  }
}

async function loadState() {
  try {
    const st = await api("/api/state");
    S.status = st.status; S.settings = st.settings;
    if (st.status?.display_tz) TZ = st.status.display_tz; S.objects = st.objects; S.rules = st.rules; S.events = st.events;
    S.notes = st.notifications; S.calibration = st.calibration;
    if (st.perception && !S.perception) S.perception = st.perception;
    renderAll();
  } catch (e) { console.warn(e); }
}

function mergeObjectViews(views) {
  for (const v of views) {
    const o = S.objects.find((x) => x.id === v.id);
    if (o) { Object.assign(o, { state: v.state, since: v.since, reason: v.reason, zone: v.zone, box: v.anchor, match: v.match, near: v.near }); }
  }
  renderObjects();
}

// ------------------------------------------------------------------ header
function setChip(name, text, cls) {
  const c = $(`[data-chip="${name}"]`);
  if (!c) return;
  c.className = `chip ${cls}`;
  $("i", c).textContent = text;
}

function renderChips() {
  const st = S.status;
  if (!st) return;
  const cam = st.camera || {};
  setChip("camera", cam.status === "live" ? `${(cam.source || "").split("/").pop()} · ${cam.width}×${cam.height}` : (cam.status || "none"),
    cam.status === "live" ? "ok" : cam.status === "starting" ? "warn" : "bad");
  const m = st.models || {};
  setChip("mirage", m.mirage?.ready ? `ready · ${m.mirage.init_ms ?? "?"} ms init` : "loading", m.mirage?.ready ? "ok" : "warn");
  const sp = m.speech || {};
  // the recogniser push-to-talk uses (ECHO_SPEECH; docs/SPEECH.md)
  const small = sp.default === "whisper-small";
  const spReady = small ? sp.fallback?.loaded : sp.primary?.loaded;
  setChip("whistle", spReady ? (small ? "whisper small · ready" : (sp.fallback ? "whistle + whisper re-check" : "whistle · ready"))
    : (small && sp.primary?.loaded ? "whisper small · warming up" : "loading"), spReady ? "ok" : "warn");
  setChip("needle", m.needle?.loaded ? `ready · ${st.router}` : (m.needle ? "loading" : "unavailable"), m.needle?.loaded ? "ok" : "warn");
  const dc = st.discord || {};
  S.discordConfigured = !!dc.configured;
  const dchip = $('[data-chip="discord"]');
  if (dchip) dchip.title = dc.webhook ? `webhook ${dc.webhook} (token hidden)` : (dc.missing || []).length ? `not configured: ${dc.missing.join(", ")}` : "";
  setChip("discord", dc.status === "connected" ? `connected · ${dc.bot_user || ""}` : dc.status === "webhook" ? "webhook · alerts" : dc.status === "disabled" ? "not configured" : dc.status,
    dc.status === "connected" || dc.status === "webhook" ? "ok" : dc.status === "disabled" ? "off" : "warn");
  const mic = st.mic;
  setChip("mic", mic ? (mic.muted ? "muted" : mic.status.replace("live · ", "")) : "—", mic && !mic.error && !mic.muted ? "ok" : mic?.muted ? "off" : "bad");
  const pv = st.privacy || {};
  const b = $("#btnPrivacy");
  b.textContent = pv.privacy_mode ? "PRIVACY ON" : "PRIVACY OFF";
  b.classList.toggle("on", !!pv.privacy_mode);
  $("#routerTag").textContent = `ROUTER: ${st.router}`;
  const boot = st.boot || {};
  const errs = (boot.errors || []);
  const bootEl = $("#boot");
  if (boot.phase !== "ready" || errs.length) {
    bootEl.classList.add("show");
    bootEl.textContent = boot.phase !== "ready" ? `STARTING… ${boot.steps?.map((s) => s.name + (s.ok ? " ✓" : " ✗")).join(" · ")}` : `ATTENTION: ${errs.join(" · ")}`;
  } else bootEl.classList.remove("show");
  const inp = cam.input || "—";
  const badge = $("#inputBadge");
  badge.textContent = pv.privacy_mode ? "PRIVACY MODE · CAMERA PAUSED" : inp;
  badge.classList.toggle("sim", inp !== "LIVE CAMERA");
}

// ------------------------------------------------------------------ perception canvas
const cv = $("#cv");
const ctx = cv.getContext("2d");
function drawView() {
  requestAnimationFrame(drawView);
  const wrap = cv.parentElement;
  const W = wrap.clientWidth, H = wrap.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#171717"; ctx.fillRect(0, 0, W, H);
  const pv = S.status?.privacy;
  const img = S.frame;
  $("#viewEmpty").style.display = img && !pv?.privacy_mode ? "none" : "grid";
  if (pv?.privacy_mode) { $("#viewEmpty").textContent = "PRIVACY MODE — camera and microphone paused. Nothing is captured."; return; }
  if (!img) { $("#viewEmpty").textContent = S.status?.camera?.status === "unavailable" ? `Camera unavailable: ${S.status.camera.detail || ""}` : "Waiting for the camera…"; return; }
  const s = Math.min(W / img.width, H / img.height);
  const dw = img.width * s, dh = img.height * s, ox = (W - dw) / 2, oy = (H - dh) / 2;
  ctx.drawImage(img, ox, oy, dw, dh);
  const X = (v) => ox + v * dw, Y = (v) => oy + v * dh;
  const cal = S.calibration;
  if ($("#tgZones").checked && cal) {
    if (cal.desk_region?.length > 2) {
      ctx.save(); ctx.setLineDash([6, 5]); ctx.strokeStyle = "#E5FA42"; ctx.lineWidth = 1.5; ctx.beginPath();
      cal.desk_region.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)))); ctx.closePath(); ctx.stroke(); ctx.restore();
    }
    for (const z of cal.zones || []) {
      const [x1, y1, x2, y2] = z.rect;
      ctx.save();
      ctx.fillStyle = z.kind === "exclusion" ? "rgba(255,118,118,.18)" : "rgba(168,216,255,.14)";
      ctx.strokeStyle = z.kind === "exclusion" ? "#FF7676" : "#A8D8FF"; ctx.lineWidth = 2; ctx.setLineDash([8, 4]);
      ctx.fillRect(X(x1), Y(y1), X(x2) - X(x1), Y(y2) - Y(y1)); ctx.strokeRect(X(x1), Y(y1), X(x2) - X(x1), Y(y2) - Y(y1));
      ctx.setLineDash([]); label(ctx, (z.kind === "exclusion" ? "EXCLUDED · " : "") + z.name.toUpperCase(), X(x1) + 2, Y(y1) + 2, z.kind === "exclusion" ? "#FF7676" : "#A8D8FF", "#171717", 11);
      ctx.restore();
    }
  }
  const p = S.perception;
  if (!p) return;
  if ($("#tgDet").checked) {
    for (const d of p.detections || []) {
      const [x1, y1, x2, y2] = d.box;
      if ($("#tgMask").checked && d.mask) {
        ctx.save(); ctx.fillStyle = "rgba(184,181,245,.22)";
        const polys = Array.isArray(d.mask[0]) ? d.mask : [d.mask];
        for (const poly of polys) {
          ctx.beginPath();
          for (let i = 0; i + 1 < poly.length; i += 2) { const px = ox + (poly[i] / 1000) * dw, py = oy + (poly[i + 1] / 1000) * dh; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
          ctx.closePath(); ctx.fill();
        }
        ctx.restore();
      }
      ctx.save(); ctx.strokeStyle = d.label === "person" ? "#FFA96B" : "rgba(245,243,235,.75)"; ctx.lineWidth = 1.2;
      ctx.strokeRect(X(x1), Y(y1), X(x2) - X(x1), Y(y2) - Y(y1));
      if ($("#tgLabels").checked) label(ctx, `${d.label} ${(d.score ?? 0).toFixed(2)}`, X(x1), Y(y1) - 16, "rgba(23,23,23,.8)", "#F5F3EB", 10);
      ctx.restore();
    }
  }
  for (const o of p.objects || []) {
    const box = o.match?.status === "found" && o.match.box ? o.match.box : o.anchor;
    if (!box) continue;
    const [x1, y1, x2, y2] = box;
    const col = STATE_COLOR[o.state] || "#E5FA42";
    ctx.save(); ctx.lineWidth = 4; ctx.strokeStyle = "#171717"; ctx.strokeRect(X(x1) - 1, Y(y1) - 1, X(x2) - X(x1) + 2, Y(y2) - Y(y1) + 2);
    ctx.strokeStyle = col; ctx.lineWidth = 3;
    if (!(o.match?.status === "found")) ctx.setLineDash([10, 6]);
    ctx.strokeRect(X(x1), Y(y1), X(x2) - X(x1), Y(y2) - Y(y1)); ctx.setLineDash([]);
    const tag = `${o.name.toUpperCase()} · ${STATE_LABEL[o.state] || o.state}${o.match?.status === "found" ? ` · ${o.match.score.toFixed(2)}` : o.match ? ` · ${o.match.status}` : ""}`;
    label(ctx, tag, X(x1), Y(y2) + 3, col, "#171717", 12, true);
    ctx.restore();
  }
  // HUD: be explicit about timing so nothing looks smoother than it is
  const age = S.frameMeta && p ? Math.max(0, S.frameMeta.t - p.t) : null;
  const q = p.scene_quality || {};
  const hud = [`OBS #${p.seq}`, `MIRAGE ${p.timings?.mirage_ms?.toFixed(0)} ms`, `BOXES FROM ${age !== null ? (age * 1000).toFixed(0) + " ms" : "?"} BEFORE THIS FRAME`];
  if (q.quality && q.quality !== "ok") hud.push(`<span class="warn">SCENE: ${q.quality.toUpperCase().replace("_", " ")}</span>`);
  $("#hud").innerHTML = hud.map((h) => (h.startsWith("<span") ? h : `<span>${esc(h)}</span>`)).join("");
}

function label(c, text, x, y, bg, fg, size = 11, bold = false) {
  c.font = `${bold ? 700 : 500} ${size}px "IBM Plex Mono", monospace`;
  const w = c.measureText(text).width + 8;
  c.fillStyle = bg; c.fillRect(x, y, w, size + 6);
  if (bold) { c.strokeStyle = "#171717"; c.lineWidth = 1.5; c.strokeRect(x, y, w, size + 6); }
  c.fillStyle = fg; c.fillText(text, x + 4, y + size + 1);
}

// ------------------------------------------------------------------ waveform
const wave = $("#wave"), wctx = wave.getContext("2d");
function drawWave() {
  requestAnimationFrame(drawWave);
  const W = wave.clientWidth, H = wave.clientHeight, dpr = window.devicePixelRatio || 1;
  if (wave.width !== Math.round(W * dpr)) { wave.width = Math.round(W * dpr); wave.height = Math.round(H * dpr); }
  wctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  wctx.fillStyle = "#171717"; wctx.fillRect(0, 0, W, H);
  const n = S.levels.length, bw = W / n;
  const col = S.speaking || S.micState === "suppressed" ? "#B8B5F5" : S.micState === "recording" ? "#FF7676" : "#E5FA42";
  wctx.fillStyle = col;
  for (let i = 0; i < n; i++) {
    const v = Math.min(1, Math.sqrt(S.levels[i]) * 3.2);
    const h = Math.max(1, v * (H - 6));
    wctx.fillRect(i * bw, (H - h) / 2, Math.max(1, bw - 1), h);
  }
  wctx.fillStyle = "#F5F3EB"; wctx.font = '500 10px "IBM Plex Mono", monospace';
  wctx.fillText(S.speaking ? "ECHO SPEAKING · MIC INPUT DROPPED" : (S.micState || "").toUpperCase(), 6, 12);
}

// ------------------------------------------------------------------ objects
function renderObjects() {
  const el = $("#objects");
  if (!S.objects.length) { el.innerHTML = `<div class="empty">No objects yet. Say “Echo, remember this as my wallet” or press + ENROLL.</div>`; return; }
  el.innerHTML = S.objects.map((o) => {
    const c = o.match?.cues || {};
    const cue = (k, l) => (c[k] === undefined || c[k] < 0 ? "" : `<div class="cue">${l} ${Number(c[k]).toFixed(2)}<div class="cue__bar"><i style="width:${Math.max(0, Math.min(1, c[k])) * 100}%"></i></div></div>`);
    return `<div class="obj" data-id="${o.id}">
      <img class="obj__img" src="/api/objects/${o.id}/reference/0" alt="">
      <div class="obj__main">
        <div class="obj__top"><span class="obj__name">${esc(o.name)}</span><span class="state" data-s="${o.state}">${STATE_LABEL[o.state] || o.state}</span></div>
        <div class="obj__reason">${esc(o.reason || "")}</div>
        <div class="obj__meta"><span>LAST SEEN ${o.last_seen_at ? fmtT(o.last_seen_at) + " · " + ago(o.last_seen_at) : "never"}</span>
          ${o.zone ? `<span>ZONE ${esc(o.zone)}</span>` : ""}${o.near?.length ? `<span>NEAR ${esc(o.near[0].label)}</span>` : ""}
          <span>${o.observations ?? 0} OBS · ${o.references} REFS</span>${o.match ? `<span>${esc(o.match.method)}</span>` : ""}</div>
        <div class="cues">${cue("histogram", "HIST")}${cue("orb", "ORB")}${cue("size", "SIZE")}${cue("label", "LABEL")}${cue("anchor_ncc", "ANCHOR")}${cue("background_ncc", "BG")}</div>
        <div class="obj__actions"><button class="ds-btn ds-btn--sm" data-act="watch">WATCH</button><button class="ds-btn ds-btn--sm" data-act="history">HISTORY</button>
          <button class="ds-btn ds-btn--sm ds-btn--danger" data-act="forget">FORGET</button></div>
      </div></div>`;
  }).join("");
}

$("#objects").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-act]");
  if (!b) return;
  const o = S.objects.find((x) => x.id === b.closest(".obj").dataset.id);
  if (b.dataset.act === "watch") runText(`watch my ${o.name}`);
  if (b.dataset.act === "history") runText(`history of my ${o.name}`);
  if (b.dataset.act === "forget" && await confirmBox(`Forget “${o.name}” and delete all its observations, events and pictures?`)) {
    await api(`/api/objects/${o.id}`, { method: "DELETE" }); toast(`${o.name} forgotten`); loadState();
  }
});

// ------------------------------------------------------------------ rules
function renderRules() {
  const el = $("#rules");
  const now = Date.now() / 1000;
  $("#rulesCount").textContent = `${S.rules.length} RULE${S.rules.length === 1 ? "" : "S"}`;
  if (!S.rules.length) { el.innerHTML = `<div class="empty">No rules. Try: “agar mera wallet gayab ho jaaye toh Discord pe bata dena”.</div>`; return; }
  el.innerHTML = S.rules.map((r) => {
    const paused = !r.active || (r.paused_until && r.paused_until > now);
    const orphan = r.target_type === "object" && !S.objects.some((o) => o.id === r.target_id);
    return `<div class="rule ${paused || orphan ? "paused" : ""}" data-id="${r.id}">
      <div class="rule__sum">${esc(r.summary)}${orphan ? ` <span class="sub">OBJECT DELETED: this rule can never fire. Remove it with ×.</span>` : ""}</div>
      <div class="rule__act">${paused ? `<button class="ds-btn ds-btn--sm" data-act="resume">RESUME</button>` : `<button class="ds-btn ds-btn--sm" data-act="pause">PAUSE 10M</button>`}
        <button class="ds-btn ds-btn--sm ds-btn--danger" data-act="delete">×</button></div>
      <div class="rule__meta"><span class="rule__chans">${CHANNELS.map((c) => `<button class="chan ${c}${r.channels.includes(c) ? "" : " off"}" data-act="chan" data-ch="${c}"
          aria-pressed="${r.channels.includes(c)}" title="${r.channels.includes(c) ? "click to stop" : "click to also"} notifying via ${c}">${c.toUpperCase()}</button>`).join("")}</span>
        <label>COOLDOWN <input class="rule__num" type="number" min="0" max="86400" step="1" data-f="cooldown_s" value="${r.cooldown_s}">s</label><span>MAX ${r.max_per_hour}/H</span>
        ${r.target_type === "object" ? `<label>+ABSENCE <input class="rule__num" type="number" min="0" max="86400" step="1" data-f="min_absence_s" value="${r.min_absence_s}">s</label>` : ""}
        ${r.paused_until && r.paused_until > now ? `<span>PAUSED UNTIL ${fmtT(r.paused_until)}</span>` : ""}
        ${r.last_triggered_at ? `<span>LAST FIRED ${fmtT(r.last_triggered_at)}</span>` : ""}<span>BY ${esc(r.created_by)}</span></div></div>`;
  }).join("");
}
const CHANNELS = ["local", "voice", "discord"];
async function patchRule(id, body) {
  const r = await api(`/api/rules/${id}`, { method: "PATCH", body });
  if (r.error) toast(r.error.split("\n").slice(0, 2).join(" "), "alert");
  loadState();
  return r;
}
$("#rules").addEventListener("change", async (e) => {
  const inp = e.target.closest("input.rule__num");
  if (!inp) return;
  const v = Number(inp.value);
  if (!Number.isFinite(v) || v < 0) { toast("Enter a number of seconds (0 or more)", "alert"); loadState(); return; }
  await patchRule(inp.closest(".rule").dataset.id, { [inp.dataset.f]: v });
});
$("#rules").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-act]");
  if (!b) return;
  const id = b.closest(".rule").dataset.id;
  if (b.dataset.act === "chan") {
    const r = S.rules.find((x) => x.id === id);
    const ch = b.dataset.ch;
    const next = r.channels.includes(ch) ? r.channels.filter((c) => c !== ch) : [...r.channels, ch];
    if (!next.length) { toast("A rule needs at least one channel", "alert"); return; }
    if (ch === "discord" && !r.channels.includes(ch) && !S.discordConfigured)
      toast("Discord is not configured: these alerts will be stored as suppressed. See README → Discord.", "alert");
    await patchRule(id, { channels: next });
    return;
  }
  if (b.dataset.act === "pause") await api(`/api/rules/${id}/pause`, { method: "POST", body: { minutes: 10 } });
  if (b.dataset.act === "resume") await api(`/api/rules/${id}/resume`, { method: "POST" });
  if (b.dataset.act === "delete" && await confirmBox("Delete this rule?")) await api(`/api/rules/${id}`, { method: "DELETE" });
  loadState();
});

// ------------------------------------------------------------------ events
const ALERT_KINDS = new Set(["object_missing", "object_reappeared", "camera_unavailable", "camera_restored", "zone_new_object", "person_returned", "occlusion_prolonged"]);
function renderEvents() {
  const el = $("#events");
  let evs = S.events;
  if (S.evFilter === "alerts") evs = evs.filter((e) => ALERT_KINDS.has(e.kind));
  if (S.evFilter === "states") evs = evs.filter((e) => !ALERT_KINDS.has(e.kind));
  if (!evs.length) { el.innerHTML = `<li class="empty">No events yet.</li>`; return; }
  el.innerHTML = evs.slice(0, 60).map((e) => {
    const imgs = [];
    if (e.before_snapshot_id) imgs.push(`<figure><img src="/api/snapshots/${e.before_snapshot_id}" alt=""><figcaption>LAST CONFIRMED</figcaption></figure>`);
    if (e.after_snapshot_id) imgs.push(`<figure><img src="/api/snapshots/${e.after_snapshot_id}" alt=""><figcaption>${e.kind === "object_missing" ? "NOW" : "SEEN"}</figcaption></figure>`);
    return `<li class="ev" data-sev="${e.severity}"><div class="ev__t">${fmtT(e.t)}</div>
      <div class="ev__b"><span class="ev__k">${esc(e.kind.replace(/_/g, " ").toUpperCase())}</span>${esc(e.summary)}
      ${e.details?.transition_reason ? `<span class="sub">${esc(e.details.transition_reason)}</span>` : ""}
      ${e.details?.input && e.details.input !== "LIVE CAMERA" ? `<span class="sub">SOURCE: ${esc(e.details.input)}</span>` : ""}
      ${imgs.length ? `<div class="ev__imgs">${imgs.join("")}</div>` : ""}</div></li>`;
  }).join("");
}
$("#evFilter").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  $$("#evFilter button").forEach((x) => x.classList.toggle("on", x === b));
  S.evFilter = b.dataset.f; renderEvents();
});

// ------------------------------------------------------------------ notifications
function upsertNote(n) {
  if (!n) return;
  const i = S.notes.findIndex((x) => x.id === n.id);
  if (i >= 0) S.notes[i] = { ...S.notes[i], ...n }; else S.notes.unshift(n);
  renderNotes();
}
function renderNotes() {
  const el = $("#notes");
  const c = {};
  S.notes.forEach((n) => (c[n.status] = (c[n.status] || 0) + 1));
  $("#outboxCounts").textContent = Object.entries(c).map(([k, v]) => `${v} ${k}`).join(" · ");
  if (!S.notes.length) { el.innerHTML = `<li class="empty">No notifications yet.</li>`; return; }
  el.innerHTML = S.notes.slice(0, 40).map((n) => {
    const rec = n.receipt || {};
    const http = rec.http_status ? ` · HTTP ${rec.http_status}` : "";
    const why = n.status === "delivered"
      ? `${n.channel === "discord" ? "accepted by Discord" : "delivered"} ${fmtT(n.delivered_at)}${http}${rec.delivery_ms ? ` · ${rec.delivery_ms} ms` : ""}${rec.message_id ? ` · msg ${rec.message_id}` : ""}`
      : n.status === "pending" ? `waiting: ${n.last_error || "queued"}${n.attempts ? ` · ${n.attempts} attempts` : ""}`
      : n.status === "failed" ? `${n.last_error || "failed"}${n.status_reason ? ` · ${n.status_reason}` : ""}` : (n.status_reason || n.last_error || "");
    return `<li class="note"><span class="note__ch ${n.channel}">${n.channel.toUpperCase()}</span><span class="note__title">${esc(n.title)}</span>
      <span class="note__st" data-s="${n.status}">${n.channel === "discord" && n.status === "delivered" ? "SENT" : n.status.toUpperCase()}</span>
      <span class="note__body">${esc(n.body)}\n${esc(why)}${n.confidence === "unconfirmed" ? "\nUNCONFIRMED (low-confidence alert)" : ""}</span></li>`;
  }).join("");
}

// ------------------------------------------------------------------ performance
function renderPerf() {
  const m = S.metrics;
  if (!m) return;
  const L = m.latency_ms || {};
  const lat = (k) => L[k] ? `${L[k].avg.toFixed(0)}<small>ms</small>` : "—";
  const foot = (k) => L[k] ? `p95 ${L[k].p95.toFixed(0)} · n ${L[k].n}` : "no samples yet";
  const p = m.process || {};
  const cells = [
    ["Camera capture", `${m.capture_fps.toFixed(1)}<small>fps</small>`, "frames from ffmpeg", true],
    ["Mirage inference", `${m.inference_per_s.toFixed(2)}<small>/s</small>`, `${m.mode} · every ${m.interval_s}s`, true],
    ["Mirage latency", lat("mirage_ms"), foot("mirage_ms")],
    ["Observation total", lat("observation_total_ms"), foot("observation_total_ms")],
    ["Matching / object", lat("match_ms"), foot("match_ms")],
    ["Frame age at inference", lat("frame_age_at_inference_ms"), foot("frame_age_at_inference_ms")],
    ["Result age (frame → result)", lat("result_age_ms"), foot("result_age_ms")],
    ["Whisper small STT", lat("whisper-small_ms"), foot("whisper-small_ms")],
    ["Whistle STT", lat("whistle_ms"), foot("whistle_ms")],
    ["Whisper retry / re-check", lat("whisper_fallback_ms"), foot("whisper_fallback_ms")],
    ["Needle routing", lat("needle_ms"), foot("needle_ms")],
    ["Command end-to-end", lat("command_total_ms"), foot("command_total_ms")],
    ["Process memory", `${p.rss_mb ?? "—"}<small>MB</small>`, `RSS · pressure ${p.memory_pressure ?? "?"}`],
    ["Process CPU", `${p.cpu_percent ?? "—"}<small>%</small>`, `100% = one core · ${p.cpu_count} cores`],
    ["Preview stream", `${m.preview_fps.toFixed(1)}<small>fps</small>`, "display only, not inference"],
    ["Observations", `${m.observations}`, `${m.skipped_frames} frames skipped (expected)`],
    ["Outbox", `${(m.outbox?.delivered || 0)}<small>sent</small>`, Object.entries(m.outbox || {}).map(([k, v]) => `${k} ${v}`).join(" · ") || "empty"],
  ];
  $("#perf").innerHTML = cells.map(([l, v, f, hero]) => `<div class="m ${hero ? "m--hero" : ""}"><div class="m__l">${l}</div><div class="m__v">${v}</div><div class="m__f">${f}</div></div>`).join("");
  const p2 = S.perception;
  $("#viewFoot").innerHTML = p2 ? [`${p2.detections.length} detections`, `inference ${p2.timings.inference_w}×${p2.timings.inference_h}`,
    `scene ${p2.scene_quality.quality}`, `brightness ${p2.scene_quality.brightness?.toFixed?.(0)}`, `motion ${(p2.scene_quality.motion * 100).toFixed(1)}%`,
    `observed ${fmtT(p2.t)}`].map(esc).join(" · ") : "—";
}

// ------------------------------------------------------------------ trace
function renderTraceStep(d) {
  if (d.start) {
    S.traceId = d.id;
    $$("#trace li").forEach((li) => { li.className = ""; $("span", li).innerHTML = ""; });
    $("#voiceState").textContent = `processing (${d.source})…`;
    return;
  }
  if (!d.step) return;
  if (d.id !== S.traceId && !String(d.id).startsWith("discord")) return;
  const li = $(`#trace li[data-step="${d.step}"]`);
  if (!li) return;
  li.className = d.status || "done";
  const sp = $("span", li);
  let html = "";
  switch (d.step) {
    case "VOICE INPUT": html = `${d.duration_s}s · RMS ${d.rms} · ${esc(d.capture)} · <code>not stored</code>`; break;
    case "TRANSCRIPT": {
      const prev = sp.innerHTML ? sp.innerHTML + "<br>" : "";
      html = prev + (d.error ? `<b>${esc(d.model || "")}</b> failed: ${esc(d.error)}` : `“${esc(d.text)}”<span class="sub">${esc(d.model)}${d.ms ? ` · ${d.ms} ms` : ""}${d.reason ? ` · ${esc(d.reason)}` : ""}</span>`);
      break;
    }
    case "TOOL SELECTION": html = d.tool ? `<code>${esc(d.tool)}</code> via ${esc(d.router || "")}${d.confidence != null ? ` · conf ${Number(d.confidence).toFixed(2)}` : ""}${d.decision ? `<span class="sub">${esc(d.decision)}</span>` : ""}`
      : `${esc(d.decision || "no tool")}${d.question ? `<span class="sub">${esc(d.question)}</span>` : ""}`; break;
    case "VALIDATED ARGUMENTS": html = d.error ? `rejected: ${esc(d.error)}` : `<code>${esc(JSON.stringify(d.args))}</code><span class="sub">schema ${esc(d.schema)} · extra fields forbidden</span>`; break;
    case "EXECUTION": html = d.error ? `${esc(d.tool)} failed: ${esc(d.error)}` : `${esc(d.tool || "")}${d.ms != null ? ` · ${d.ms} ms` : ""}${d.reason ? ` · ${esc(d.reason)}` : ""}${d.reply ? `<span class="sub">${esc(d.reply)}</span>` : ""}`; break;
    case "RESULT": html = `${esc(d.reply || d.reason || "")}<span class="sub">${d.total_ms ? d.total_ms + " ms total" : ""}${d.spoken ? " · spoken" : ""}</span>`;
      $("#voiceState").textContent = S.speaking ? "ECHO speaking" : "ready"; break;
  }
  sp.innerHTML = html;
}

// ------------------------------------------------------------------ voice / commands
const ptt = $("#ptt");
let recording = false;
async function pttDown() {
  if (recording) return;
  const r = await api("/api/ptt/start", { method: "POST" }).catch((e) => ({ ok: false, error: e.message }));
  if (!r.ok) { toast(r.error || "microphone unavailable", "alert"); return; }
  recording = true; ptt.classList.add("rec"); $(".ptt__txt", ptt).textContent = "LISTENING…";
}
async function pttUp() {
  if (!recording) return;
  recording = false; ptt.classList.remove("rec"); ptt.classList.add("busy"); $(".ptt__txt", ptt).textContent = "THINKING…";
  const r = await api("/api/ptt/stop", { method: "POST" }).catch((e) => ({ error: e.message }));
  ptt.classList.remove("busy"); $(".ptt__txt", ptt).textContent = "HOLD TO TALK";
  if (r.error && !r.trace) toast(r.error);
  softRefresh();
}
ptt.addEventListener("pointerdown", (e) => { e.preventDefault(); pttDown(); });
window.addEventListener("pointerup", pttUp);
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !e.repeat && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName) && !document.querySelector("dialog[open]")) { e.preventDefault(); pttDown(); }
  if (e.key === "Escape" && !$("#present").hidden) exitPresent();
  if (!$("#present").hidden && /^[1-9]$/.test(e.key)) setStage(Number(e.key) - 1);
});
window.addEventListener("keyup", (e) => { if (e.code === "Space") pttUp(); });

async function runText(text) {
  const r = await api("/api/command", { method: "POST", body: { text } }).catch((e) => ({ error: e.message }));
  if (r.error && !r.trace) toast(r.error, "alert");
  if (r.result?.proposal) showCandidates(r.result.proposal);
  softRefresh();
  return r;
}
$("#cmdForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const t = $("#cmdInput").value.trim();
  if (!t) return;
  $("#cmdInput").value = "";
  runText(t);
});

// ------------------------------------------------------------------ privacy
$("#btnPrivacy").addEventListener("click", async () => {
  const on = !S.status?.privacy?.privacy_mode;
  await api("/api/privacy", { method: "POST", body: { enabled: on } });
  toast(on ? "Privacy mode on: camera and microphone paused" : "Privacy mode off", on ? "" : "ok");
  if (on) S.frame = null;
  loadState();
});

// ------------------------------------------------------------------ confirm dialog
function confirmBox(text) {
  return new Promise((res) => {
    const d = $("#mConfirm");
    $("#confirmText").textContent = text;
    d.showModal();
    const done = (v) => { d.close(); $("#confirmYes").onclick = $("#confirmNo").onclick = null; res(v); };
    $("#confirmYes").onclick = () => done(true);
    $("#confirmNo").onclick = () => done(false);
  });
}
$$("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));

// ------------------------------------------------------------------ enrollment
let enrollSel = null, enrollBox = null, enrollImg = null, enrollProposal = null;
$("#btnEnroll").addEventListener("click", () => { $("#mEnroll").showModal(); $("#enrollName").focus(); });
$("#enrollPropose").addEventListener("click", async () => {
  const name = $("#enrollName").value.trim();
  if (!name) return toast("Type a name first");
  let r = await api("/api/enroll/propose", { method: "POST", body: { name } });
  if (r.error && r.can_reenroll && confirm(`${name} is already registered.\n\nRe-enroll it from the current camera view? ` +
      "Its history, rules and earlier references are kept; it must be seen again before any absence is reported.")) {
    r = await api("/api/enroll/propose", { method: "POST", body: { name, reenroll: true } });
  }
  if (r.error) return toast(r.error, "alert");
  showCandidates(r);
});
function showCandidates(p) {
  enrollProposal = p; enrollSel = null; enrollBox = null;
  const d = $("#mEnroll");
  if (!d.open) d.showModal();
  $("#enrollName").value = p.name;
  $("#enrollCands").innerHTML = p.candidates.length ? p.candidates.map((c) => `<button class="cand" data-i="${c.i}"><img src="${c.thumb}" alt="">
    <div>${esc(c.label)} · ${c.score}${c.label_matches_name ? " · NAME MATCH" : ""}</div></button>`).join("")
    : `<div class="empty">Mirage found no clear candidate. Draw a box on the frame below.</div>`;
  enrollImg = new Image();
  enrollImg.onload = drawEnroll;
  enrollImg.src = p.frame_thumb;
  $("#enrollConfirm").disabled = true;
}
$("#enrollCands").addEventListener("click", (e) => {
  const b = e.target.closest(".cand");
  if (!b) return;
  $$(".cand").forEach((x) => x.classList.toggle("sel", x === b));
  enrollSel = Number(b.dataset.i); enrollBox = null; $("#enrollConfirm").disabled = false; drawEnroll();
});
const ec = $("#enrollCanvas");
function drawEnroll() {
  if (!enrollImg?.width) return;
  ec.width = enrollImg.width; ec.height = enrollImg.height;
  const c = ec.getContext("2d");
  c.drawImage(enrollImg, 0, 0);
  const draw = (b, col, w) => { c.strokeStyle = col; c.lineWidth = w; c.strokeRect(b[0] * ec.width, b[1] * ec.height, (b[2] - b[0]) * ec.width, (b[3] - b[1]) * ec.height); };
  for (const cand of enrollProposal?.candidates || []) draw(cand.box, cand.i === enrollSel ? "#E5FA42" : "rgba(245,243,235,.6)", cand.i === enrollSel ? 3 : 1);
  if (enrollBox) draw(enrollBox, "#E5FA42", 3);
}
let dragStart = null;
const relPos = (canvas, e) => { const r = canvas.getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]; };
ec.addEventListener("pointerdown", (e) => { dragStart = relPos(ec, e); });
ec.addEventListener("pointermove", (e) => {
  if (!dragStart) return;
  const p = relPos(ec, e);
  enrollBox = [Math.min(dragStart[0], p[0]), Math.min(dragStart[1], p[1]), Math.max(dragStart[0], p[0]), Math.max(dragStart[1], p[1])];
  enrollSel = null; $$(".cand").forEach((x) => x.classList.remove("sel")); drawEnroll();
});
ec.addEventListener("pointerup", () => { dragStart = null; if (enrollBox && enrollBox[2] - enrollBox[0] > 0.01) $("#enrollConfirm").disabled = false; });
$("#enrollConfirm").addEventListener("click", async () => {
  const body = { id: enrollProposal.id, on_desk: $("#enrollOnDesk").checked };
  if (enrollBox) body.box = enrollBox; else body.candidate = enrollSel;
  const r = await api("/api/enroll/confirm", { method: "POST", body });
  if (r.error) return toast(r.error, "alert");
  toast(`${r.name} enrolled`, "ok"); $("#mEnroll").close(); loadState();
});
$("#enrollCancel").addEventListener("click", async () => { await api("/api/enroll/cancel", { method: "POST" }); $("#mEnroll").close(); });

// ------------------------------------------------------------------ calibration
let calib = { desk: [], zones: [], tool: "desk", img: null }, zdrag = null;
$("#btnCalib").addEventListener("click", async () => {
  const prof = S.calibration || {};
  calib.desk = (prof.desk_region || []).map((p) => [...p]);
  calib.zones = (prof.zones || []).map((z) => ({ name: z.name, kind: z.kind, rect: [...z.rect] }));
  calib.img = new Image();
  calib.img.onload = drawCalib;
  calib.img.src = `/api/frame.jpg?t=${Date.now()}`;
  await camLoad(true);
  $("#mCalib").showModal(); renderZoneList(); calibLive();
});
// camera source: devices are listed fresh from the system on every REFRESH (nothing is hardcoded)
async function camLoad(fillForm = false) {
  const cams = await api("/api/cameras");
  const cur = cams.current?.source, curKind = cams.current?.kind;
  const keep = fillForm ? null : $("#camSelect").value;
  const opts = cams.devices.map((d) => `<option value="device|${esc(d.name)}">${esc(d.name)}</option>`);
  if (cur && curKind === "device" && !cams.current_connected) opts.unshift(`<option value="device|${esc(cur)}">${esc(cur)} (NOT CONNECTED)</option>`);
  opts.push(...cams.files.map((f) => `<option value="file|${esc(f)}">FILE · ${esc(f)}</option>`));
  $("#camSelect").innerHTML = opts.join("");
  const want = keep || (cur ? (curKind === "file" ? `file|${(cams.files.find((f) => cur.endsWith(f)) || "")}` : `device|${cur}`) : "");
  if ([...$("#camSelect").options].some((o) => o.value === want)) $("#camSelect").value = want;
  if (fillForm) {
    const res = `${cams.capture.width}x${cams.capture.height}`;
    if (![...$("#camRes").options].some((o) => o.value === res)) $("#camRes").insertAdjacentHTML("beforeend", `<option value="${res}">${res.replace("x", "×")}</option>`);
    $("#camRes").value = res; $("#camFps").value = cams.capture.fps;
  }
  const c = cams.current || {};
  const conn = !cams.current ? "NO CAMERA" : (c.kind === "device" && !cams.current_connected) ? "NOT CONNECTED" : String(c.status || "?").toUpperCase();
  $("#camStatus").innerHTML = [
    `ACTIVE: ${esc(cur || "none")} · ${conn}${c.width ? ` · ${c.width}×${c.height}` : ""}${c.device_fps ? ` @ ${c.device_fps} fps` : ""}`,
    `FRAMES: ${c.frames ?? 0} · RESTARTS: ${c.restarts ?? 0} · MONITORING: ${esc(String(cams.monitoring || "?").toUpperCase())}`,
    `DESK CALIBRATION FOR THIS CAMERA: ${cams.calibrated ? "SAVED" : "NONE — capture the background below"}`,
    `${cams.devices.length} CAMERA${cams.devices.length === 1 ? "" : "S"} CONNECTED${cams.error ? ` · ${esc(cams.error)}` : ""}`,
  ].map((x) => `<div>${x}</div>`).join("");
  return cams;
}
let calibTimer = null;
function calibLive() {                         // live preview while the dialog is open (paused while drawing a zone)
  clearInterval(calibTimer);
  calibTimer = setInterval(() => {
    if (!$("#mCalib").open) { clearInterval(calibTimer); calibTimer = null; return; }
    if (zdrag) return;
    const img = new Image();
    img.onload = () => { calib.img = img; drawCalib(); };
    img.src = `/api/frame.jpg?t=${Date.now()}`;
  }, 1000);
}
setInterval(() => { if ($("#mCalib").open) camLoad(); }, 3000);
$("#camRefresh").addEventListener("click", async () => {
  const cams = await camLoad();
  toast(`${cams.devices.length} camera${cams.devices.length === 1 ? "" : "s"} found`, "ok");
});
$("#calibTool").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  $$("#calibTool button").forEach((x) => x.classList.toggle("on", x === b)); calib.tool = b.dataset.t;
});
const cc = $("#calibCanvas");
function drawCalib() {
  const img = calib.img;
  if (!img?.width) return;
  const s = Math.min(1, 1000 / img.width);
  cc.width = img.width * s; cc.height = img.height * s;
  const c = cc.getContext("2d");
  c.drawImage(img, 0, 0, cc.width, cc.height);
  const P = ([x, y]) => [x * cc.width, y * cc.height];
  if (calib.desk.length) {
    c.strokeStyle = "#E5FA42"; c.lineWidth = 2; c.fillStyle = "rgba(229,250,66,.12)"; c.beginPath();
    calib.desk.forEach((p, i) => { const [x, y] = P(p); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    if (calib.desk.length > 2) c.closePath();
    c.fill(); c.stroke();
    calib.desk.forEach((p) => { const [x, y] = P(p); c.fillStyle = "#E5FA42"; c.fillRect(x - 4, y - 4, 8, 8); });
  }
  for (const z of calib.zones) {
    const [x1, y1] = P(z.rect), [x2, y2] = P([z.rect[2], z.rect[3]]);
    c.strokeStyle = z.kind === "exclusion" ? "#FF7676" : "#A8D8FF"; c.lineWidth = 2; c.strokeRect(x1, y1, x2 - x1, y2 - y1);
    c.fillStyle = c.strokeStyle; c.font = '700 12px "IBM Plex Mono"'; c.fillText(z.name.toUpperCase(), x1 + 4, y1 + 14);
  }
}
cc.addEventListener("pointerdown", (e) => {
  const p = relPos(cc, e);
  if (calib.tool === "desk") { calib.desk.push(p.map((v) => +v.toFixed(4))); drawCalib(); return; }
  zdrag = { start: p, z: { name: ($("#zoneName").value.trim() || (calib.tool === "exclusion" ? "excluded area" : `zone ${calib.zones.length + 1}`)), kind: calib.tool, rect: [...p, ...p] } };
  calib.zones.push(zdrag.z);
});
cc.addEventListener("pointermove", (e) => {
  if (!zdrag) return;
  const p = relPos(cc, e), s = zdrag.start;
  zdrag.z.rect = [Math.min(s[0], p[0]), Math.min(s[1], p[1]), Math.max(s[0], p[0]), Math.max(s[1], p[1])].map((v) => +v.toFixed(4));
  drawCalib();
});
cc.addEventListener("pointerup", () => {
  if (zdrag && (zdrag.z.rect[2] - zdrag.z.rect[0] < 0.02 || zdrag.z.rect[3] - zdrag.z.rect[1] < 0.02)) calib.zones.pop();
  zdrag = null; renderZoneList(); drawCalib();
});
function renderZoneList() {
  $("#zoneList").innerHTML = [`DESK REGION: ${calib.desk.length ? calib.desk.length + " points" : "whole frame"}`,
    ...calib.zones.map((z) => `${z.kind.toUpperCase()}: ${esc(z.name)} [${z.rect.map((v) => v.toFixed(2)).join(", ")}]`)].map((x) => `<div>${x}</div>`).join("");
}
$("#calibUndo").addEventListener("click", () => { if (calib.tool === "desk") calib.desk.pop(); else calib.zones.pop(); renderZoneList(); drawCalib(); });
$("#calibClear").addEventListener("click", () => { calib.desk = []; calib.zones = []; renderZoneList(); drawCalib(); });
$("#calibSave").addEventListener("click", async () => {
  const body = { zones: calib.zones, capture_background: $("#calibBg").checked };
  if (calib.desk.length >= 3) body.desk_region = calib.desk;
  const r = await api("/api/calibration", { method: "POST", body });
  if (r.error) return toast(r.error, "alert");
  toast(`Calibration saved${body.capture_background ? " with background reference" : ""}`, "ok"); $("#mCalib").close(); loadState();
});
$("#camApply").addEventListener("click", async () => {
  const v = $("#camSelect").value;
  if (!v) return toast("No camera selected — plug one in and press REFRESH", "alert");
  const i = v.indexOf("|"), kind = v.slice(0, i), source = v.slice(i + 1);
  const [width, height] = $("#camRes").value.split("x").map(Number);
  const b = $("#camApply"); b.disabled = true; b.textContent = "SWITCHING…";
  $("#camStatus").innerHTML = "<div>SUSPENDING MONITORING · OPENING CAMERA · WAITING FOR FRAMES…</div>";
  try {
    const r = await api("/api/camera", { method: "POST", body: { kind, source, width, height, fps: Number($("#camFps").value) || null } });
    if (r.error) { toast(r.error, "alert"); return; }
    S.frame = null;
    toast(`Camera: ${source}` + (r.reacquiring ? ` · ${r.reacquiring} object(s) will be reacquired before any alert` : ""), "ok");
    if (r.warning) toast(r.warning, "alert");
    else if (!r.calibrated) toast("This camera has no desk calibration yet: clear the desk, tick CAPTURE BACKGROUND and SAVE", "alert");
  } finally {
    b.disabled = false; b.textContent = "APPLY";
    await camLoad(); setTimeout(loadState, 800);
  }
});

// ------------------------------------------------------------------ settings
const SETTINGS_META = {
  voice: { _t: "Voice & personality", personality: ["select", ["hinglish", "echo_bro", "friendly", "professional", "sarcastic", "minimal"], "hinglish / echo_bro speak random Hinglish lines"],
    speak_last_seen: ["bool", null, "say the stored last-seen time in spoken missing alerts"],
    tts_engine: ["select", ["macos", "hima_onnx", "hima_mlx", "kokoro", "indus"], "see VOICE LAB · docs/VOICE_MODEL_EVALUATION.md"],
    neural_voice: ["text", null, "voice for the neural engine"], speech_rate: ["number", null, "0.75..1.35"],
    speech_profile: ["select", ["auto", "native_mixed", "phonetic_devanagari", "roman", "raw_mixed"], "how text is rewritten for speech"],
    voice: ["text", null, "macOS say voice (fallback)"], rate_wpm: ["number"],
    volume: ["number", null, "0..1"], muted: ["bool"], hands_free: ["bool", null, "energy VAD; push-to-talk works either way"] },
  agent: { _t: "Agent", router: ["select", ["parser-first", "needle-first", "parser-only", "needle-only"], "chosen from measured accuracy (docs/EVALUATION_REPORT.md)"], speak_text_replies: ["bool"] },
  notifications: { _t: "Notifications", local_desktop: ["bool"], voice_alerts: ["bool"], discord_alerts: ["bool"], alert_max_age_s: ["number", null, "older undelivered alerts expire"], max_retries: ["number"] },
  privacy: { _t: "Privacy", camera_paused: ["bool"], mic_muted: ["bool"], remote_snapshots: ["bool", null, "allow /snapshot over Discord (off by default)"],
    evidence_uploads: ["bool", null, "attach evidence crops to Discord alerts (off by default)"], snapshot_retention_days: ["number"], store_reference_images: ["bool"] },
  state: { _t: "Temporal logic", missing_candidate_misses: ["number"], confirm_missing_misses: ["number"], confirm_missing_s: ["number"], reappear_confirm_hits: ["number"],
    present_confirm_hits: ["number"], move_threshold: ["number"], occlusion_timeout_s: ["number"] },
  perception: { _t: "Perception", idle_interval_s: ["number"], burst_interval_s: ["number"], min_score: ["number"], inference_max_side: ["number"], preview_fps: ["number"] },
  matching: { _t: "Matching", found_threshold: ["number"], absent_threshold: ["number"], anchor_ncc_present: ["number"], background_ncc_absent: ["number"] },
};
$("#btnSettings").addEventListener("click", () => {
  const st = S.settings;
  $("#settingsBody").innerHTML = Object.entries(SETTINGS_META).map(([g, fields]) => `<div class="sg"><h4>${fields._t}</h4>${Object.entries(fields).filter(([k]) => k !== "_t").map(([k, [type, opts, hint]]) => {
    const v = st[g][k], id = `s_${g}_${k}`;
    const input = type === "bool" ? `<input type="checkbox" id="${id}" ${v ? "checked" : ""}>` : type === "select"
      ? `<select id="${id}">${opts.map((o) => `<option ${o === v ? "selected" : ""}>${o}</option>`).join("")}</select>`
      : `<input type="${type === "number" ? "number" : "text"}" step="any" id="${id}" value="${esc(v ?? "")}">`;
    return `<label class="sf"><span>${k.replace(/_/g, " ")}</span>${input}${hint ? `<small>${hint}</small>` : ""}</label>`;
  }).join("")}</div>`).join("");
  $("#mSettings").showModal();
});
$("#settingsBody").addEventListener("change", async (e) => {
  const [, g, ...rest] = e.target.id.split("_");
  const k = rest.join("_");
  const v = e.target.type === "checkbox" ? e.target.checked : e.target.value;
  const r = await api("/api/settings", { method: "PATCH", body: { [g]: { [k]: v } } });
  S.settings = r.settings; toast(`${g}.${k} = ${v}`);
});
$("#delSnapshots").addEventListener("click", async () => { if (await confirmBox("Delete every stored snapshot?")) { const r = await api("/api/privacy/delete", { method: "POST", body: { what: "snapshots" } }); toast(`deleted ${r.snapshots_deleted} snapshots`); } });
$("#delEvents").addEventListener("click", async () => { if (await confirmBox("Delete event history (events, transitions, observations)?")) { await api("/api/privacy/delete", { method: "POST", body: { what: "events" } }); toast("event history deleted"); loadState(); } });
$("#delAll").addEventListener("click", async () => {
  if (!(await confirmBox("Delete ALL memory: objects, references, observations, events, rules, notifications, snapshots?"))) return;
  const r = await api("/api/privacy/delete", { method: "POST", body: { what: "all", confirm: "DELETE" } });
  toast(r.error || "all memory deleted"); loadState();
});

// ------------------------------------------------------------------ presentation (moves the real live panels; no mock data)
const STAGES = [
  { name: "LIVE PERCEPTION", panels: ["pView"], foot: "Mirage · on-device vision" },
  { name: "ENROLLMENT", panels: ["pView", "pObjects"], foot: "“Echo, remember this as my wallet”" },
  { name: "VISUAL MEMORY", panels: ["pObjects", "pEvents"], foot: "SQLite · observations, transitions, events" },
  { name: "VOICE → TOOL CALL", panels: ["pAgent"], foot: "Whisper small · Needle · validated tool registry" },
  { name: "WATCH RULES", panels: ["pAgent", "pRules"], foot: "typed rules · no eval()" },
  { name: "TEMPORAL STATES", panels: ["pView", "pObjects"], foot: "present → missing candidate → confirmed missing" },
  { name: "ALERT DISPATCH", panels: ["pNotes", "pEvents"], foot: "outbox · retries · dedupe · expiry" },
  { name: "REMOTE QUERY", panels: ["pAgent", "pEvents"], foot: "Discord slash commands · authorised users only" },
  { name: "PERFORMANCE", panels: ["pPerf", "pView"], foot: "measured on this Mac · no interpolation" },
  { name: "HINGLISH VOICE", panels: ["pVoice"], foot: "local neural TTS · speech-only normalization · facts unchanged" },
];
let stageIdx = 0, aspect = "16x9";
const homes = {};
$("#stageBtns").innerHTML = STAGES.map((s, i) => `<button data-i="${i}">${i + 1} · ${s.name}</button>`).join("");
$("#stageBtns").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setStage(Number(b.dataset.i)); });
$("#btnPresent").addEventListener("click", () => { $("#present").hidden = false; setStage(stageIdx); });
$("#btnExitPresent").addEventListener("click", exitPresent);
$("#aspectSeg").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  $$("#aspectSeg button").forEach((x) => x.classList.toggle("on", x === b)); aspect = b.dataset.a; setStage(stageIdx);
});
$("#tgSafe").addEventListener("change", () => $("#stage").classList.toggle("safe", $("#tgSafe").checked));
function restorePanels() {
  for (const [id, h] of Object.entries(homes)) { const el = document.getElementById(id); h.parent.insertBefore(el, h.next); delete homes[id]; }
}
function setStage(i) {
  restorePanels();
  stageIdx = i;
  const st = STAGES[i], stage = $("#stage"), body = $("#stageBody");
  stage.classList.toggle("portrait", aspect === "9x16");
  $("#stageNum").textContent = String(i + 1).padStart(2, "0");
  $("#stageName").textContent = st.name;
  $("#stageFoot").innerHTML = `<span>${esc(st.foot)}</span><span>LIVE DATA · ${esc(S.status?.camera?.input || "")}</span>`;
  body.style.gridTemplateColumns = aspect === "9x16" || st.panels.length === 1 ? "1fr" : st.panels[0] === "pView" ? "1.5fr 1fr" : "1fr 1fr";
  body.style.gridTemplateRows = aspect === "9x16" && st.panels.length > 1 ? (st.panels[0] === "pView" ? "auto 1fr" : "1fr 1fr") : "1fr";
  for (const id of st.panels) {
    const el = document.getElementById(id);
    homes[id] = { parent: el.parentNode, next: el.nextSibling };
    body.appendChild(el);
  }
  $$("#stageBtns button").forEach((b, k) => b.classList.toggle("on", k === i));
  fitStage();
}
function fitStage() {
  const wrap = $("#stageWrap"), stage = $("#stage");
  const w = stage.offsetWidth, h = stage.offsetHeight;
  const s = Math.min(wrap.clientWidth / w, wrap.clientHeight / h);
  stage.style.transform = `scale(${s})`;
}
function exitPresent() { restorePanels(); $("#present").hidden = true; }
window.addEventListener("resize", () => { if (!$("#present").hidden) fitStage(); });

// ------------------------------------------------------------------ voice lab
// Everything here is read from /api/voice*; numbers are the backend's own measurements of the last real synthesis.
const VL = { info: null, samples: null, mode: "samples", dict: [], timer: null };
const fmtMB = (b) => (b ? `${(b / 1e6).toFixed(1)} MB` : "—");
const fmtMs = (v) => (v == null ? "—" : `${Math.round(v)} ms`);
function vlSoon() { clearTimeout(VL.timer); VL.timer = setTimeout(vlLoad, 400); }
function vlEngine(key) { return VL.info?.engines.find((e) => e.key === key); }
async function vlLoad() {
  try { VL.info = await api("/api/voice"); } catch (e) { $("#vlStatus").textContent = `unavailable: ${e.message}`; return; }
  const I = VL.info, t = I.tts;
  const sel = $("#vlEngine"), keep = sel.value || t.engine;
  sel.innerHTML = I.engines.map((e) => `<option value="${e.key}" ${e.key === keep ? "selected" : ""} ${e.available ? "" : "disabled"}>${esc(e.label)}${e.key === t.engine ? " · ACTIVE" : ""}${e.available ? "" : " (missing)"}</option>`).join("");
  $("#vlPersona").innerHTML = I.personalities.map((p) => `<option ${p === S.settings?.voice?.personality ? "selected" : ""}>${p}</option>`).join("");
  $("#vlProfile").innerHTML = I.profiles.map((p) => `<option ${p === t.profile ? "selected" : ""}>${p}</option>`).join("");
  $("#vlRate").value = t.rate; $("#vlRateV").textContent = `${Number(t.rate).toFixed(2)}×`;
  $("#vlVol").value = t.volume; $("#vlVolV").textContent = `${Math.round(t.volume * 100)}%`;
  const activeVoice = t.engine === "macos" ? t.requested_voice : t.neural_voice;
  $("#vlStatus").textContent = [`ACTIVE: ${t.engine_label || t.engine}`, activeVoice, t.speaking ? "SPEAKING" : t.status, t.muted ? "MUTED" : null].filter(Boolean).join(" · ");
  vlRenderEngine();
  if (!VL.dirty) { VL.dict = Object.entries(I.pronunciations || {}); vlRenderDict(); }
  const c = t.cache;
  $("#vlCache").textContent = `cache: ${c.items} clips · ${c.mb} MB of ${c.max_mb} MB · ${c.hits} hits / ${c.misses} misses · kept ${c.retention_days} days`;
}
function vlRenderEngine() {
  const I = VL.info, t = I.tts, key = $("#vlEngine").value, e = vlEngine(key);
  if (!e) return;
  const cur = key === "macos" ? t.requested_voice : t.neural_voice;
  const keepV = $("#vlVoice").dataset.engine === key ? $("#vlVoice").value : (e.voices.includes(cur) ? cur : e.voice);
  $("#vlVoice").innerHTML = e.voices.map((v) => `<option ${v === keepV ? "selected" : ""}>${esc(v)}</option>`).join("");
  $("#vlVoice").dataset.engine = key;
  const active = key === t.engine, last = t.last && t.last.engine === key ? t.last : null;
  const row = (k, v, cls = "") => `<dt>${k}</dt><dd class="${cls}">${v}</dd>`;
  $("#vlKv").innerHTML = row("status", active ? (t.loaded_engine === key || key === "macos" ? "LOADED · ACTIVE" : "ACTIVE · LOADING") : e.loaded ? "LOADED" : "NOT LOADED", active ? "ok" : "")
    + row("backend", esc(e.backend)) + row("model size", key === "macos" ? "built into macOS" : fmtMB(e.asset_bytes))
    + row("sample rate", `${e.sample_rate} Hz`) + row("streaming", e.streaming ? "yes (frame by frame)" : "sentence by sentence")
    + row("cold init", fmtMs(e.init_ms)) + row("last TTFA", last ? `${fmtMs(last.first_audio_ms)}${last.cached ? " (cache)" : ""}` : "—")
    + row("last synth", last ? `${fmtMs(last.synth_ms)} · RTF ${last.rtf ?? "—"}` : "—")
    + (active && t.fallbacks_used ? row("fallbacks", `${t.fallbacks_used} × macOS say`, "warn") : "") + (active && t.error ? row("error", esc(t.error), "warn") : "");
  $("#vlEngineNote").className = `vl__note t-mono${e.available ? "" : " bad"}`;
  const g = e.gender && typeof e.gender === "object" ? e.gender[$("#vlVoice").value] : e.gender;
  $("#vlEngineNote").textContent = e.available ? `${g ? g + " voice · " : ""}${e.voices.length} voice${e.voices.length === 1 ? "" : "s"} · default text profile: ${e.profile}` : `not available: ${e.why}`;
  $("#vlActivate").disabled = !e.available || (active && cur === $("#vlVoice").value);
}
function vlRenderDict() {
  $("#vlDict").innerHTML = VL.dict.length ? VL.dict.map(([w, say], i) => `<div class="d"><input class="ds-input ds-input--sm" data-i="${i}" data-k="0" value="${esc(w)}" placeholder="written">`
    + `<input class="ds-input ds-input--sm" data-i="${i}" data-k="1" value="${esc(say)}" placeholder="spoken as"><button class="ds-btn ds-btn--sm ds-btn--ghost" data-del="${i}" title="remove">×</button></div>`).join("")
    : `<div class="vl__note t-mono">No custom pronunciations yet. Example: “Coke” → “कोक”.</div>`;
}
function vlChoice() { return { engine: $("#vlEngine").value, voice: $("#vlVoice").value }; }
function vlShowNorm(n) {
  $("#vlOrig").textContent = n.original ?? $("#vlText").value; $("#vlNorm").textContent = n.normalized ?? n.text ?? "—";
  $("#vlProf").textContent = n.profile || "—"; $("#vlSteps").textContent = (n.steps || []).length ? `steps: ${n.steps.join(" → ")}` : "";
}
async function vlPreview() {
  const text = $("#vlText").value.trim(); if (!text) return;
  try { vlShowNorm(await api("/api/voice/preview", { method: "POST", body: { text, ...vlChoice() } })); } catch (e) { toast(e.message, "alert"); }
}
let vlPrevT = null;
$("#vlText").addEventListener("input", () => { clearTimeout(vlPrevT); vlPrevT = setTimeout(vlPreview, 350); });
$("#vlEngine").addEventListener("change", () => { vlRenderEngine(); vlPreview(); });
$("#vlVoice").addEventListener("change", () => { vlRenderEngine(); vlPreview(); });
$("#vlRefresh").addEventListener("click", vlLoad);
async function vlPatch(voice) { const r = await api("/api/settings", { method: "PATCH", body: { voice } }); S.settings = r.settings; return r; }
$("#vlActivate").addEventListener("click", async () => {
  const { engine, voice } = vlChoice();
  await vlPatch(engine === "macos" ? { tts_engine: engine, voice } : { tts_engine: engine, neural_voice: voice });
  toast(`ECHO will speak with ${vlEngine(engine).label} · ${voice} (loading…)`, "ok"); setTimeout(vlLoad, 1500); setTimeout(vlLoad, 6000);
});
$("#vlRate").addEventListener("input", () => { $("#vlRateV").textContent = `${Number($("#vlRate").value).toFixed(2)}×`; });
$("#vlRate").addEventListener("change", () => vlPatch({ speech_rate: Number($("#vlRate").value) }));
$("#vlVol").addEventListener("input", () => { $("#vlVolV").textContent = `${Math.round($("#vlVol").value * 100)}%`; });
$("#vlVol").addEventListener("change", () => vlPatch({ volume: Number($("#vlVol").value) }));
$("#vlPersona").addEventListener("change", async () => { await vlPatch({ personality: $("#vlPersona").value }); toast(`personality: ${$("#vlPersona").value}`); });
$("#vlProfile").addEventListener("change", async () => { await vlPatch({ speech_profile: $("#vlProfile").value }); vlPreview(); });
$("#vlPlay").addEventListener("click", async () => {
  const text = $("#vlText").value.trim(); if (!text) return;
  $("#vlResult").textContent = "speaking on ECHO's speakers…";
  try {
    const r = await api("/api/voice/test", { method: "POST", body: { text, play: true, ...vlChoice() } });
    if (r.error) { $("#vlResult").textContent = r.error; return; }
    const x = r.result || {}; vlShowNorm(x);
    $("#vlResult").textContent = `${x.label} · ${x.voice} · first audio ${fmtMs(x.first_audio_ms)}${x.cached ? " (cache)" : ""} · synth ${fmtMs(x.synth_ms)} for ${x.audio_s}s audio · RTF ${x.rtf ?? "—"}${x.fallback ? " · FELL BACK TO macOS say" : ""}${x.cancelled ? " · cancelled" : ""}`;
    vlLoad();
  } catch (e) { $("#vlResult").textContent = e.message; }
});
$("#vlSynth").addEventListener("click", async () => {
  const text = $("#vlText").value.trim(); if (!text) return;
  $("#vlResult").textContent = "synthesizing…";
  try {
    const r = await api("/api/voice/test", { method: "POST", body: { text, play: false, ...vlChoice() } });
    vlShowNorm({ original: text, normalized: r.normalized, steps: r.steps, profile: "" }); vlPreview();
    $("#vlAudio").src = r.clip; $("#vlAudio").play();
    $("#vlResult").textContent = `${r.label} · ${r.voice} · synth ${fmtMs(r.synth_ms)} for ${r.audio_s}s audio · RTF ${r.rtf ?? "—"} (engine loaded for this request unless active)`;
  } catch (e) { $("#vlResult").textContent = e.message; }
});
$("#vlStop").addEventListener("click", () => { $("#vlAudio").pause(); api("/api/speak/stop", { method: "POST" }); });
$("#vlDict").addEventListener("input", (e) => { const i = e.target.dataset.i; if (i == null) return; VL.dict[i][Number(e.target.dataset.k)] = e.target.value; VL.dirty = true; });
$("#vlDict").addEventListener("click", (e) => { const d = e.target.dataset.del; if (d == null) return; VL.dict.splice(Number(d), 1); VL.dirty = true; vlRenderDict(); });
$("#vlDictAdd").addEventListener("click", () => { VL.dict.push(["", ""]); VL.dirty = true; vlRenderDict(); });
$("#vlDictSave").addEventListener("click", async () => {
  const entries = Object.fromEntries(VL.dict.map(([a, b]) => [a.trim(), b.trim()]).filter(([a, b]) => a && b));
  try { const r = await api("/api/voice/pronunciations", { method: "PUT", body: { entries } }); VL.dirty = false; VL.dict = Object.entries(r); vlRenderDict(); toast(`${VL.dict.length} pronunciations saved`, "ok"); vlPreview(); }
  catch (e) { toast(e.message, "alert"); }
});
$("#vlCacheClear").addEventListener("click", async () => { const r = await api("/api/voice/cache/clear", { method: "POST" }); toast(`removed ${r.removed} cached clips`); vlLoad(); });

// comparison: pre-generated benchmark clips (output/voice_comparison) or a custom phrase through several engines
$("#vlCmpMode").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  $$("#vlCmpMode button").forEach((x) => x.classList.toggle("on", x === b)); VL.mode = b.dataset.m;
  $("#vlSampleCtl").hidden = VL.mode !== "samples"; $("#vlCustomCtl").hidden = VL.mode !== "custom";
  if (VL.mode === "custom") vlRenderCustomPick(); vlRenderCmp();
});
async function vlLoadSamples() {
  try { VL.samples = await api("/api/voice/samples"); } catch { VL.samples = { clips: [] }; }
  const M = VL.samples;
  $("#vlSent").innerHTML = (M.sentences || []).map((x) => `<option value="${x.n}">${String(x.n).padStart(2, "0")} · ${esc(x.A)}</option>`).join("");
  $("#vlFmt").innerHTML = Object.entries(M.formats || {}).map(([k, v]) => `<option value="${k}" ${k === "D" ? "selected" : ""}>${k} · ${esc(v)}</option>`).join("");
  vlRenderCmp();
}
$("#vlSent").addEventListener("change", vlRenderCmp);
$("#vlFmt").addEventListener("change", vlRenderCmp);
function vlRenderCustomPick() {
  if (!VL.info) return;
  $("#vlCmpEngines").innerHTML = VL.info.engines.filter((e) => e.available).map((e) => `<label class="tog"><input type="checkbox" data-e="${e.key}" ${["macos", "hima_onnx", "kokoro"].includes(e.key) ? "checked" : ""}><span>${esc(e.label)}</span></label>`).join("");
}
function vlRenderCmp() {
  if (VL.mode !== "samples") return;
  const M = VL.samples || { clips: [] };
  if (!M.clips.length) { $("#vlCmpGrid").innerHTML = ""; $("#vlCmpNote").textContent = M.note || "no benchmark samples found"; return; }
  const n = Number($("#vlSent").value), f = $("#vlFmt").value;
  const rows = M.clips.filter((c) => c.sentence === n && c.format === f && c.file);
  $("#vlCmpNote").textContent = `${rows.length} clips · generated by scripts/voice_bench.py · ASR CER is a Whisper-small round trip on a consonant skeleton (intelligibility proxy, not a naturalness score: listen)`;
  $("#vlCmpGrid").innerHTML = rows.map((c) => `<div class="vc"><b>${esc(c.engine)} · ${esc(c.voice)}</b><div class="m">input: ${esc(c.input)}</div>`
    + `<audio controls preload="none" src="/api/voice/samples/${c.file.split("/").map(encodeURIComponent).join("/")}"></audio>`
    + `<div class="m">${c.skeleton_cer != null ? `ASR CER ${c.skeleton_cer.toFixed(2)} · heard: ${esc(c.asr_text)}` : "ASR not scored yet"}</div></div>`).join("");
}
$("#vlCmpRun").addEventListener("click", async () => {
  const text = $("#vlText").value.trim(); if (!text) return toast("Type a test phrase first");
  const engines = $$("#vlCmpEngines input:checked").map((i) => ({ engine: i.dataset.e }));
  if (!engines.length) return toast("Pick at least one engine");
  $("#vlCmpNote").textContent = `synthesizing “${text}” with ${engines.length} engines, one at a time (each loaded, used, unloaded)…`; $("#vlCmpGrid").innerHTML = "";
  try {
    const r = await api("/api/voice/compare", { method: "POST", body: { text, engines } });
    $("#vlCmpNote").textContent = `custom phrase · ${r.results.length} engines · synth time includes no model load`;
    $("#vlCmpGrid").innerHTML = r.results.map((x) => x.error ? `<div class="vc err"><b>${esc(x.engine)}</b><div class="m">${esc(x.error)}</div></div>`
      : `<div class="vc"><b>${esc(x.label)} · ${esc(x.voice)}</b><div class="m">spoken as: ${esc(x.normalized)}</div><audio controls src="${x.clip}"></audio><div class="m">synth ${fmtMs(x.synth_ms)} · ${x.audio_s}s audio · RTF ${x.rtf ?? "—"}</div></div>`).join("");
  } catch (e) { $("#vlCmpNote").textContent = e.message; }
});
vlLoad().then(vlPreview); vlLoadSamples();
setInterval(() => { if (document.visibilityState === "visible") vlLoad(); }, 20000);

// ------------------------------------------------------------------ misc
function renderAll() { renderChips(); renderObjects(); renderRules(); renderEvents(); renderNotes(); renderPerf(); }
setInterval(() => {
  const d = new Date();
  const zone = TZ === "Asia/Kolkata" ? "IST"
    : new Intl.DateTimeFormat("en-US", { timeZone: TZ, timeZoneName: "short" }).formatToParts(d).find((p) => p.type === "timeZoneName")?.value || "";
  $("#clock").textContent = `${d.toLocaleTimeString("en-GB", { hour12: false, timeZone: TZ })} ${zone}`;
}, 500);
setInterval(loadState, 5000);
loadState(); connect(); drawView(); drawWave();
