"""Visual memory repository: every read and write of ECHO's persistent state.

All answers ECHO gives about the past are built from rows returned here; there
is no free-text memory and no LLM conversation history.
"""
from __future__ import annotations

import os
import re
import shutil
import uuid
from difflib import SequenceMatcher
from pathlib import Path

from .. import config
from ..core import clock
from .db import Database, dumps, loads

_JSON_COLS = {"matching", "last_box", "box", "nearby", "details", "desk_region", "rect", "spec", "candidates",
              "arguments", "result", "trace", "payload"}


def _row(d: dict | None) -> dict | None:
    if d is None:
        return None
    for k in list(d):
        if k in _JSON_COLS:
            d[k] = loads(d[k])
    return d


def _rows(rows: list[dict]) -> list[dict]:
    return [_row(r) for r in rows]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", (text or "").lower())).strip()


class MemoryStore:
    def __init__(self, db: Database, data_dir: Path | None = None) -> None:
        self.db = db
        self.data_dir = Path(data_dir or config.DATA_DIR)
        self.references_dir = self.data_dir / "references"
        self.snapshots_dir = self.data_dir / "snapshots"
        self.references_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ settings / audit
    def get_setting(self, key: str, default=None):
        row = self.db.one("SELECT value FROM settings WHERE key = ?", (key,))
        return loads(row["value"]) if row else default

    def set_setting(self, key: str, value) -> None:
        self.db.execute("INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                        (key, dumps(value), clock.now()))

    def audit(self, actor: str, action: str, details: dict | None = None) -> None:
        self.db.execute("INSERT INTO audit_log (t, actor, action, details) VALUES (?, ?, ?, ?)",
                        (clock.now(), actor, action, dumps(details)))

    def audit_log(self, limit: int = 100) -> list[dict]:
        return _rows(self.db.query("SELECT * FROM audit_log ORDER BY t DESC LIMIT ?", (limit,)))

    # ------------------------------------------------------------------ cameras / calibration
    def upsert_camera(self, cam_id: str, name: str, kind: str, source: str) -> None:
        now = clock.now()
        self.db.execute("INSERT INTO cameras (id, name, kind, source, created_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET name = excluded.name, last_seen_at = excluded.last_seen_at",
                        (cam_id, name, kind, source, now, now))

    def active_profile(self, camera_id: str) -> dict | None:
        prof = _row(self.db.one("SELECT * FROM calibration_profiles WHERE camera_id = ? AND active = 1 "
                                "ORDER BY updated_at DESC LIMIT 1", (camera_id,)))
        if prof:
            prof["zones"] = _rows(self.db.query("SELECT * FROM zones WHERE profile_id = ? ORDER BY created_at", (prof["id"],)))
        return prof

    def save_profile(self, camera_id: str, name: str, desk_region: list | None, frame_w: int, frame_h: int,
                     background_path: str | None = None, profile_id: str | None = None) -> dict:
        now = clock.now()
        if profile_id and self.db.one("SELECT id FROM calibration_profiles WHERE id = ?", (profile_id,)):
            sets, params = ["name = ?", "desk_region = ?", "frame_w = ?", "frame_h = ?", "updated_at = ?"], \
                [name, dumps(desk_region), frame_w, frame_h, now]
            if background_path is not None:
                sets.append("background_path = ?")
                params.append(background_path)
            self.db.execute(f"UPDATE calibration_profiles SET {', '.join(sets)} WHERE id = ?", (*params, profile_id))
        else:
            profile_id = str(uuid.uuid4())
            with self.db.transaction():
                self.db.execute("UPDATE calibration_profiles SET active = 0 WHERE camera_id = ?", (camera_id,))
                self.db.execute("INSERT INTO calibration_profiles (id, camera_id, name, desk_region, background_path, frame_w, frame_h, "
                                "active, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                (profile_id, camera_id, name, dumps(desk_region), background_path, frame_w, frame_h, now, now))
        return self.active_profile(camera_id)

    def set_zones(self, profile_id: str, zones: list[dict]) -> None:
        with self.db.transaction():
            self.db.execute("DELETE FROM zones WHERE profile_id = ?", (profile_id,))
            for z in zones:
                self.db.execute("INSERT INTO zones (id, profile_id, name, kind, rect, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                                (z.get("id") or str(uuid.uuid4()), profile_id, z["name"], z.get("kind", "zone"),
                                 dumps([round(float(v), 4) for v in z["rect"]]), clock.now()))

    # ------------------------------------------------------------------ objects
    def create_object(self, name: str, category: str | None = None, aliases: list[str] | None = None,
                      matching: dict | None = None) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("object name is empty")
        if self.resolve_object(name, fuzzy=False):
            raise ValueError(f"an object called '{name}' is already registered")
        oid, now = str(uuid.uuid4()), clock.now()
        with self.db.transaction():
            self.db.execute("INSERT INTO objects (id, name, category, matching, state, state_since, created_at, updated_at) "
                            "VALUES (?, ?, ?, ?, 'ENROLLED', ?, ?, ?)", (oid, name, category, dumps(matching or {}), now, now, now))
            for alias in aliases or []:
                alias = alias.strip()
                if alias and alias.lower() != name.lower():
                    self.db.execute("INSERT OR IGNORE INTO object_aliases (object_id, alias) VALUES (?, ?)", (oid, alias))
        return self.get_object(oid)

    def get_object(self, oid: str) -> dict | None:
        obj = _row(self.db.one("SELECT * FROM objects WHERE id = ?", (oid,)))
        if obj:
            obj["aliases"] = [r["alias"] for r in self.db.query("SELECT alias FROM object_aliases WHERE object_id = ? ORDER BY alias", (oid,))]
            obj["references"] = _rows(self.db.query("SELECT * FROM reference_images WHERE object_id = ? ORDER BY created_at", (oid,)))
        return obj

    def list_objects(self) -> list[dict]:
        return [self.get_object(r["id"]) for r in self.db.query("SELECT id FROM objects ORDER BY created_at")]

    def resolve_object(self, text: str, fuzzy: bool = True) -> dict | None:
        """Find a registered object by name or alias. Exact first, then a conservative fuzzy match."""
        key = _norm(text)
        key = re.sub(r"^(my|the|mera|meri|mere)\s+", "", key)
        if not key:
            return None
        row = self.db.one("SELECT id FROM objects WHERE name = ?", (key,)) or \
            self.db.one("SELECT object_id AS id FROM object_aliases WHERE alias = ?", (key,))
        if row:
            return self.get_object(row["id"])
        singular = key[:-1] if key.endswith("s") and len(key) > 3 else key + "s"
        row = self.db.one("SELECT id FROM objects WHERE name = ?", (singular,)) or \
            self.db.one("SELECT object_id AS id FROM object_aliases WHERE alias = ?", (singular,))
        if row:
            return self.get_object(row["id"])
        if not fuzzy:
            return None
        best, best_score = None, 0.0
        names = [(r["id"], r["name"]) for r in self.db.query("SELECT id, name FROM objects")] + \
                [(r["object_id"], r["alias"]) for r in self.db.query("SELECT object_id, alias FROM object_aliases")]
        for oid, name in names:
            s = SequenceMatcher(None, key, _norm(name)).ratio()
            if s > best_score:
                best, best_score = oid, s
        return self.get_object(best) if best and best_score >= 0.8 else None

    def add_alias(self, oid: str, alias: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO object_aliases (object_id, alias) VALUES (?, ?)", (oid, alias.strip()))

    def update_object(self, oid: str, **fields) -> None:
        if not fields:
            return
        cols, params = [], []
        for k, v in fields.items():
            cols.append(f"{k} = ?")
            params.append(dumps(v) if k in _JSON_COLS else v)
        cols.append("updated_at = ?")
        params.append(clock.now())
        self.db.execute(f"UPDATE objects SET {', '.join(cols)} WHERE id = ?", (*params, oid))

    def add_reference(self, oid: str, path: str, kind: str, box: list | None, frame_w: int, frame_h: int) -> dict:
        cur = self.db.execute("INSERT INTO reference_images (object_id, path, kind, box, frame_w, frame_h, created_at) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?)", (oid, path, kind, dumps(box), frame_w, frame_h, clock.now()))
        return _row(self.db.one("SELECT * FROM reference_images WHERE id = ?", (cur.lastrowid,)))

    def references(self, oid: str) -> list[dict]:
        return _rows(self.db.query("SELECT * FROM reference_images WHERE object_id = ? ORDER BY created_at", (oid,)))

    def delete_object(self, oid: str) -> dict:
        """Delete an object and every memory of it: references, observations, transitions, events, snapshots."""
        obj = self.get_object(oid)
        if not obj:
            return {"deleted": False}
        snaps = self.db.query("SELECT id, path, crop_path FROM snapshots WHERE object_id = ?", (oid,))
        with self.db.transaction():
            counts = {
                "observations": self.db.execute("DELETE FROM observations WHERE object_id = ?", (oid,)).rowcount,
                "transitions": self.db.execute("DELETE FROM transitions WHERE object_id = ?", (oid,)).rowcount,
                "events": self.db.execute("DELETE FROM events WHERE object_id = ?", (oid,)).rowcount,
                "snapshots": self.db.execute("DELETE FROM snapshots WHERE object_id = ?", (oid,)).rowcount,
                "notifications_pending_cancelled": self.db.execute(
                    "UPDATE notifications SET status = 'expired', status_reason = 'object deleted' "
                    "WHERE object_id = ? AND status = 'pending'", (oid,)).rowcount,
                # its watch rules can never fire again (a re-enrolled object gets a new id): retire them with it
                "rules": self.db.execute(
                    "UPDATE rules SET deleted = 1, active = 0, updated_at = ? WHERE deleted = 0 "
                    "AND json_extract(spec, '$.target_type') = 'object' AND json_extract(spec, '$.target_id') = ?",
                    (clock.now(), oid)).rowcount,
            }
            self.db.execute("DELETE FROM objects WHERE id = ?", (oid,))
        for s in snaps:
            self._unlink(s["path"])
            self._unlink(s["crop_path"])
        shutil.rmtree(self.references_dir / oid, ignore_errors=True)
        return {"deleted": True, "name": obj["name"], **counts}

    # ------------------------------------------------------------------ observations
    def add_observation(self, *, t: float, camera_id: str | None, object_id: str, status: str, box=None,
                        model_label: str | None = None, model_score: float | None = None, match_score: float | None = None,
                        quality: str | None = None, zone: str | None = None, nearby=None, snapshot_id: int | None = None,
                        method: str | None = None, frame_seq: int | None = None) -> int:
        cur = self.db.execute(
            "INSERT INTO observations (t, camera_id, object_id, status, box, model_label, model_score, match_score, quality, zone, "
            "nearby, snapshot_id, method, frame_seq) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (t, camera_id, object_id, status, dumps(box), model_label, model_score, match_score, quality, zone, dumps(nearby),
             snapshot_id, method, frame_seq))
        return cur.lastrowid

    def last_found(self, oid: str, before: float | None = None) -> dict | None:
        if before is None:
            return _row(self.db.one("SELECT * FROM observations WHERE object_id = ? AND status = 'found' ORDER BY t DESC LIMIT 1", (oid,)))
        return _row(self.db.one("SELECT * FROM observations WHERE object_id = ? AND status = 'found' AND t < ? ORDER BY t DESC LIMIT 1",
                                (oid, before)))

    def last_with_snapshot(self, oid: str) -> dict | None:
        return _row(self.db.one("SELECT * FROM observations WHERE object_id = ? AND status = 'found' AND snapshot_id IS NOT NULL "
                                "ORDER BY t DESC LIMIT 1", (oid,)))

    def observations(self, oid: str, since: float | None = None, limit: int = 200) -> list[dict]:
        return _rows(self.db.query("SELECT * FROM observations WHERE object_id = ? AND t >= ? ORDER BY t DESC LIMIT ?",
                                   (oid, since or 0, limit)))

    def observation_count(self, oid: str | None = None) -> int:
        if oid:
            return self.db.one("SELECT COUNT(*) AS n FROM observations WHERE object_id = ?", (oid,))["n"]
        return self.db.one("SELECT COUNT(*) AS n FROM observations")["n"]

    # ------------------------------------------------------------------ snapshots
    def add_snapshot(self, *, t: float, camera_id: str | None, kind: str, path: str | None, crop_path: str | None = None,
                     object_id: str | None = None, box=None, w: int | None = None, h: int | None = None) -> int:
        cur = self.db.execute("INSERT INTO snapshots (t, camera_id, kind, path, crop_path, object_id, box, w, h) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (t, camera_id, kind, path, crop_path, object_id, dumps(box), w, h))
        return cur.lastrowid

    def get_snapshot(self, sid: int) -> dict | None:
        return _row(self.db.one("SELECT * FROM snapshots WHERE id = ?", (sid,)))

    def latest_snapshot(self, oid: str | None = None, kind: str | None = None) -> dict | None:
        sql, params = "SELECT * FROM snapshots WHERE 1=1", []
        if oid:
            sql += " AND object_id = ?"
            params.append(oid)
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        return _row(self.db.one(sql + " ORDER BY t DESC LIMIT 1", tuple(params)))

    def delete_snapshots(self, older_than: float | None = None) -> int:
        """Delete snapshot files and rows (all, or older than a time). Observations keep their data without the image."""
        rows = self.db.query("SELECT id, path, crop_path FROM snapshots WHERE t < ?", (older_than if older_than is not None else 1e18,))
        for r in rows:
            self._unlink(r["path"])
            self._unlink(r["crop_path"])
        with self.db.transaction():
            ids = [r["id"] for r in rows]
            for chunk in range(0, len(ids), 500):
                part = ids[chunk:chunk + 500]
                marks = ",".join("?" * len(part))
                self.db.execute(f"UPDATE observations SET snapshot_id = NULL WHERE snapshot_id IN ({marks})", tuple(part))
                self.db.execute(f"UPDATE events SET before_snapshot_id = NULL WHERE before_snapshot_id IN ({marks})", tuple(part))
                self.db.execute(f"UPDATE events SET after_snapshot_id = NULL WHERE after_snapshot_id IN ({marks})", tuple(part))
                self.db.execute(f"DELETE FROM snapshots WHERE id IN ({marks})", tuple(part))
        return len(rows)

    def _unlink(self, path: str | None) -> None:
        if not path:
            return
        p = Path(path)
        if not p.is_absolute():
            p = self.data_dir / p
        try:
            if self.data_dir in p.resolve().parents:   # never delete outside the data directory
                p.unlink(missing_ok=True)
        except OSError:
            pass

    def abs_path(self, rel: str | None) -> Path | None:
        if not rel:
            return None
        p = (self.data_dir / rel).resolve()
        return p if self.data_dir.resolve() in p.parents and p.is_file() else None

    # ------------------------------------------------------------------ transitions / events
    def add_transition(self, *, t: float, object_id: str, from_state: str | None, to_state: str, reason: str,
                       details: dict | None = None, episode: str | None = None) -> int:
        cur = self.db.execute("INSERT INTO transitions (t, object_id, from_state, to_state, reason, details, episode) "
                              "VALUES (?, ?, ?, ?, ?, ?, ?)", (t, object_id, from_state, to_state, reason, dumps(details), episode))
        return cur.lastrowid

    def transitions(self, oid: str | None = None, since: float | None = None, limit: int = 100) -> list[dict]:
        sql, params = "SELECT * FROM transitions WHERE t >= ?", [since or 0]
        if oid:
            sql += " AND object_id = ?"
            params.append(oid)
        return _rows(self.db.query(sql + " ORDER BY t DESC, id DESC LIMIT ?", (*params, limit)))

    def add_event(self, *, t: float, kind: str, summary: str, object_id: str | None = None, severity: str = "info",
                  details: dict | None = None, transition_id: int | None = None, episode: str | None = None,
                  before_snapshot_id: int | None = None, after_snapshot_id: int | None = None) -> dict:
        cur = self.db.execute(
            "INSERT INTO events (t, kind, object_id, severity, summary, details, transition_id, episode, before_snapshot_id, after_snapshot_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (t, kind, object_id, severity, summary, dumps(details), transition_id, episode, before_snapshot_id, after_snapshot_id))
        return self.get_event(cur.lastrowid)

    def get_event(self, eid: int) -> dict | None:
        return _row(self.db.one("SELECT * FROM events WHERE id = ?", (eid,)))

    def events(self, since: float | None = None, kind: str | None = None, oid: str | None = None, limit: int = 100) -> list[dict]:
        sql, params = "SELECT * FROM events WHERE t >= ?", [since or 0]
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        if oid:
            sql += " AND object_id = ?"
            params.append(oid)
        return _rows(self.db.query(sql + " ORDER BY t DESC, id DESC LIMIT ?", (*params, limit)))

    def delete_events(self, oid: str | None = None, before: float | None = None) -> dict:
        cond, params = ["1=1"], []
        if oid:
            cond.append("object_id = ?")
            params.append(oid)
        if before is not None:
            cond.append("t < ?")
            params.append(before)
        where = " AND ".join(cond)
        with self.db.transaction():
            n_e = self.db.execute(f"DELETE FROM events WHERE {where}", tuple(params)).rowcount
            n_t = self.db.execute(f"DELETE FROM transitions WHERE {where}", tuple(params)).rowcount
            n_o = self.db.execute(f"DELETE FROM observations WHERE {where}", tuple(params)).rowcount
        return {"events": n_e, "transitions": n_t, "observations": n_o}

    # ------------------------------------------------------------------ rules
    def save_rule(self, rule: dict) -> dict:
        now = clock.now()
        exists = self.db.one("SELECT id FROM rules WHERE id = ?", (rule["id"],))
        if exists:
            self.db.execute("UPDATE rules SET name = ?, spec = ?, active = ?, paused_until = ?, expires_at = ?, updated_at = ? WHERE id = ?",
                            (rule["name"], dumps(rule), int(rule.get("active", True)), rule.get("paused_until"),
                             rule.get("expires_at"), now, rule["id"]))
        else:
            self.db.execute("INSERT INTO rules (id, name, spec, active, paused_until, created_at, updated_at, expires_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (rule["id"], rule["name"], dumps(rule), int(rule.get("active", True)), rule.get("paused_until"),
                             rule.get("created_at") or now, now, rule.get("expires_at")))
        return self.get_rule(rule["id"])

    def get_rule(self, rid: str) -> dict | None:
        row = _row(self.db.one("SELECT * FROM rules WHERE id = ? AND deleted = 0", (rid,)))
        if not row:
            return None
        spec = row["spec"] or {}
        spec.update(active=bool(row["active"]), paused_until=row["paused_until"], last_triggered_at=row["last_triggered_at"],
                    created_at=row["created_at"], updated_at=row["updated_at"], expires_at=row["expires_at"])
        return spec

    def list_rules(self, include_inactive: bool = True) -> list[dict]:
        rows = self.db.query("SELECT id FROM rules WHERE deleted = 0 " + ("" if include_inactive else "AND active = 1 ") + "ORDER BY created_at")
        return [self.get_rule(r["id"]) for r in rows]

    def delete_rule(self, rid: str) -> bool:
        return self.db.execute("UPDATE rules SET deleted = 1, active = 0, updated_at = ? WHERE id = ? AND deleted = 0",
                               (clock.now(), rid)).rowcount > 0

    def record_trigger(self, rule_id: str, episode: str, t: float, event_id: int | None, outcome: str) -> bool:
        """Persist that a rule fired for an episode. False if it already fired for that episode (dedupe)."""
        try:
            self.db.execute("INSERT INTO rule_triggers (rule_id, t, event_id, episode, outcome) VALUES (?, ?, ?, ?, ?)",
                            (rule_id, t, event_id, episode, outcome))
        except Exception as exc:  # sqlite3.IntegrityError on UNIQUE(rule_id, episode)
            if "UNIQUE" in str(exc):
                return False
            raise
        if outcome == "fired":
            self.db.execute("UPDATE rules SET last_triggered_at = ? WHERE id = ?", (t, rule_id))
        return True

    def triggers_since(self, rule_id: str, since: float) -> int:
        return self.db.one("SELECT COUNT(*) AS n FROM rule_triggers WHERE rule_id = ? AND t >= ? AND outcome = 'fired'",
                           (rule_id, since))["n"]

    # ------------------------------------------------------------------ tool calls
    def log_tool_call(self, rec: dict) -> int:
        cur = self.db.execute(
            "INSERT INTO tool_calls (t, source, user_ref, instruction, transcript, stt_model, router, candidates, selected, arguments, "
            "result, ok, error, duration_ms, trace) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rec.get("t", clock.now()), rec.get("source", "unknown"), rec.get("user_ref"), rec.get("instruction"),
             rec.get("transcript"), rec.get("stt_model"), rec.get("router"), dumps(rec.get("candidates")), rec.get("selected"),
             dumps(rec.get("arguments")), dumps(rec.get("result")), int(bool(rec.get("ok"))), rec.get("error"),
             rec.get("duration_ms"), dumps(rec.get("trace"))))
        return cur.lastrowid

    def tool_calls(self, limit: int = 50) -> list[dict]:
        return _rows(self.db.query("SELECT * FROM tool_calls ORDER BY t DESC LIMIT ?", (limit,)))

    # ------------------------------------------------------------------ notifications (outbox)
    def enqueue_notification(self, *, channel: str, dedupe_key: str, title: str, body: str, payload: dict | None = None,
                             event_id: int | None = None, rule_id: str | None = None, object_id: str | None = None,
                             episode: str | None = None, expires_at: float | None = None, status: str = "pending",
                             status_reason: str | None = None) -> dict | None:
        """Insert once per dedupe key. Returns the new row, or None if this notification already exists."""
        now = clock.now()
        cur = self.db.execute(
            "INSERT OR IGNORE INTO notifications (created_at, channel, dedupe_key, event_id, rule_id, object_id, episode, title, body, "
            "payload, status, status_reason, attempts, next_attempt_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (now, channel, dedupe_key, event_id, rule_id, object_id, episode, title, body, dumps(payload), status, status_reason,
             now, expires_at))
        if cur.rowcount == 0:
            return None
        return self.get_notification(cur.lastrowid)

    def get_notification(self, nid: int) -> dict | None:
        return _row(self.db.one("SELECT * FROM notifications WHERE id = ?", (nid,)))

    def due_notifications(self, channel: str, now: float, limit: int = 10) -> list[dict]:
        return _rows(self.db.query("SELECT * FROM notifications WHERE channel = ? AND status = 'pending' AND next_attempt_at <= ? "
                                   "ORDER BY created_at LIMIT ?", (channel, now, limit)))

    def update_notification(self, nid: int, **fields) -> None:
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.db.execute(f"UPDATE notifications SET {cols} WHERE id = ?", (*[dumps(v) if k == "payload" else v for k, v in fields.items()], nid))

    def notifications(self, status: str | None = None, limit: int = 100) -> list[dict]:
        if status:
            return _rows(self.db.query("SELECT * FROM notifications WHERE status = ? ORDER BY created_at DESC LIMIT ?", (status, limit)))
        return _rows(self.db.query("SELECT * FROM notifications ORDER BY created_at DESC LIMIT ?", (limit,)))

    def notification_counts(self) -> dict:
        rows = self.db.query("SELECT status, COUNT(*) AS n FROM notifications GROUP BY status")
        return {r["status"]: r["n"] for r in rows}

    # ------------------------------------------------------------------ privacy
    def clear_all(self) -> dict:
        """Delete every memory: objects, observations, events, rules, notifications, tool logs, snapshots, references."""
        counts = {}
        with self.db.transaction():
            for table in ("observations", "transitions", "events", "snapshots", "rule_triggers", "notifications", "tool_calls",
                          "reference_images", "object_aliases", "objects"):
                counts[table] = self.db.execute(f"DELETE FROM {table}").rowcount
            counts["rules"] = self.db.execute("UPDATE rules SET deleted = 1, active = 0 WHERE deleted = 0").rowcount
        for sub in ("references", "snapshots"):
            shutil.rmtree(self.data_dir / sub, ignore_errors=True)
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)
        return counts

    def disk_usage(self) -> dict:
        def size(p: Path) -> int:
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0
        db = Path(self.db.path)
        return {"snapshots_mb": round(size(self.snapshots_dir) / 2**20, 2), "references_mb": round(size(self.references_dir) / 2**20, 2),
                "database_mb": round(sum(os.path.getsize(p) for p in (db, Path(str(db) + "-wal")) if p.exists()) / 2**20, 2)
                if self.db.path != ":memory:" else 0}
