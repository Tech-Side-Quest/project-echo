"""SQLite storage with an explicit schema-version mechanism.

One connection, WAL mode, guarded by a re-entrant lock: every component
(perception thread, audio thread, web/Discord loop) writes through it. Times are
stored as UTC epoch seconds (REAL) for indexed range queries; ISO strings are
derived when reading. JSON columns hold structured detail.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

MIGRATIONS: list[tuple[int, str]] = [
    (1, """
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL NOT NULL);

    CREATE TABLE cameras (
      id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL,
      created_at REAL NOT NULL, last_seen_at REAL);

    CREATE TABLE calibration_profiles (
      id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, name TEXT NOT NULL,
      desk_region TEXT, background_path TEXT, frame_w INTEGER, frame_h INTEGER,
      active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL, updated_at REAL NOT NULL);

    CREATE TABLE zones (
      id TEXT PRIMARY KEY, profile_id TEXT NOT NULL REFERENCES calibration_profiles(id) ON DELETE CASCADE,
      name TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('zone','exclusion')),
      rect TEXT NOT NULL, created_at REAL NOT NULL);

    CREATE TABLE objects (
      id TEXT PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE, category TEXT,
      matching TEXT NOT NULL DEFAULT '{}', state TEXT NOT NULL DEFAULT 'ENROLLED', state_since REAL,
      last_seen_at REAL, last_box TEXT, last_zone TEXT, last_observation_id INTEGER,
      created_at REAL NOT NULL, updated_at REAL NOT NULL);
    CREATE UNIQUE INDEX ux_objects_name ON objects(name);

    CREATE TABLE object_aliases (
      object_id TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
      alias TEXT NOT NULL COLLATE NOCASE, PRIMARY KEY (alias));

    CREATE TABLE reference_images (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      object_id TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
      path TEXT NOT NULL, kind TEXT NOT NULL, box TEXT, frame_w INTEGER, frame_h INTEGER, created_at REAL NOT NULL);

    CREATE TABLE snapshots (
      id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL NOT NULL, camera_id TEXT, kind TEXT NOT NULL,
      path TEXT, crop_path TEXT, object_id TEXT, box TEXT, w INTEGER, h INTEGER);
    CREATE INDEX ix_snapshots_t ON snapshots(t);
    CREATE INDEX ix_snapshots_object ON snapshots(object_id, t);

    CREATE TABLE observations (
      id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL NOT NULL, camera_id TEXT, object_id TEXT NOT NULL,
      status TEXT NOT NULL, box TEXT, model_label TEXT, model_score REAL, match_score REAL,
      quality TEXT, zone TEXT, nearby TEXT, snapshot_id INTEGER, method TEXT, frame_seq INTEGER);
    CREATE INDEX ix_obs_object_t ON observations(object_id, t);
    CREATE INDEX ix_obs_object_status_t ON observations(object_id, status, t);
    CREATE INDEX ix_obs_t ON observations(t);

    CREATE TABLE transitions (
      id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL NOT NULL, object_id TEXT NOT NULL,
      from_state TEXT, to_state TEXT NOT NULL, reason TEXT NOT NULL, details TEXT, episode TEXT);
    CREATE INDEX ix_tr_object_t ON transitions(object_id, t);
    CREATE INDEX ix_tr_t ON transitions(t);

    CREATE TABLE events (
      id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL NOT NULL, kind TEXT NOT NULL, object_id TEXT,
      severity TEXT NOT NULL DEFAULT 'info', summary TEXT NOT NULL, details TEXT,
      transition_id INTEGER, episode TEXT, before_snapshot_id INTEGER, after_snapshot_id INTEGER);
    CREATE INDEX ix_events_t ON events(t);
    CREATE INDEX ix_events_object_t ON events(object_id, t);
    CREATE INDEX ix_events_kind_t ON events(kind, t);

    CREATE TABLE rules (
      id TEXT PRIMARY KEY, name TEXT NOT NULL, spec TEXT NOT NULL,
      active INTEGER NOT NULL DEFAULT 1, paused_until REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
      last_triggered_at REAL, expires_at REAL, deleted INTEGER NOT NULL DEFAULT 0);

    CREATE TABLE rule_triggers (
      id INTEGER PRIMARY KEY AUTOINCREMENT, rule_id TEXT NOT NULL, t REAL NOT NULL,
      event_id INTEGER, episode TEXT NOT NULL, outcome TEXT NOT NULL,
      UNIQUE(rule_id, episode));
    CREATE INDEX ix_rt_rule_t ON rule_triggers(rule_id, t);

    CREATE TABLE tool_calls (
      id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL NOT NULL, source TEXT NOT NULL, user_ref TEXT,
      instruction TEXT, transcript TEXT, stt_model TEXT, router TEXT, candidates TEXT, selected TEXT,
      arguments TEXT, result TEXT, ok INTEGER, error TEXT, duration_ms REAL, trace TEXT);
    CREATE INDEX ix_tool_calls_t ON tool_calls(t);

    CREATE TABLE notifications (
      id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL, channel TEXT NOT NULL,
      dedupe_key TEXT NOT NULL UNIQUE, event_id INTEGER, rule_id TEXT, object_id TEXT, episode TEXT,
      title TEXT NOT NULL, body TEXT NOT NULL, payload TEXT,
      status TEXT NOT NULL CHECK (status IN ('pending','delivered','failed','suppressed','expired')),
      status_reason TEXT, attempts INTEGER NOT NULL DEFAULT 0, next_attempt_at REAL, delivered_at REAL,
      last_error TEXT, expires_at REAL);
    CREATE INDEX ix_notif_status_next ON notifications(status, next_attempt_at);
    CREATE INDEX ix_notif_created ON notifications(created_at);

    CREATE TABLE audit_log (
      id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, details TEXT);
    CREATE INDEX ix_audit_t ON audit_log(t);
    """),
]

SCHEMA_VERSION = MIGRATIONS[-1][0]


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self.conn.execute("PRAGMA journal_mode = WAL")
                self.conn.execute("PRAGMA synchronous = NORMAL")
            self.migrate()

    # -- schema ------------------------------------------------------------
    def version(self) -> int:
        with self.lock:
            self.conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL, applied_at REAL NOT NULL)")
            row = self.conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
            return int(row["v"] or 0)

    def migrate(self) -> list[int]:
        applied = []
        with self.lock:
            current = self.version()
            for version, sql in MIGRATIONS:
                if version <= current:
                    continue
                self.conn.execute("BEGIN")
                try:
                    for statement in [s.strip() for s in sql.split(";") if s.strip()]:
                        self.conn.execute(statement)
                    self.conn.execute("INSERT INTO schema_version (version, applied_at) VALUES (?, ?)", (version, time.time()))
                    self.conn.execute("COMMIT")
                except Exception:
                    self.conn.execute("ROLLBACK")
                    raise
                applied.append(version)
        return applied

    # -- helpers -------------------------------------------------------------
    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self.lock:
            return self.conn.execute(sql, params)

    def query(self, sql: str, params: tuple | dict = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | dict = ()) -> dict | None:
        with self.lock:
            row = self.conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def transaction(self):
        return _Tx(self)

    def close(self) -> None:
        with self.lock:
            self.conn.close()


class _Tx:
    def __init__(self, db: Database) -> None:
        self.db = db

    def __enter__(self):
        self.db.lock.acquire()
        self.db.conn.execute("BEGIN")
        return self.db

    def __exit__(self, exc_type, exc, tb):
        try:
            self.db.conn.execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            self.db.lock.release()
        return False


def dumps(value) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def loads(value):
    if value is None or value == "":
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None
