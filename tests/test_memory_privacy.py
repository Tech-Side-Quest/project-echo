from backend.memory.db import Database
from backend.memory.store import MemoryStore


def test_delete_object_removes_everything(store, tmp_path):
    o = store.create_object("wallet")
    (tmp_path / "references" / o["id"]).mkdir(parents=True)
    (tmp_path / "references" / o["id"] / "r.jpg").write_bytes(b"x")
    store.add_observation(t=1, camera_id="c", object_id=o["id"], status="found", box=[0, 0, 1, 1])
    store.add_event(t=1, kind="object_missing", object_id=o["id"], summary="s")
    (tmp_path / "snapshots").mkdir(exist_ok=True)
    (tmp_path / "snapshots" / "a.jpg").write_bytes(b"x")
    store.add_snapshot(t=1, camera_id="c", kind="event", path="snapshots/a.jpg", object_id=o["id"])
    store.enqueue_notification(channel="discord", dedupe_key="k", title="t", body="b", object_id=o["id"])
    res = store.delete_object(o["id"])
    assert res["observations"] == 1 and res["events"] == 1 and res["snapshots"] == 1 and res["notifications_pending_cancelled"] == 1
    assert not (tmp_path / "snapshots" / "a.jpg").exists() and not (tmp_path / "references" / o["id"]).exists()


def test_snapshot_paths_cannot_escape_data_dir(store, tmp_path):
    assert store.abs_path("../../etc/passwd") is None
    assert store.abs_path("/etc/passwd") is None


def test_restart_persistence(tmp_path):
    s1 = MemoryStore(Database(tmp_path / "p.sqlite"), tmp_path)
    o = s1.create_object("wallet", aliases=["batua"])
    s1.add_observation(t=100, camera_id="c", object_id=o["id"], status="found", box=[0.1, 0.1, 0.2, 0.2], zone="desk")
    s1.update_object(o["id"], state="PRESENT", last_seen_at=100)
    s1.db.conn.close()
    s2 = MemoryStore(Database(tmp_path / "p.sqlite"), tmp_path)
    assert s2.resolve_object("batua")["id"] == o["id"]
    assert s2.last_found(o["id"])["zone"] == "desk"
    assert s2.get_object(o["id"])["state"] == "PRESENT"


def test_resolve_object_fuzzy_and_plural(store):
    store.create_object("headphones")
    assert store.resolve_object("my headphone")["name"] == "headphones"
    assert store.resolve_object("headphnes")["name"] == "headphones"
    assert store.resolve_object("laptop") is None


def test_clear_all(store):
    store.create_object("wallet")
    store.add_event(t=1, kind="x", summary="s")
    store.clear_all()
    assert store.list_objects() == [] and store.events() == []
