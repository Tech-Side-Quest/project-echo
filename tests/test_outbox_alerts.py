from backend.notifications.outbox import DeliveryError, Outbox
from backend.notifications import personality
from backend.rules.schema import Channel, Condition, Rule


class Chan:
    def __init__(self, name="discord", up=True, fail=None):
        self.name, self.up, self.fail, self.sent = name, up, fail, []

    def available(self):
        return (self.up, "" if self.up else "offline")

    def deliver(self, item):
        if self.fail:
            raise self.fail
        self.sent.append(item)
        return {"message_id": "m1"}


def test_store_before_send_and_dedupe(store):
    ob = Outbox(store)
    ch = Chan()
    ob.register(ch)
    assert ob.enqueue(channel="discord", dedupe_key="r:e:discord", title="t", body="b")
    assert ob.enqueue(channel="discord", dedupe_key="r:e:discord", title="t", body="b") is None
    ob.dispatch_once()
    assert len(ch.sent) == 1 and store.notifications()[0]["status"] == "delivered"


def test_offline_keeps_pending_without_counting_attempts(store):
    ob = Outbox(store)
    ch = Chan(up=False)
    ob.register(ch)
    item = ob.enqueue(channel="discord", dedupe_key="k", title="t", body="b")
    ob.dispatch_once()
    n = store.get_notification(item["id"])
    assert n["status"] == "pending" and n["attempts"] == 0 and "offline" in n["last_error"]
    ch.up = True
    ob.dispatch_once(now=n["next_attempt_at"] + 1)
    assert store.get_notification(item["id"])["status"] == "delivered"


def test_retry_backoff_then_fail(store):
    ob = Outbox(store, max_retries=2)
    ob.register(Chan(fail=DeliveryError("HTTP 500")))
    item = ob.enqueue(channel="discord", dedupe_key="k", title="t", body="b")
    ob.dispatch_once()
    n = store.get_notification(item["id"])
    assert n["status"] == "pending" and n["attempts"] == 1 and n["next_attempt_at"] > n["created_at"]
    ob.dispatch_once(now=n["next_attempt_at"] + 1)
    assert store.get_notification(item["id"])["status"] == "failed"


def test_non_retryable_and_expiry_and_stale(store):
    ob = Outbox(store, max_age_s=10, is_stale=lambda it: "object is visible again" if it["title"] == "stale" else None)
    ob.register(Chan(fail=DeliveryError("forbidden", retryable=False)))
    a = ob.enqueue(channel="discord", dedupe_key="a", title="x", body="b")
    b = ob.enqueue(channel="discord", dedupe_key="b", title="stale", body="b")
    ob.dispatch_once()
    assert store.get_notification(a["id"])["status"] == "failed"
    assert store.get_notification(b["id"])["status"] == "expired"
    c = ob.enqueue(channel="discord", dedupe_key="c", title="x", body="b")
    ob.dispatch_once(now=c["created_at"] + 3600)
    assert store.get_notification(c["id"])["status"] == "expired"


def test_personality_never_changes_facts():
    facts = {"name": "wallet", "zone": "charging zone", "near": "laptop", "last_seen": "12 Dec 2026, 19:14:32 IST",
             "confirmed": "12 Dec 2026, 19:15:01 IST"}
    texts = {p: personality.render("object_missing", p, facts, seed="1") for p in personality.PERSONALITIES}
    assert len({t["facts_text"] for t in texts.values()}) == 1
    assert "stolen" not in " ".join(t["text"].lower() for t in texts.values())
    assert texts["hinglish"]["title"].startswith("BHAI, WALLET GAYAB HAI")


def test_alert_channels_and_suppression(app):
    o = app.store.create_object("wallet")
    rule = app.rules.create(Rule(name="w", target_type="object", target_id=o["id"], target_name="wallet",
                                 condition=Condition.object_missing, channels=[Channel.local, Channel.voice, Channel.discord]))
    ev = app.store.add_event(t=1000, kind="object_missing", object_id=o["id"], summary="gone", episode="ep",
                             details={"first_miss": 990, "zone": "desk"})
    items = app.alerts.on_fire(rule, ev, "confirmed")
    st = {i["channel"]: (i["status"], i["status_reason"]) for i in items}
    assert st["local"][0] == "pending"
    assert st["voice"] == ("suppressed", "voice muted")                 # tests run muted
    assert st["discord"][0] == "suppressed" and "not configured" in st["discord"][1]
    assert app.alerts.on_fire(rule, ev, "confirmed") == []               # same episode: deduped


def test_stale_missing_alert_expires_when_object_is_back(app):
    o = app.store.create_object("wallet")
    app.monitor.load_objects()
    item = {"payload": {"kind": "object_missing"}, "object_id": o["id"]}
    app.monitor.objects[o["id"]].sm.state = __import__("backend.temporal.state_machine", fromlist=["ObjState"]).ObjState.PRESENT
    assert "visible again" in app.alerts.is_stale(item)
