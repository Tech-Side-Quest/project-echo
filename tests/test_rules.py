import pytest
from pydantic import ValidationError

from backend.rules.engine import RuleEngine
from backend.rules.schema import Channel, Condition, Rule, Schedule


def make(store, fired):
    return RuleEngine(store, on_fire=lambda rule, ev, kind: fired.append((rule.id, ev["id"], kind)))


def obj_rule(store, **kw):
    o = store.create_object("wallet")
    return o, Rule(name="w", target_type="object", target_id=o["id"], target_name="wallet", condition=Condition.object_missing, **kw)


def missing_event(store, oid, t, episode="ep-1", first_miss=None):
    return store.add_event(t=t, kind="object_missing", object_id=oid, summary="gone", episode=episode,
                           details={"first_miss": first_miss or t - 8})


def test_schema_rejects_unknown_fields_and_bad_targets():
    with pytest.raises(ValidationError):
        Rule(name="x", target_type="object", target_id="a", condition="object_missing", exec="rm -rf /")
    with pytest.raises(ValidationError):
        Rule(name="x", target_type="system", condition="object_missing")
    with pytest.raises(ValidationError):
        Rule(name="x", target_type="object", target_id="a", condition="object_missing", channels=[])
    with pytest.raises(ValidationError):
        Schedule(start="25:00")


def test_fires_once_per_episode_even_across_engines(store):
    fired = []
    o, r = obj_rule(store, cooldown_s=0)
    make(store, fired).create(r)
    ev = missing_event(store, o["id"], 1000)
    make(store, fired).on_event(ev)
    make(store, fired).on_event(ev)                  # a "restarted" engine: dedupe is persisted
    assert len(fired) == 1
    ev2 = missing_event(store, o["id"], 2000, episode="ep-2")
    make(store, fired).on_event(ev2)
    assert len(fired) == 2


def test_cooldown_and_pause(store):
    fired = []
    o, r = obj_rule(store, cooldown_s=600)
    eng = make(store, fired)
    eng.create(r)
    eng.on_event(missing_event(store, o["id"], 1000, "a"))
    d = eng.on_event(missing_event(store, o["id"], 1100, "b"))
    assert len(fired) == 1 and d[0]["outcome"] == "suppressed" and "cooldown" in d[0]["reason"]
    eng.pause(r.id, 3600, "test")
    assert eng.get(r.id).paused_until


def test_min_absence_waits_and_cancels_if_object_returns(store):
    fired = []
    o, r = obj_rule(store, min_absence_s=60, cooldown_s=0)
    eng = make(store, fired)
    eng.create(r)
    d = eng.on_event(missing_event(store, o["id"], 1000, "a", first_miss=992))
    assert d[0]["outcome"] == "waiting" and not fired
    eng.tick(1100, lambda oid: "PRESENT")
    assert not fired
    eng.on_event(missing_event(store, o["id"], 2000, "b", first_miss=1992))
    eng.tick(2100, lambda oid: "CONFIRMED_MISSING")
    assert len(fired) == 1


def test_low_confidence_alerts_only_when_enabled(store):
    fired = []
    o, r = obj_rule(store, cooldown_s=0)
    eng = make(store, fired)
    eng.create(r)
    cand = store.add_event(t=1, kind="missing_candidate", object_id=o["id"], summary="maybe")
    eng.on_event(cand)
    assert not fired
    eng.update(r.id, "test", immediate_low_confidence=True)
    eng.on_event(store.add_event(t=2, kind="missing_candidate", object_id=o["id"], summary="maybe"))
    assert fired and fired[-1][2] == "low_confidence"


def test_other_objects_do_not_trigger(store):
    fired = []
    o, r = obj_rule(store)
    other = store.create_object("keys")
    eng = make(store, fired)
    eng.create(r)
    eng.on_event(missing_event(store, other["id"], 1000))
    assert not fired


def test_invalid_update_is_rejected(store):
    o, r = obj_rule(store)
    eng = make(store, [])
    eng.create(r)
    with pytest.raises(ValidationError):
        eng.update(r.id, "test", channels=["sms"])
