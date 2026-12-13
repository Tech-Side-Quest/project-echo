"""Monitor logic with SYNTHETIC frames and SYNTHETIC detections (FakeMirage). Tests the pipeline wiring,
evidence fusion and persistence; real recognition is measured separately in docs/EVALUATION_REPORT.md."""
from backend.notifications import personality
from backend.perception.camera import Frame
from backend.perception.mirage import Detection
from backend.rules.schema import Channel, Condition, Rule

from tests.conftest import desk_frame, with_object

BOX = [0.4, 0.5, 0.55, 0.7]


def step(app, img, t, dets=()):
    app.mirage.next = list(dets)
    return app.monitor.process(Frame(int(t * 10), t, img), now=t)


def test_enroll_present_missing_reappear_with_background(app):
    bg = desk_frame()
    scene = with_object(bg, BOX)
    rel = app.monitor._save_image(bg, "background", None, 1.0)
    prof = app.store.save_profile(app.monitor.camera_id, "t", None, bg.shape[1], bg.shape[0], rel)
    app.monitor.apply_profile(prof)
    res = app.monitor.enroll("wallet", scene, BOX, None, None, True, 2.0)
    oid = res["object_id"]
    app.rules.create(Rule(name="w", target_type="object", target_id=oid, target_name="wallet", condition=Condition.object_missing,
                          channels=[Channel.local], cooldown_s=0))
    t = 3.0
    for _ in range(4):
        step(app, scene, t); t += 0.5
    assert app.monitor.object_state(oid) == "PRESENT"
    for _ in range(25):
        r = step(app, bg, t); t += 0.5
    assert app.monitor.object_state(oid) == "CONFIRMED_MISSING"
    ev = app.store.events(kind="object_missing")[0]
    assert ev["details"]["input"] == "LIVE CAMERA" and ev["after_snapshot_id"]
    assert [n["status"] for n in app.store.notifications()] == ["pending"]      # rule fired once, alert stored
    for _ in range(25):
        step(app, bg, t); t += 0.5
    assert len(app.store.notifications()) == 1                                  # no re-alert while still missing
    for _ in range(4):
        step(app, scene, t); t += 0.5
    assert app.monitor.object_state(oid) == "PRESENT"
    assert app.store.events(kind="object_reappeared")


def test_person_over_location_is_occlusion_not_missing(app):
    bg = desk_frame()
    scene = with_object(bg, BOX)
    res = app.monitor.enroll("wallet", scene, BOX, None, None, True, 1.0)
    oid = res["object_id"]
    t = 2.0
    for _ in range(4):
        step(app, scene, t); t += 0.5
    hand = bg.copy()
    hand[150:300, 240:400] = (120, 150, 200)
    person = Detection(0, "hand", 0.8, [0.35, 0.4, 0.65, 0.85])
    for _ in range(40):
        step(app, hand, t, [person]); t += 0.5
    assert app.monitor.object_state(oid) == "OCCLUSION_POSSIBLE"


def test_camera_failure_event_and_no_missing_conclusion(app):
    bg = desk_frame()
    scene = with_object(bg, BOX)
    oid = app.monitor.enroll("wallet", scene, BOX, None, None, True, 1.0)["object_id"]
    for i in range(4):
        step(app, scene, 2 + i * 0.5)

    class Cam:
        frames_read = 10
        source = "test cam"

        def info(self):
            return {"status": "unavailable"}
    app.monitor.camera = Cam()
    app.monitor.camera_status("unavailable", "unplugged")
    assert app.monitor.object_state(oid) == "CAMERA_UNAVAILABLE"
    assert app.store.events(kind="camera_unavailable")
    assert not app.store.events(kind="object_missing")
    app.monitor.camera_status("live", "")
    assert app.store.events(kind="camera_restored")


def test_privacy_mode_stores_no_snapshots(app):
    app.settings.privacy.privacy_mode = True
    bg = desk_frame()
    scene = with_object(bg, BOX)
    oid = app.monitor.enroll("wallet", scene, BOX, None, None, True, 1.0)["object_id"]
    n0 = len(app.store.db.query("SELECT id FROM snapshots"))
    for i in range(30):
        step(app, scene if i < 5 else bg, 2 + i * 0.5)
    assert len(app.store.db.query("SELECT id FROM snapshots")) == n0


# ------------------------------------------------------------------ not-visible notifications (covered or removed)
HAND = Detection(0, "hand", 0.8, [0.35, 0.4, 0.65, 0.85])


def _setup_covered(app, cooldown=0.0, min_absence=0.0):
    bg = desk_frame()
    scene = with_object(bg, BOX)
    rel = app.monitor._save_image(bg, "background", None, 1.0)
    app.monitor.apply_profile(app.store.save_profile(app.monitor.camera_id, "t", None, bg.shape[1], bg.shape[0], rel))
    oid = app.monitor.enroll("wallet", scene, BOX, None, None, True, 2.0)["object_id"]
    app.rules.create(Rule(name="w", target_type="object", target_id=oid, target_name="wallet", condition=Condition.object_missing,
                          channels=[Channel.voice], cooldown_s=cooldown, min_absence_s=min_absence))
    hand = bg.copy()
    hand[150:300, 240:400] = (120, 150, 200)
    return oid, bg, scene, hand


def _alerts(app):
    return [n for n in app.store.notifications() if (n.get("payload") or {}).get("kind") == "object_missing"]


def test_covered_object_is_announced_once_after_the_absence_duration(app):
    oid, bg, scene, hand = _setup_covered(app)
    t = 3.0
    for _ in range(4):
        step(app, scene, t); t += 0.5
    covered_at = t
    while t - covered_at < app.settings.state.confirm_missing_s - 1.0:
        step(app, hand, t, [HAND]); t += 0.5
    assert not _alerts(app)                                                     # not before the configured duration
    for _ in range(30):
        step(app, hand, t, [HAND]); t += 0.5
    assert app.monitor.object_state(oid) == "OCCLUSION_POSSIBLE"                # still recorded as a cover, not a removal
    alerts = _alerts(app)
    assert len(alerts) == 1
    p = alerts[0]["payload"]
    assert p["facts"]["cause"] == "occlusion" and p["facts"]["removal_evidence"] is False
    assert p["spoken"] in personality.object_lines("wallet")["not_visible"]   # a "can't see it" line, never "someone took it"
    ev = app.store.events(kind="object_missing")[0]
    assert ev["details"]["not_visible"] and ev["details"]["cause"] == "occlusion"


def test_covered_then_removed_is_one_alert_and_return_makes_it_eligible_again(app):
    oid, bg, scene, hand = _setup_covered(app)
    t = 3.0
    for _ in range(4):
        step(app, scene, t); t += 0.5
    for _ in range(30):
        step(app, hand, t, [HAND]); t += 0.5
    assert len(_alerts(app)) == 1
    for _ in range(30):                                                         # hand leaves, desk is empty
        step(app, bg, t); t += 0.5
    assert app.monitor.object_state(oid) == "CONFIRMED_MISSING"
    assert len(_alerts(app)) == 1                                               # same incident: no second alert
    evs = app.store.events(kind="object_missing")
    assert len({e["episode"] for e in evs}) == 1 and evs[0]["details"].get("already_reported")
    for _ in range(5):
        step(app, scene, t); t += 0.5
    assert app.monitor.object_state(oid) == "PRESENT"
    for _ in range(30):
        step(app, bg, t); t += 0.5
    assert len(_alerts(app)) == 2                                               # a new incident alerts again


def test_cooldown_still_applies_to_not_visible_alerts(app):
    oid, bg, scene, hand = _setup_covered(app, cooldown=3600)
    t = 3.0
    for _ in range(2):
        for _ in range(4):
            step(app, scene, t); t += 0.5
        for _ in range(30):
            step(app, hand, t, [HAND]); t += 0.5
        for _ in range(5):
            step(app, scene, t); t += 0.5
    assert len({e["episode"] for e in app.store.events(kind="object_missing")}) == 2      # two real incidents ...
    assert len(_alerts(app)) == 1                                               # ... the second inside the cooldown: logged, not sent


def test_rule_absence_duration_waits_and_is_released_while_still_covered(app):
    oid, bg, scene, hand = _setup_covered(app, min_absence=20)
    t = 3.0
    for _ in range(4):
        step(app, scene, t); t += 0.5
    for _ in range(30):
        step(app, hand, t, [HAND]); t += 0.5
        app.rules.tick(t, app.monitor.object_state)
    assert not _alerts(app)                                                     # 15 s covered < 8 s + 20 s
    for _ in range(30):
        step(app, hand, t, [HAND]); t += 0.5
        app.rules.tick(t, app.monitor.object_state)
    assert len(_alerts(app)) == 1


def test_camera_failure_while_covered_raises_no_missing_alert(app):
    oid, bg, scene, hand = _setup_covered(app)
    t = 3.0
    for _ in range(4):
        step(app, scene, t); t += 0.5
    for _ in range(8):
        step(app, hand, t, [HAND]); t += 0.5

    class Cam:
        frames_read = 10
        source = "test cam"

        def info(self):
            return {"status": "unavailable"}
    app.monitor.camera = Cam()
    app.monitor.camera_status("unavailable", "unplugged")
    app.monitor.camera_status("live", "")
    for _ in range(6):                                                          # short cover after the outage: clock restarted
        step(app, hand, t, [HAND]); t += 0.5
    assert not _alerts(app) and not app.store.events(kind="object_missing")
