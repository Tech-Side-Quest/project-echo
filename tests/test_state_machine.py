from backend.config import StateSettings
from backend.temporal.state_machine import Evidence, ObjectStateMachine, ObjState

BOX = [0.4, 0.5, 0.5, 0.6]


def run(sm, seq, t0=0.0, dt=0.5):
    out, t = [], t0
    for status, kw in seq:
        out += sm.step(Evidence(t=t, status=status, **kw))
        t += dt
    return out, t


def found(box=BOX, **kw):
    return ("found", {"box": box, **kw})


def absent(**kw):
    return ("absent", kw)


def establish():
    sm = ObjectStateMachine("obj-1", StateSettings())
    run(sm, [found()] * 3)
    assert sm.state == ObjState.PRESENT
    return sm


def test_presence_needs_three_consecutive_hits():
    sm = ObjectStateMachine("obj-1", StateSettings())
    sm.step(Evidence(t=0, status="found", box=BOX))
    sm.step(Evidence(t=1, status="found", box=BOX))
    assert sm.state == ObjState.ENROLLED
    trs = sm.step(Evidence(t=2, status="found", box=BOX))
    assert sm.state == ObjState.PRESENT and trs[0].event_kind == "object_established"


def test_single_missed_detection_is_not_a_disappearance():
    sm = establish()
    run(sm, [absent(), found(), absent(), found()], t0=10)
    assert sm.state == ObjState.PRESENT


def test_missing_requires_misses_and_time():
    sm = establish()
    trs, _ = run(sm, [absent()] * 3, t0=10, dt=0.3)
    assert sm.state == ObjState.MISSING_CANDIDATE
    run(sm, [absent()] * 10, t0=11, dt=0.3)          # many misses but < 8 s since the first miss
    assert sm.state == ObjState.MISSING_CANDIDATE
    trs, _ = run(sm, [absent()], t0=18.5)
    assert sm.state == ObjState.CONFIRMED_MISSING
    assert trs[-1].event_kind == "object_missing" and trs[-1].episode


def test_candidate_cleared_when_seen_again():
    sm = establish()
    run(sm, [absent()] * 3, t0=10)
    trs, _ = run(sm, [found(), found()], t0=12)
    assert sm.state == ObjState.PRESENT
    assert trs[-1].event_kind == "missing_candidate_cleared"


def test_degraded_quality_absence_is_not_trusted():
    sm = establish()
    run(sm, [("absent", {"quality": "dark"})] * 30, t0=10)
    assert sm.state == ObjState.PRESENT


def occluded(**kw):
    return ("occluded", kw)


def missing_events(trs):
    return [x for x in trs if x.event_kind == "object_missing"]


def test_covered_object_is_reported_not_visible_after_the_absence_duration():
    sm = establish()
    trs, t = run(sm, [occluded()] * 15, t0=10, dt=0.5)            # 7 s covered: shorter than confirm_missing_s (8 s)
    assert sm.state == ObjState.OCCLUSION_POSSIBLE and not missing_events(trs)
    trs, _ = run(sm, [occluded()] * 3, t0=t, dt=0.5)
    ev = missing_events(trs)
    assert len(ev) == 1 and ev[0].details["cause"] == "occlusion" and ev[0].details["removal_evidence"] is False
    assert sm.state == ObjState.OCCLUSION_POSSIBLE                # the internal distinction is kept
    trs, _ = run(sm, [occluded()] * 30, t0=t + 2, dt=0.5)
    assert not missing_events(trs)                                # reported once per incident


def test_covered_then_gone_is_one_incident_one_episode():
    sm = establish()
    trs, t = run(sm, [occluded()] * 20, t0=10, dt=0.5)
    ep = missing_events(trs)[0].episode
    trs, _ = run(sm, [absent(method="background")] * 30, t0=t, dt=0.5)
    assert sm.state == ObjState.CONFIRMED_MISSING
    conf = missing_events(trs)
    assert len(conf) == 1 and conf[0].episode == ep and conf[0].details["already_reported"] is True   # rule engine dedupes


def test_covered_then_removed_counts_from_the_first_unseen_observation():
    sm = establish()
    _, t = run(sm, [occluded()] * 6, t0=10, dt=0.5)               # 3 s covered (not reported)
    trs, _ = run(sm, [absent()] * 12, t0=t, dt=0.5)               # then empty: confirmed at 8 s after the FIRST unseen obs
    conf = missing_events(trs)
    assert len(conf) == 1 and conf[0].t - 10 >= 8 and conf[0].t - 10 < 9
    assert conf[0].details["cause"] == "no match" and conf[0].details["removal_evidence"] is False


def test_removal_evidence_only_when_the_empty_desk_is_seen():
    sm = establish()
    trs, _ = run(sm, [absent(method="background")] * 20, t0=10, dt=0.5)
    assert missing_events(trs)[0].details["removal_evidence"] is True


def test_reported_cover_ends_with_reappearance_then_a_new_incident_gets_a_new_episode():
    sm = establish()
    trs, t = run(sm, [occluded()] * 20, t0=10, dt=0.5)
    ep1 = missing_events(trs)[0].episode
    trs, t = run(sm, [found()] * 3, t0=t, dt=0.5)
    assert [x.event_kind for x in trs][0] == "object_reappeared" and trs[0].episode == ep1 and sm.state == ObjState.PRESENT
    assert sm.episode is None
    trs, _ = run(sm, [occluded()] * 20, t0=t + 5, dt=0.5)
    ep2 = missing_events(trs)[0].episode
    assert ep2 and ep2 != ep1


def test_short_cover_is_not_reported_and_clears_quietly():
    sm = establish()
    _, t = run(sm, [occluded()] * 6, t0=10, dt=0.5)
    trs, _ = run(sm, [found()] * 2, t0=t, dt=0.5)
    assert sm.state == ObjState.PRESENT and not [x for x in trs if x.event_kind in ("object_missing", "object_reappeared")]


def test_cover_in_the_dark_or_after_camera_move_does_not_count():
    sm = establish()
    trs, _ = run(sm, [occluded(quality="dark")] * 40, t0=10, dt=0.5)
    assert not missing_events(trs)


def test_camera_outage_during_a_cover_restarts_the_clock_and_reports_nothing():
    sm = establish()
    _, t = run(sm, [occluded()] * 14, t0=10, dt=0.5)              # 7 s covered
    sm.step(Evidence(t=t, camera_ok=False))
    assert sm.state == ObjState.CAMERA_UNAVAILABLE
    trs, t2 = run(sm, [occluded()] * 4, t0=t + 60, dt=0.5)         # back: clock restarted, 2 s is not enough
    assert not missing_events(trs)


def test_camera_switch_requires_reacquiring_before_any_absence():
    sm = establish()
    tr = sm.reacquire(20, "camera switched")
    assert sm.state == ObjState.ENROLLED and sm.anchor_box is None and tr.event_kind is None
    trs, t = run(sm, [absent()] * 40 + [occluded()] * 40, t0=21, dt=0.5)
    assert sm.state == ObjState.ENROLLED and not missing_events(trs)
    run(sm, [found([0.1, 0.1, 0.2, 0.2])] * 3, t0=t)
    assert sm.state == ObjState.PRESENT and sm.anchor_box == [0.1, 0.1, 0.2, 0.2]


def test_a_stray_miss_does_not_shorten_a_later_absence():
    sm = establish()
    run(sm, [absent()], t0=10)
    run(sm, [found()] * 3, t0=11)
    trs, _ = run(sm, [absent()] * 10, t0=100, dt=0.5)             # 4.5 s of absence only
    assert sm.state == ObjState.MISSING_CANDIDATE and not missing_events(trs)


def test_prolonged_cover_is_still_logged_once():
    sm = establish()
    trs, _ = run(sm, [occluded()] * 300, t0=10, dt=0.5)
    assert sum(x.event_kind == "occlusion_prolonged" for x in trs) == 1


def test_reappearance_keeps_the_episode_and_needs_three_hits():
    sm = establish()
    run(sm, [absent()] * 20, t0=10)
    assert sm.state == ObjState.CONFIRMED_MISSING
    ep = sm.episode
    trs, _ = run(sm, [found([0.1, 0.1, 0.2, 0.2])] * 2, t0=40)
    assert sm.state == ObjState.CONFIRMED_MISSING
    trs, _ = run(sm, [found([0.1, 0.1, 0.2, 0.2])], t0=41)
    kinds = [t.event_kind for t in trs]
    assert "object_reappeared" in kinds and trs[0].episode == ep and sm.state == ObjState.PRESENT


def test_move_needs_two_consistent_observations():
    sm = establish()
    far = [0.8, 0.1, 0.9, 0.2]
    assert not sm.step(Evidence(t=10, status="found", box=far))
    trs = sm.step(Evidence(t=11, status="found", box=far))
    assert [t.to_state for t in trs] == [ObjState.MOVED, ObjState.PRESENT]
    assert trs[0].details["from_box"] == BOX


def test_weak_or_overlapping_matches_are_not_moves():
    # regression from a live run: a tall bottle boxed as "lower part" / "upper part", and a weak match on another
    # object, produced MOVED events every few seconds while the bottle never moved (boxes copied from that run)
    lower, upper = [0.271, 0.704, 0.312, 0.854], [0.268, 0.592, 0.305, 0.769]
    sm = ObjectStateMachine("bottle", StateSettings())
    run(sm, [("found", {"box": lower, "score": 0.9})] * 3)
    assert sm.state == ObjState.PRESENT
    for k in range(4):                                       # same bottle, re-boxed: centres 0.099 apart, boxes overlap
        assert not sm.step(Evidence(t=10 + k, status="found", box=upper, score=0.97))
    far = [0.8, 0.1, 0.9, 0.2]
    for k in range(4):                                       # weak matches elsewhere: possibly a different object
        assert not sm.step(Evidence(t=20 + k, status="found", box=far, score=0.59))
    assert sm.state == ObjState.PRESENT and sm.anchor_box == lower
    trs = sm.step(Evidence(t=30, status="found", box=far, score=0.9)) + sm.step(Evidence(t=31, status="found", box=far, score=0.9))
    assert [t.to_state for t in trs] == [ObjState.MOVED, ObjState.PRESENT]     # a strong, separate match still moves


def test_camera_failure_draws_no_conclusion():
    sm = establish()
    sm.step(Evidence(t=10, camera_ok=False))
    assert sm.state == ObjState.CAMERA_UNAVAILABLE
    for i in range(50):
        sm.step(Evidence(t=11 + i, camera_ok=False))
    assert sm.state == ObjState.CAMERA_UNAVAILABLE         # never CONFIRMED_MISSING without observations
    sm.step(Evidence(t=70, status="found", box=BOX))
    assert sm.state == ObjState.UNKNOWN                     # revalidate after the outage


def test_restart_restores_conservatively():
    s = StateSettings()
    m, tr = ObjectStateMachine.restore("o", s, "PRESENT", 1.0, BOX, None, 1.0, None, 100.0)
    assert m.state == ObjState.UNKNOWN and tr is not None
    m, tr = ObjectStateMachine.restore("o", s, "CONFIRMED_MISSING", 1.0, BOX, None, 1.0, "ep-1", 100.0)
    assert m.state == ObjState.CONFIRMED_MISSING and tr is None and m.episode == "ep-1"
