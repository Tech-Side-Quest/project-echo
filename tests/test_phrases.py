"""The randomized Hinglish alert lines (spoken by the Hinglish personalities)."""
import random

import pytest

from backend.notifications import personality as P

TAKEN_WORDS = ("ले गया", "ले गई", "उठा ली", "उठाया", "उठाई", "कोई")


def lines(kind, facts, n=200, seed=0):
    rng = random.Random(seed)
    return [P.spoken_line(kind, facts, rng=rng) for _ in range(n)]


@pytest.mark.parametrize("name,word", [("wallet", "वॉलेट"), ("Coke", "कोक"), ("notebook", "नोटबुक"),
                                       ("blue pen", "पेन"), ("phone", "फोन")])
def test_known_objects_use_their_own_lines(name, word):
    out = set(lines("object_missing", {"name": name, "cause": "no match"}))
    assert len(out) >= 3                                         # actually random
    assert all(word in x for x in out)
    assert all(word in x or "मिल गया" in x for x in lines("object_reappeared", {"name": name}, 50))


def test_user_lines_are_in_the_library():
    allw = [x for _, t in P.OBJECT_LINES for g in t.values() for x in g] + [x for g in P.GENERIC_LINES.values() for x in g]
    for must in ("भाई, वॉलेट नहीं दिख रहा। मेरे पे मत डालना।", "भाई, कोक नहीं दिख रही। मैंने तो नहीं पी।",
                 "भाई, नोटबुक गई। पढ़ाई का क्या होगा?", "भाई, ब्लू पेन नहीं दिख रहा। फिर से।", "भाई, फोन ढूँढ ले। मज़ाक नहीं कर रहा।",
                 "भाई, मिल गया। Case closed.", "भाई, investigation खत्म।"):
        assert must in allw, must


def test_never_the_same_line_twice_in_a_row_for_an_object():
    for name in ("wallet", "coke", "stapler"):
        seq = lines("object_missing", {"name": name, "cause": "no match"}, 300, seed=7)
        assert all(a != b for a, b in zip(seq, seq[1:])), name
        back = lines("object_reappeared", {"name": name}, 100, seed=3)
        assert all(a != b for a, b in zip(back, back[1:]))


def test_covered_object_only_gets_not_visible_lines():
    for name in ("wallet", "coke", "notebook", "blue pen", "phone", "stapler", "bottle"):
        f = {"name": name, "cause": "occlusion", "removal_evidence": False}
        covered = set(lines("object_missing", f))
        nv = set((P.object_lines(name) or {}).get("not_visible") or [])
        if nv:
            assert covered <= nv, name
        assert not any(w in x for x in covered for w in TAKEN_WORDS), name
        assert not any("गायब" in x for x in covered), name      # "gone" claims need more than a covered spot


def test_someone_took_it_lines_need_visual_removal_evidence():
    for name in ("wallet", "coke", "stapler"):
        no_ev = set(lines("object_missing", {"name": name, "cause": "no match", "removal_evidence": False}, 400))
        assert not any(w in x for x in no_ev for w in ("ले गया", "उठा ली", "उठाया", "उठाई")), name
        ev = set(lines("object_missing", {"name": name, "cause": "location empty", "removal_evidence": True}, 400))
        assert any(w in x for x in ev for w in ("ले गया", "उठा ली", "उठाया", "उठाई")), name


def test_generic_lines_agree_in_gender_and_have_no_holes():
    fem = set(lines("object_missing", {"name": "bottle", "cause": "no match"}, 300))
    masc = set(lines("object_missing", {"name": "stapler", "cause": "no match"}, 300))
    assert all("{" not in x and "None" not in x for x in fem | masc)
    assert all("bottle" in x for x in fem) and all("stapler" in x for x in masc)
    assert any("तेरी bottle" in x or "अपनी bottle" in x for x in fem) and not any("तेरा bottle" in x or "अपना bottle" in x for x in fem)
    assert any("तेरा stapler" in x or "अपना stapler" in x for x in masc)
    assert not any("दिख रहा" in x for x in fem if "bottle नहीं दिख" in x)


def test_no_line_names_or_blames_a_person():
    bad = ("stole", "chor", "चोर", "चुराया", "thief", "किसने")
    for name in ("wallet", "coke", "stapler"):
        for f in ({"cause": "location empty", "removal_evidence": True}, {"cause": "occlusion"}):
            for x in lines("object_missing", {"name": name, **f}, 200):
                assert not any(b in x.lower() for b in bad), x


def test_hinglish_personality_speaks_the_random_lines():
    f = {"name": "wallet", "cause": "no match", "last_seen": "20:35:00"}
    msg = P.render("object_missing", "hinglish", f, seed="1")
    assert "वॉलेट" in msg["spoken"] and "20:35:00" in msg["facts_text"]
    assert P.render("object_missing", "professional", f, seed="1")["spoken"] == P.render("object_missing", "professional", f, seed="1")["text"]


def test_word_match_does_not_misfire():
    assert P.object_lines("open notebook") and P.object_lines("Blue Pen")["not_visible"][0].startswith("भाई, ब्लू")
    assert P.object_lines("penguin plush") is None and P.object_lines("phone stand") is None
    assert P.object_lines("coke can") and P.object_lines("my phone") and P.object_lines("leather wallet")
