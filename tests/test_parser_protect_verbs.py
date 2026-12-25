"""EP.006: 'protect' / 'guard' are watch verbs (and their negations stop watching). Grammar, not phrases:
the checks below vary tense, word order and the object, and include near-misses that must not act."""
from backend.agent.parser import CommandParser


def P():
    return CommandParser([("spongebob", ["sponge bob"]), ("wallet", [])])


def test_protect_and_guard_create_watch_rules():
    for t in ["echo keep protecting spongebob", "echo protect my wallet", "please guard the wallet",
              "echo, keep guarding spongebob", "protect spongebob for me"]:
        r = P().parse(t)
        assert r.ok and r.tool == "create_watch_rule", (t, r)


def test_negated_protect_and_monitor_delete_watch_rules():
    for t in ["echo stop monitoring spongebob", "echo stop protecting spongebob", "don't guard my wallet anymore",
              "echo no longer protect the wallet"]:
        r = P().parse(t)
        assert r.ok and r.tool == "delete_watch_rule", (t, r)


def test_unknown_objects_still_never_act():
    for t in ["echo protect my laptop", "echo stop protecting the dog"]:
        assert not P().parse(t).ok
