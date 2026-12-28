from datetime import datetime, timezone

import pytest

from shrewdy import facts as facts_module
from shrewdy.facts import Fact, FactError, FactStore, format_facts
from shrewdy.storage import Database

NOW = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)


def make_store(tmp_path, now=NOW):
    db = Database(tmp_path / "shrewdy.db")
    db.initialize()
    return FactStore(db, clock=lambda: now)


def test_remember_and_list_facts_sorted_and_normalized(tmp_path):
    store = make_store(tmp_path)

    first = store.remember("  Favorite   Color ", " blue   jeans ")
    store.remember("role", "engineer")

    assert first.key == "favorite color"
    assert first.value == "blue jeans"
    assert first.updated_at == NOW
    assert [(fact.key, fact.value) for fact in store.all()] == [
        ("favorite color", "blue jeans"),
        ("role", "engineer"),
    ]


def test_remember_same_key_updates_in_place(tmp_path):
    store = make_store(tmp_path)
    store.remember("favorite color", "blue")
    later = datetime(2026, 12, 26, 9, 30, tzinfo=timezone.utc)
    store._clock = lambda: later

    updated = store.remember("Favorite Color", "green")

    assert updated.value == "green"
    assert updated.updated_at == later
    assert [(fact.key, fact.value) for fact in store.all()] == [
        ("favorite color", "green")
    ]


def test_forget_returns_removed_key_and_missing_returns_none(tmp_path):
    store = make_store(tmp_path)
    store.remember("role", "engineer")

    assert store.forget(" Role ") == "role"
    assert store.forget("role") is None
    assert store.all() == []


@pytest.mark.parametrize("key", ["", "   ", None, 3, "x" * 65, "\n"])
def test_invalid_fact_keys_are_rejected(tmp_path, key):
    store = make_store(tmp_path)

    with pytest.raises(FactError):
        store.remember(key, "value")

    assert store.all() == []


@pytest.mark.parametrize("value", ["", "   ", None, 3, "x" * 301])
def test_invalid_fact_values_are_rejected(tmp_path, value):
    store = make_store(tmp_path)

    with pytest.raises(FactError):
        store.remember("role", value)

    assert store.all() == []


def test_store_full_rejects_new_keys_but_allows_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(facts_module, "MAX_FACT_COUNT", 2)
    store = make_store(tmp_path)
    store.remember("one", "1")
    store.remember("two", "2")

    with pytest.raises(FactError, match="full"):
        store.remember("three", "3")

    updated = store.remember("one", "updated")
    assert updated.value == "updated"
    assert [fact.key for fact in store.all()] == ["one", "two"]


def test_prompt_lines_are_sorted_and_respect_character_limit(tmp_path):
    store = make_store(tmp_path)
    store.remember("zebra", "stripes")
    store.remember("alpha", "one")
    store.remember("middle", "two")

    assert store.prompt_lines() == [
        "alpha: one",
        "middle: two",
        "zebra: stripes",
    ]
    limited = store.prompt_lines(max_chars=len("alpha: one") + 2)
    assert limited == [
        "alpha: one",
        "2 more fact(s) omitted from the prompt because of the size limit.",
    ]


def test_prompt_lines_respect_item_limit(tmp_path):
    store = make_store(tmp_path)
    for index in range(5):
        store.remember(f"k{index}", f"v{index}")

    lines = store.prompt_lines(max_items=2)

    assert lines == [
        "k0: v0",
        "k1: v1",
        "3 more fact(s) omitted from the prompt because of the size limit.",
    ]


def test_format_facts_sorts_fact_objects():
    facts = [
        Fact("z", "last", NOW),
        Fact("a", "first", NOW),
    ]

    assert format_facts(facts) == ["a: first", "z: last"]


def test_facts_persist_across_store_instances(tmp_path):
    store = make_store(tmp_path)
    store.remember("role", "engineer")

    reopened = make_store(tmp_path)

    assert [(fact.key, fact.value) for fact in reopened.all()] == [
        ("role", "engineer")
    ]
