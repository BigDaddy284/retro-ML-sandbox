"""T-1236: whether holding a button does more is not asked of one that shows nothing."""

from __future__ import annotations

import pytest

from retro_ai_lab.training import episode
from retro_ai_lab.training.episode import HELD_AT, NOW_SLOT
from retro_ai_lab.training.held import Held, Holding
from retro_ai_lab.training.idle import Idle, Shown
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_held_asked as held_asked
from tests.unit.training.test_going_back import Lab

lab = going_back.lab  # the practice game behind the real services (pytest fixture)


def test_a_button_is_quiet_until_it_shows() -> None:
    idle = Idle()
    assert idle.quiet == frozenset()
    idle.told(None)  # a moment that told nothing
    assert idle.quiet == frozenset()
    idle.told(Shown(b"1", {"a": True, "b": False}))
    assert idle.quiet == {"b"} and idle.idle == frozenset()
    idle.told(Shown(b"2", {"b": True}))
    idle.told(Shown(b"3", {"a": False, "b": False}))
    assert idle.quiet == frozenset()


def asked_about(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, idle: Idle | None, said: Shown | None
) -> list[object]:
    """The buttons a go asks about holding, where the question before it says ``said``."""
    order: list[str] = []

    def shows(*args: object, **kw: object) -> Shown | None:
        order.append("shows")
        return said

    def held(connection: object, slot: str, button: str, *args: object, **kw: object) -> Held:
        order.append(button)
        return Held.NOTHING

    monkeypatch.setattr(episode, "shows", shows)
    monkeypatch.setattr(episode, "held", held)
    holding = Holding()
    lab.saved.clear()
    held_asked.play(held_asked.go(lab, holding, idle=idle), lab, HELD_AT + 1)
    if idle is not None:
        assert order.pop(0) == "shows"  # first of all
    assert all(holding.counts(b) == (0, 0, 1) for b in order)
    return list(order)


def test_only_a_button_seen_to_show_is_asked_about(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    idle = Idle()
    assert asked_about(lab, monkeypatch, idle, Shown(b"1", {"a": True, "b": False})) == ["a"]
    # Nothing is left to ask about: one save, for the question before.
    assert asked_about(lab, monkeypatch, Idle(), Shown(b"1", {"a": False, "b": False})) == []
    assert lab.saved.count(NOW_SLOT) == 1
    # It shows something in a later go, and is asked about from then on.
    assert asked_about(lab, monkeypatch, idle, Shown(b"2", {"b": True})) == ["a", "b"]


def test_what_nothing_is_known_of_is_asked_about_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert asked_about(lab, monkeypatch, None, None) == ["a", "b"]
    assert asked_about(lab, monkeypatch, Idle(), None) == ["a", "b"]
    # One the question ran out of time for.
    assert asked_about(lab, monkeypatch, Idle(), Shown(b"1", {"a": False})) == ["b"]
