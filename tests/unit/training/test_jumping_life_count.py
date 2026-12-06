"""T-1125: a life count guess that jumps is no life count.

On Boss's PC (6 Dec, T-1124's build) Batman's best life count guess, ram[20], was judged
on the title screen, where it hardly moved. In play it jumps to anything at every step
(0, 208, 3, 46, 14, 199, 109, 1, ...), and each fall was counted as a life lost: 23 in
one go, the way cut for it and the game asked about each. A count of lives falls by
one, or by more only when a game over gives the lives anew (T-1050). Now any other
fall of more than one on a life count the AI guessed itself is no life lost, and none
of that value's falls is, for the rest of the go.
"""

from __future__ import annotations

import logging
from itertools import pairwise

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.services import DiscoveryUpdated
from retro_ai_lab.training.episode import EpisodeSignals
from retro_ai_lab.understanding import Evidence, VariableKind
from retro_ai_lab.understanding.events import EventKind, GameEvent
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab

lab = going_back.lab  # the practice hopper behind the real services (pytest fixture)

GUESS, HEALTH, OTHER = "ram:20", "ram:40", "ram:7"
NAME = "Lives at ram[20]"
SET_ASIDE = "is no count of lives"


def tell(bus: EventBus, *events: GameEvent) -> None:
    bus.publish(DiscoveryUpdated((), (), tuple(events), ()))


def change(value: str, before: int, after: int, *, frame: int = 7) -> GameEvent:
    """A life count or health guess changing, as the detector tells it."""
    kind = EventKind.SETBACK if after < before else EventKind.RECOVERY
    return GameEvent(kind, frame, value, "", before, after)


def reads(bus: EventBus, value: str, *values: int) -> None:
    """The value reads each of ``values`` in turn, one update each."""
    for before, after in pairwise(values):
        tell(bus, change(value, before, after))


@pytest.fixture
def bus() -> EventBus:
    return EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))


def a_go(bus: EventBus, *, guessed: bool = True) -> EpisodeSignals:
    """A go's signals with lives lost counted on a life count and a health guess, of
    which the count is read as a count of lives."""
    made = EpisodeSignals(bus)
    made.watch_setbacks(frozenset({GUESS, HEALTH}))
    made.watch_lives({GUESS: NAME}, guessed=guessed)
    made.start()
    return made


def lost(signals: EpisodeSignals) -> int:
    return signals.take_setbacks()


def said(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if SET_ASIDE in r.getMessage()]


# ------------------------------------------------------------ criterion 1


def test_a_jump_down_is_no_life_lost_nor_any_fall_after_it(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    signals = a_go(bus)
    # What ram[20] did in play: up to anything, down to anything, every step.
    reads(bus, GUESS, 0, 208, 3, 46, 14, 199, 109, 1, 0, 1, 0)
    assert lost(signals) == 0
    assert signals.take_falls() == () and signals.take_guess_falls() == ()
    assert signals.set_aside == (GUESS,)
    assert said(caplog) == [
        "Lives at ram[20] went from 208 to 3 in one step: a count of lives falls by one, "
        "so it is no count of lives. Its falls are not counted as lives lost for the rest "
        "of this go."
    ]


def test_falls_by_one_count_until_then(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 3, 2, 3, 2, 1)
    assert lost(signals) == 3
    assert signals.take_falls() == (GUESS,)
    reads(bus, GUESS, 1, 5, 2, 1, 0)  # up by four (told as a rise), down by three
    assert lost(signals) == 0 and signals.set_aside == (GUESS,)


@pytest.mark.parametrize("fall", [2, 3, 50, 254])
def test_any_fall_of_more_than_one(bus: EventBus, fall: int) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 255, 255 - fall, 255 - fall - 1)
    assert lost(signals) == 0


def test_a_fall_told_twice_in_one_update_is_set_aside_once(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    signals = a_go(bus)
    down = GameEvent(EventKind.DOWN, 7, GUESS, "", 9, 4)
    tell(bus, down, change(GUESS, 9, 4))
    assert lost(signals) == 0 and len(said(caplog)) == 1


def test_the_next_go_counts_afresh(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 9, 4, 3)
    assert lost(signals) == 0
    signals.start()
    assert signals.set_aside == ()
    reads(bus, GUESS, 3, 2, 1)
    assert lost(signals) == 2


def test_a_fall_after_the_go_was_put_back_counts_afresh(bus: EventBus) -> None:
    # The falls of the first frames after a restore were the game catching up (T-1122):
    # what the go read of its life counts is read again from after it.
    signals = a_go(bus)
    reads(bus, GUESS, 9, 4)
    signals.forget_falls()
    assert signals.set_aside == ()
    reads(bus, GUESS, 4, 3)
    assert lost(signals) == 1


# ------------------------------------------------------------ criterion 2


def test_a_game_over_still_counts_as_it_did(bus: EventBus) -> None:
    signals = a_go(bus)
    # The last life going below nought is a life lost, and the new game's lives given
    # anew at what the go began with, downwards from there, is the game over as
    # T-1050 left it (counted as a life lost too): neither sets the count aside.
    reads(bus, GUESS, 2, 1, 0)
    assert lost(signals) == 2
    tell(bus, GameEvent(EventKind.SETBACK, 7, GUESS, "", 0, 255))
    _, restarts = signals.take()
    assert restarts == 1 and lost(signals) == 1
    reads(bus, GUESS, 255, 2)
    _, restarts = signals.take()
    assert restarts == 1 and lost(signals) == 1 and signals.set_aside == ()
    reads(bus, GUESS, 2, 1)
    assert lost(signals) == 1


def test_a_rise_by_more_than_one_sets_nothing_aside(bus: EventBus) -> None:
    # A new game, or the game put back to before lives went: the falls after it count.
    signals = a_go(bus)
    reads(bus, GUESS, 0, 6, 5, 4)
    assert lost(signals) == 2 and signals.set_aside == ()


# ------------------------------------------------------------ criterion 3


def test_health_falls_by_more_than_one(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, HEALTH, 8, 5, 1, 0)
    assert lost(signals) == 3 and signals.set_aside == ()


def test_a_value_a_persons_row_is_on_is_theirs(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    signals = a_go(bus, guessed=False)
    reads(bus, GUESS, 5, 3, 2)
    assert lost(signals) == 2 and said(caplog) == []


def test_a_value_lives_are_not_counted_on_is_left_alone(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, OTHER, 9, 4, 3)
    assert signals.set_aside == ()
    assert signals.take_guess_falls() == (OTHER,)


# ------------------------------------------------------------ criterion 4


def test_a_go_counts_its_guesses_as_guesses_and_a_persons_values_as_theirs(
    lab: Lab,
) -> None:
    lab.teach()
    asked: set[str] = set()
    r = lab.runner(unstick_after=None, watched_setbacks=lambda: frozenset(asked))
    lab.agent.script.extend([lab.move()] * 10)
    r.begin()
    assert r.step()
    signals = r._signals  # type: ignore[attr-defined]
    assert signals._own_lives is True
    coins = lab.knowledge.propose(
        "ram", 9, kind=VariableKind.LIVES, evidence=[Evidence("test", "", 1.0)]
    )
    asked.add(coins.id)
    assert r.step()
    assert signals.watched == frozenset({coins.id}) and signals._own_lives is False
