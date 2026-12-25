"""T-1228: a new game begun inside a go is no fall of the score.

A score that falls more than once in ten rises is not paid as one (T-1157). On the
free console game a press after the last life begins a new game in the same go, and
the score going back to 0 was held against it: found, and never paid.
"""

from __future__ import annotations

from collections.abc import Iterable

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.services import ConnectionService, DiscoveryService
from retro_ai_lab.services.observer import MemoryObserved
from retro_ai_lab.understanding import Encoding, Evidence, Knowledge, VariableKind
from retro_ai_lab.understanding.events import EventDetector
from tests.unit.services import test_found_score_pays_now as found_now
from tests.unit.services.test_a_falling_score_is_not_paid import _detector, _snapshot
from tests.unit.services.test_rewards import RAM, SURE
from tests.unit.understanding.test_score_guess_grows import grow, look, watched

bus = found_now.bus  # the real services on the practice racer (pytest fixtures)
connection = found_now.connection
discovery = found_now.discovery


def play(detector: EventDetector, values: Iterable[int]) -> None:
    for value in values:
        detector.observe(shot(value))


def shot(value: int) -> MemorySnapshot:
    return _snapshot(0, value)


def test_back_to_its_start_once_in_a_go_is_a_new_game() -> None:
    detector, score, _ = _detector()
    play(detector, (0, 20, 40, 60, 0, 0, 20, 40))
    assert detector.falls(score) == 0
    assert detector.rises(score) == (5, 0)


def test_the_start_may_be_the_lowest_an_earlier_go_showed() -> None:
    # A go that begins in the middle of a game: 0 is the score's start all the same.
    detector, score, _ = _detector()
    play(detector, (0, 20, 40))
    detector.reset()  # watched anew, from the middle of a game
    play(detector, (40, 60, 0, 20))
    assert detector.falls(score) == 0
    # Lower than it was ever seen is no start it is known to have.
    detector, score, _ = _detector()
    play(detector, (40, 60, 0))
    assert detector.falls(score) == 1


def test_again_in_the_same_go_counts() -> None:
    detector, score, _ = _detector()
    play(detector, (0, 20, 0, 20))
    assert detector.falls(score) == 0
    play(detector, (0,))
    assert detector.falls(score) == 1
    play(detector, (20, 0, 20, 0))  # a timer's way
    assert detector.falls(score) == 3


def test_each_go_is_allowed_one_and_a_put_back_no_more() -> None:
    detector, score, _ = _detector()
    for _ in range(3):
        play(detector, (0, 20, 0, 20))
        detector.begin_go()
        detector.observe(shot(0), put_back=True)  # the app's doing, and no fall either
    assert detector.falls(score) == 0
    play(detector, (0, 20, 0))
    detector.rebase(shot(20))  # the app put the game back
    play(detector, (0,))
    assert detector.falls(score) == 1
    # Everything forgotten, as at a new session: one again.
    detector.reset()
    play(detector, (0, 20, 0))
    assert detector.falls(score) == 1


def test_learning_more_of_the_value_allows_no_more() -> None:
    # A guess that gains evidence in mid-go is watched anew: the go is the same.
    detector, score, _ = _detector()
    play(detector, (0, 20, 0))
    detector._knowledge.support(score, Evidence("played", "It moved while the AI played."))
    play(detector, (0, 20, 0))
    assert detector.falls(score) == 1


def test_a_put_back_is_no_fall_wherever_it_lands_and_uses_nothing_up() -> None:
    detector, score, _ = _detector()
    play(detector, (0, 20, 40))
    detector.observe(shot(20), put_back=True)
    detector.observe(shot(0), put_back=True)
    play(detector, (20, 0))
    assert detector.falls(score) == 0
    play(detector, (20, 0))
    assert detector.falls(score) == 1


def test_the_start_of_a_go_reaches_the_detector(
    connection: ConnectionService, discovery: DiscoveryService, bus: EventBus
) -> None:
    discovery.begin_go()  # with no game known yet: no harm
    connection.connect("fake", seed=3)
    k = Knowledge("game")
    score = k.propose(
        RAM, 4, encoding=Encoding.U16LE, kind=VariableKind.SCORE, name="Score", evidence=SURE
    )
    discovery._adopt(k)

    def played(values: Iterable[int]) -> None:
        for value in values:
            bus.publish(MemoryObserved(shot(value), None))

    for _ in range(3):
        discovery.begin_go()
        played((0, 20, 0, 0))
    assert discovery.score_falls(score.id) == 0
    played((20, 0))
    assert discovery.score_falls(score.id) == 1


def test_a_fall_to_anywhere_else_counts_and_uses_nothing_up() -> None:
    detector, score, _ = _detector()
    play(detector, (0, 40, 20))
    assert detector.falls(score) == 1
    play(detector, (0,))  # the new game
    assert detector.falls(score) == 1
    play(detector, (40, 20))
    assert detector.falls(score) == 2


def test_a_score_that_grows_a_byte_is_allowed_no_more() -> None:
    k, detector, score, _ = watched()
    for frame, value in enumerate((0, 20, 0, 20)):
        detector.observe(look(frame, value, 1))
    grow(k, score)  # the same number, now read with the byte above it
    for frame, value in enumerate((40, 60, 0), 4):
        detector.observe(look(frame, value, 1))
    assert detector.falls(score) == 1
