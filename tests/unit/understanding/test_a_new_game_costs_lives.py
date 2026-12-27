"""T-1271: a score that starts again with no life lost has fallen.

A score may go back to its start once in a go, which is a new game (T-1228), and a go
of practice ends when it does (T-1266). On the free shooter the counters of the
explosions, taken for the score, dropped to nothing every 70 steps with every life
left: each go was allowed its one, so none was ever held against them.
"""

from __future__ import annotations

from collections.abc import Iterable

from retro_ai_lab.understanding import VariableKind
from retro_ai_lab.understanding.events import EventDetector
from tests.unit.services.test_a_falling_score_is_not_paid import _detector, _snapshot
from tests.unit.services.test_rewards import RAM, SURE
from tests.unit.understanding.test_score_guess_grows import grow, look, watched


def play(detector: EventDetector, looks: Iterable[tuple[int, int]]) -> None:
    for score, lives in looks:
        detector.observe(_snapshot(0, score, lives))


def after_a_death() -> tuple[EventDetector, str, str]:
    """A detector that has seen the count of lives fall, at the start of the next go."""
    detector, score, lives = _detector()
    play(detector, ((0, 3), (20, 3), (20, 2)))
    detector.begin_go()
    detector.observe(_snapshot(0, 0, 3), put_back=True)
    return detector, score, lives


def test_with_no_life_lost_it_is_a_fall_every_go() -> None:
    detector, score, _ = after_a_death()
    for go in range(1, 4):
        play(detector, ((20, 3), (40, 3), (0, 3)))
        assert detector.falls(score) == go
        detector.begin_go()


def test_with_a_life_lost_in_the_go_it_is_a_new_game() -> None:
    detector, score, _ = after_a_death()
    play(detector, ((20, 3), (20, 2), (40, 2), (0, 3)))
    assert detector.falls(score) == 0
    play(detector, ((20, 3), (0, 3)))  # and that is the one the go is allowed
    assert detector.falls(score) == 1


def test_lives_that_move_in_the_same_look_or_later_take_it_back() -> None:
    for looks in (((0, 2),), ((0, 1), (0, 1), (0, 3)), ((0, 1), (20, 1), (20, 0))):
        detector, score, _ = after_a_death()
        detector.observe(_snapshot(0, 0, 1), put_back=True)  # a go begun on the last life
        play(detector, ((20, 1), (40, 1), *looks))
        assert detector.falls(score) == 0
    play(detector, ((20, 1),))  # taken back once, however often lives move
    assert detector.falls(score) == 0


def test_what_is_taken_back_is_this_go_s() -> None:
    detector, score, _ = after_a_death()
    play(detector, ((20, 3), (0, 3)))
    detector.begin_go()
    play(detector, ((20, 3), (20, 2)))
    assert detector.falls(score) == 1
    detector.begin_go()  # a life lost in that go excuses nothing in this one
    play(detector, ((0, 2),))
    assert detector.falls(score) == 2


def test_a_second_fall_in_the_go_is_never_taken_back() -> None:
    detector, score, _ = after_a_death()
    play(detector, ((20, 3), (0, 3), (20, 3), (0, 3), (0, 2)))
    assert detector.falls(score) == 1


def test_lives_the_app_put_back_are_no_lives_lost() -> None:
    detector, score, _ = after_a_death()
    play(detector, ((20, 3),))
    detector.observe(_snapshot(0, 20, 2), put_back=True)
    play(detector, ((0, 2),))
    assert detector.falls(score) == 1


def test_a_count_that_never_fell_says_nothing() -> None:
    detector, score, _ = _detector()
    for _ in range(3):
        play(detector, ((0, 3), (20, 3), (0, 3)))
        detector.begin_go()
    assert detector.falls(score) == 0
    play(detector, ((0, 3), (0, 4)))  # one given is not one lost
    detector.begin_go()
    play(detector, ((20, 4), (0, 4)))
    assert detector.falls(score) == 0


def test_a_count_the_app_no_longer_takes_for_lives_says_nothing() -> None:
    detector, score, lives = after_a_death()
    detector._knowledge.reject(lives)
    play(detector, ((0, 3), (20, 3), (0, 3)))
    assert detector.falls(score) == 0


def test_another_count_that_never_fell_does_not_hide_one_that_did() -> None:
    detector, score, _ = after_a_death()
    detector._knowledge.propose(RAM, 9, kind=VariableKind.LIVES, name="Other", evidence=SURE)
    play(detector, ((0, 3), (20, 3), (0, 3)))
    assert detector.falls(score) == 1


def test_a_score_dropped_before_the_life_is_lost_is_no_trouble() -> None:
    detector, score, _ = after_a_death()
    play(detector, ((20, 3), (0, 3)))
    detector._knowledge.remove(score)
    play(detector, ((0, 2),))
    assert detector.falls(score) == 0


def test_a_score_that_grows_a_byte_in_between_is_taken_back_too() -> None:
    k, detector, score, level = watched()
    k.remove(level)
    k.propose(RAM, 8, kind=VariableKind.LIVES, name="Lives", evidence=SURE)
    for value, lives in ((0, 3), (20, 3), (20, 2)):
        detector.observe(look(0, value, lives))
    detector.begin_go()
    for value in (40, 0):
        detector.observe(look(0, value, 2))
    assert detector.falls(score) == 1
    grow(k, score)  # the same number, now read with the byte above it
    for lives in (2, 1):
        detector.observe(look(0, 0, lives))
    assert detector.falls(score) == 0
