"""T-1169: a dead screen the wake button does not get going ends the go.

On Boss's PC Bomberman played the same go 26 times running: 599 remembered steps
that lead onto a screen where no button does anything, then 600 more on it with the
wake button pressed every 41 steps until the step limit. A screen that stays dead
press after press is the end of the game for this go. Now the go ends after three
such presses, and what it remembers ends before the screen went dead.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training.episode import DEAD_PRESSES
from retro_ai_lab.training.moments import LEAD
from retro_ai_lab.training.route import WAKE, Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_still_screen_asked import (
    NOTHING,
    STILL,
    Asked,
    Console,
    asked,
    console,
    game_over,
    holding,
)
from tests.unit.training.test_wake_press_in_the_way import planted_waking, waking

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

__all__ = ["asked"]

LOG = "retro_ai_lab.training.episode"
A, B = 1, 2
HERE = ("training", 1)


# ------------------------------------------------------------------ the route


def remembering(steps_paid: int = 10) -> Route:
    route = Route()
    route.begin(HERE)
    for n in range(1, steps_paid + 1):
        route.did(A, float(n))
    assert route.end()
    return route


def test_a_dead_end_cuts_the_story_and_the_way_that_led_there() -> None:
    route = remembering()
    route.begin(HERE)
    for n in range(1, 11):
        route.did(A, float(n))
    route.did(B, 10.0)
    route.did(B, 10.0)
    assert route.dead_end(6) is True  # dead since the seventh step
    assert (route.story, route.moves, route.paid) == ((A,) * 6, (A,) * 6, 6.0)
    assert route.aside == ()  # no trial: nothing is kept aside
    # The story is over: nothing more is added, and a second call does nothing.
    route.did(B, 11.0)
    assert route.story == (A,) * 6 and route.dead_end(3) is False
    assert route.end() is False and route.moves == (A,) * 6 and route.restored == 0


def test_a_dead_end_behind_the_way_leaves_the_way() -> None:
    route = remembering()
    route.begin(HERE)
    for n in range(1, 11):
        route.did(A, float(n))
    for _ in range(8):
        route.did(B, 10.0)
    assert route.dead_end(5) is False
    assert (len(route.story), route.moves) == (13, (A,) * 10)


def test_a_dead_end_on_another_line_of_play_leaves_the_way() -> None:
    route = remembering()
    route.begin(HERE)
    for n in range(1, 9):
        route.did(B, float(n))
    assert route.dead_end(3) is False
    assert (route.story, route.moves) == ((B,) * 5, (A,) * 10)


def cut_for_a_life(route: Route) -> None:
    """A go that plays the ten steps, two more, and loses a life for good there."""
    route.begin(HERE)
    for n in range(1, 11):
        route.did(A, float(n))
    route.did(B, 10.0)
    route.did(B, 10.0)
    assert route.failed(3)
    route.lost(3)
    route.end()
    assert (route.moves, route.aside) == ((A,) * 9, (A,) * 10)


def test_a_way_kept_aside_that_leads_the_same_way_is_dropped() -> None:
    route = remembering()
    cut_for_a_life(route)
    # The trial go plays the nine steps and stands dead from the eighth on.
    route.begin(HERE)
    for n in range(1, 10):
        route.did(A, float(n))
    route.woke(9.0)
    assert route.dead_end(3) is True
    assert (route.moves, route.aside) == ((A,) * 7, ())
    assert route.end() is False
    assert (route.moves, route.restored) == ((A,) * 7, 0)


def test_a_way_kept_aside_that_goes_another_way_is_kept() -> None:
    route = remembering()
    cut_for_a_life(route)
    # The trial go leaves the way at once and stands dead on its own line of play.
    route.begin(HERE)
    for n in range(1, 7):
        route.did(B, float(n))
    assert route.dead_end(2) is False
    assert route.aside == (A,) * 10
    assert route.end() is False
    assert (route.moves, route.restored) == ((A,) * 10, 10)


# ------------------------------------------------------------------ in training


def dead_from(lab: Lab, monkeypatch: pytest.MonkeyPatch, walked: int, **kw: object):  # type: ignore[no-untyped-def]
    """A go whose learner walks right ``walked`` steps, at which the game is put on
    its dead screen, behind a console whose Start does nothing."""
    r, route, harness = waking(lab, **kw)
    console(lab, monkeypatch, NOTHING)
    lab.agent.script.extend([lab.move("right")] * (walked + 200))
    r.begin()
    steps(r, walked)
    game_over(lab)
    return r, route, harness


def test_the_go_ends_after_three_presses_that_wake_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    assert DEAD_PRESSES == 3
    walked = 40
    r, route, _ = dead_from(lab, monkeypatch, walked, ask_still=True)
    held = holding(lab)
    played = 0
    with caplog.at_level(logging.INFO, logger=LOG):
        while r.step():
            played += 1
    # Start after each STILL steps of nothing changing, three times; the fourth
    # time the go ends instead.
    presses = [at for at, buttons in enumerate(held) if buttons == ["start"]]
    assert len(presses) == DEAD_PRESSES and r.unsticks == DEAD_PRESSES
    assert presses[1] - presses[0] == presses[2] - presses[1]
    assert played == presses[-1] + 1 + (presses[1] - presses[0] - 1)
    since = walked + presses[0] - STILL
    said = [rec.getMessage() for rec in caplog.records if "stood dead" in rec.getMessage()]
    assert said == [
        f"The game has stood dead since step {since}: asked, its buttons change nothing, "
        "and 3 presses of start one after another did not get it going. The go ends here, "
        f"and what the AI remembers of it ends {LEAD} steps before the screen went dead, so "
        "that the next go plays on from where the game still played."
    ]
    assert len(route.story) == since - LEAD and WAKE not in route.story
    result = r.finish()
    assert result.ended_by == "stuck"
    assert len(route.moves) <= since - LEAD and WAKE not in route.moves


def test_a_go_that_does_not_ask_presses_on_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _, _ = dead_from(lab, monkeypatch, 40)
    steps(r, 12 * STILL)
    assert r.unsticks > DEAD_PRESSES + 2
    assert r.finish().ended_by == "stopped"


def test_a_press_that_gets_the_game_going_starts_the_count_again(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, _, _ = dead_from(lab, monkeypatch, 40, ask_still=True)
    box = lab.adapter._game
    held = holding(lab)
    # Two presses that wake nothing; then the console's Start is the game's own.
    while r.unsticks < 2:
        assert r.step()
    monkeypatch.setattr(lab.adapter, "_game", box._game)
    while r.unsticks < 3:
        assert r.step()
    steps(r, 3)
    assert not lab.game.state.game_over
    # Dead again, behind the console: three more presses before the go ends.
    console(lab, monkeypatch, NOTHING)
    game_over(lab)
    before = r.unsticks
    while r.step():
        pass
    assert r.unsticks == before + DEAD_PRESSES
    assert held.count(["start"]) == r.unsticks
    assert r.finish().ended_by == "stuck"


def test_wake_presses_replayed_from_the_way_count(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = waking(lab, ask_still=True)
    walk, stand = lab.move("right"), lab.move()
    # A way that walks ten steps and then presses twice on a screen that stays dead.
    way = (walk,) * 10 + (stand,) * STILL + (WAKE,) + (stand,) * STILL + (WAKE,)
    planted_waking(route, harness, way)
    console(lab, monkeypatch, NOTHING)
    lab.agent.script.extend([stand] * 200)
    r.begin()
    steps(r, 10)
    game_over(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        while r.step():
            pass
    # The two of the way and one of its own: three, and the go ends.
    assert r.unsticks == DEAD_PRESSES
    said = [rec.getMessage() for rec in caplog.records if "stood dead" in rec.getMessage()]
    assert len(said) == 1 and "the way it began with: 0 steps of it instead of" in said[0]
    assert route.story == () and route.moves == ()
    assert r.finish().ended_by == "stuck"


def test_the_next_go_counts_its_own_presses(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, _, _ = dead_from(lab, monkeypatch, 40, ask_still=True)
    while r.step():
        pass
    assert r.unsticks == DEAD_PRESSES and r.finish().ended_by == "stuck"
    # The go after walks ten steps and meets the dead screen sooner: three presses again.
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move("right")] * 200)
    r.begin()
    steps(r, 10)
    game_over(lab)
    while r.step():
        pass
    assert r.unsticks == 2 * DEAD_PRESSES  # (the runner's count runs over its goes)
    assert r.finish().ended_by == "stuck"


class DeafToStart(Console):
    """A console on a menu that Start does not leave: the pad moves its cursor."""

    def step(self, pressed=()) -> None:  # type: ignore[no-untyped-def]
        super().step(frozenset(pressed) - {"start"})


def test_a_screen_that_listens_is_pressed_on_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, _, _ = waking(lab, ask_still=True)
    box = DeafToStart(lab.game, NOTHING)
    monkeypatch.setattr(lab.adapter, "_game", box)
    lab.agent.script.extend([lab.move("right")] * 10 + [lab.move()] * 400)
    r.begin()
    steps(r, 10)
    box.menu = True
    steps(r, 12 * STILL)
    # The game listens there (the cursor moves), so each press is played as ever
    # and nothing ends the go.
    assert r.unsticks > DEAD_PRESSES + 2
    assert all(answer.listens for _, _, answer in asked)
    assert r.finish().ended_by == "stopped"
