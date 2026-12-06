"""T-1123: a press that gets a still screen going is part of the way remembered.

On Boss's PC (5 Dec, T-1120's build) every Smash T.V. go said "Way: the story ends after
25 steps: a step that can't be played again (a press to get past a screen that stopped
changing ...)", and every go began with nothing remembered. The press of the wake
button (Start) ended the story, as no move of the learner's. Now the story keeps it as a
wake press, and the way plays it again at the same step.
"""

from __future__ import annotations

import json
import logging

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.services import ButtonsHeld
from retro_ai_lab.services.experiments import ExperimentHarness
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training.route import WAKE, Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_looking_ahead import THING, Near, Played, looking
from tests.unit.training.test_remembered_way import remembering

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
STILL = 5  # steps of nothing changing before the wake button is pressed
ENDED = "can't be played again"


def holding(lab: Lab) -> list[list[str]]:
    """What the AI holds at each step from now on."""
    held: list[list[str]] = []
    lab.bus.subscribe(ButtonsHeld, lambda e: held.append(sorted(e.buttons)))
    return held


def waking(lab: Lab, **kw: object) -> tuple[EpisodeRunner, Route, ExperimentHarness]:
    """A go that remembers its way, and presses Start after ``STILL`` steps of nothing
    changing."""
    kw.setdefault("ways_per_go", 0)
    kw.setdefault("unstick_after", STILL)
    kw.setdefault("unstick_buttons", ("start",))
    return remembering(lab, **kw)


def planted_waking(route: Route, harness: ExperimentHarness, moves: tuple[int, ...]) -> None:
    """As ``planted``, with :data:`WAKE` in ``moves`` kept as a wake press."""
    route.begin((harness.slot, harness.taken))
    for count, move in enumerate(moves, start=1):
        if move == WAKE:
            route.woke(count)
        else:
            route.did(move, count)
    assert route.end() and route.moves == moves


# ------------------------------------------------------------ the route


def test_the_route_keeps_a_wake_press_and_writes_it_down() -> None:
    route = Route()
    route.begin("spot")
    route.did(3, 1.0)
    route.woke(2.0)
    route.did(3, 3.0)
    route.did(0, 4.0)
    assert route.story == (3, WAKE, 3, 0)
    assert route.end() and route.moves == (3, WAKE, 3, 0)
    data = route.to_dict()
    assert json.loads(json.dumps(data)) == data
    # The moves written are the learner's, as ever; the wake press is told apart.
    assert data["moves"] == [3, 0, 3, 0] and data["woke"] == [1]
    again = Route.from_dict(data, "spot")
    assert again.moves == (3, WAKE, 3, 0) and again.to_dict() == data
    assert again.begin("spot") == (3, WAKE, 3, 0)
    # A way with no wake press is written as it always was.
    plain = Route()
    plain.begin("spot")
    plain.did(3, 1.0)
    assert plain.end() and "woke" not in plain.to_dict()
    # The learner's moves are never below nought: a wake press is only ever told so.
    other = Route()
    other.begin("spot")
    for wrong in (WAKE, -2, True, -1.0, "-1"):
        with pytest.raises(ConfigurationError):
            other.did(wrong, 1.0)  # type: ignore[arg-type]
    for woke in ([4], [-1], [1, 1], [True], ["1"], [1.0], 1, None):
        with pytest.raises(ConfigurationError):
            Route.from_dict({**data, "woke": woke}, "spot")
    with pytest.raises(ConfigurationError):
        Route.from_dict({**data, "moves": [3, WAKE, 3, 0]}, "spot")
    with pytest.raises(ConfigurationError):
        other.woke(float("nan"))
    # A step that cannot be played again still ends the story, and a wake press after
    # it is not kept either.
    route.begin("spot")
    route.did(3, 1.0)
    route.did(None, 1.0)
    route.woke(1.0)
    route.did(3, 2.0)
    assert route.story == (3,)


def _lost_on(way: tuple[int, ...], pay: tuple[float, ...], at: int, lead: int) -> Route:
    """A route that remembers ``way``, paid ``pay`` step by step (each step's own), and
    a go that plays it and loses a life on step ``at``."""
    route = Route()
    route.begin("spot")
    total = 0.0
    for move, paid in zip(way, pay, strict=True):
        total += paid
        if move == WAKE:
            route.woke(total)
        else:
            route.did(move, total)
    assert route.end() and route.moves == way[: len(route.moves)]
    route.begin("spot")
    total = 0.0
    for move, paid in zip(way[:at], pay[:at], strict=True):
        total += paid
        if move == WAKE:
            route.woke(total)
        else:
            route.did(move, total)
    return route


W = WAKE


@pytest.mark.parametrize(
    ("way", "pay", "kept"),
    [
        # Two presses, nothing paid since: the way is cut before the first.
        ((3, W, 3, W, 3, 3, 3, 3, 3), (0, 0, 0, 0, 0, 0, 0, 0, 9), 1),
        # Paid after both presses: the cut is where the lead says.
        ((3, W, 3, W, 3, 3, 3, 3, 3), (0, 0, 0, 0, 1, 0, 0, 0, 9), 6),
        # Paid between them: the second press, after it, is not kept.
        ((3, W, 3, W, 3, 3, 3, 3, 3), (0, 0, 1, 0, 0, 0, 0, 0, 9), 3),
        # Paid with the press itself: it got something going, and is kept.
        ((3, W, 3, 3, 3, 3, 3, 3, 3), (0, 1, 0, 0, 0, 0, 0, 0, 9), 6),
        # A fall in pay is no pay: the press after it is not kept.
        ((3, 3, W, 3, 3, 3, 3, 3, 3), (1, -1, 0, 0, 0, 0, 0, 0, 9), 2),
        # No press in what is kept: as ever.
        ((3, 3, 3, 3, 3, 3, 3, W, 3), (0, 0, 0, 0, 0, 0, 0, 0, 9), 6),
        # The press right at the cut is not kept either way.
        ((3, 3, 3, 3, 3, 3, W, 3, 3), (1, 0, 0, 0, 0, 0, 0, 0, 9), 6),
    ],
)
def test_a_way_cut_for_a_life_never_ends_part_way_through_waking(
    way: tuple[int, ...], pay: tuple[float, ...], kept: int
) -> None:
    route = _lost_on(way, pay, at=8, lead=2)
    assert route.failed(2)
    assert route.moves == way[:kept]
    # What it was paid is cut with it, and the way is written down and read back whole.
    assert len(route.to_dict()["paid"]) == kept
    assert Route.from_dict(route.to_dict(), "spot").moves == way[:kept]


# ------------------------------------------------------------ a go


def test_the_story_goes_on_past_a_wake_press(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    r, route, _ = waking(lab)
    still, right = lab.move(), lab.move("right")
    lab.agent.script.extend([still] * 8 + [right] * 10)
    held = holding(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        steps(r, 18)
    pressed = [n for n, buttons in enumerate(held) if buttons == ["start"]]
    assert pressed and pressed[0] == STILL  # the sixth step: after five of nothing
    story = route.story
    assert len(story) == 18
    assert [n for n, move in enumerate(story) if move == WAKE] == pressed
    r.finish()
    assert WAKE in route.moves and route.moves[STILL] == WAKE
    assert len(route.moves) > STILL + 1  # what came after the press is remembered too


def test_the_way_plays_the_wake_press_again(lab: Lab) -> None:
    r, route, _ = waking(lab)
    still, right = lab.move(), lab.move("right")
    lab.agent.script.extend([still] * 8 + [right] * 10)
    r.begin()
    steps(r, 18)
    r.finish()
    way = route.moves
    wakes = [n for n, move in enumerate(way) if move == WAKE]
    assert wakes
    # The next go plays it all again, the learner neither asked nor taught at a press.
    held = holding(lab)
    asked, unsticks = lab.agent.asked, r.unsticks
    lessons = len(lab.agent.learned)
    r.begin()
    assert r.remembered == len(way)
    steps(r, len(way))
    assert lab.agent.asked == asked
    assert route.story == way
    assert [n for n, buttons in enumerate(held) if buttons == ["start"]] == wakes
    assert r.unsticks == unsticks + len(wakes)
    assert all(action >= 0 for _, action, *_ in lab.agent.learned[lessons:])
    r.finish()


def test_with_no_wake_button_now_the_press_holds_nothing(lab: Lab) -> None:
    r, route, harness = waking(lab, unstick_buttons=())
    right = lab.move("right")
    way = (right, right, WAKE, right, right)
    planted_waking(route, harness, way)
    held = holding(lab)
    r.begin()
    steps(r, len(way))
    assert held[2] == [] and held[:2] == held[3:] == [["right"], ["right"]]
    assert route.story == way
    r.finish()


def test_a_step_somebody_else_played_still_ends_the_story(lab: Lab) -> None:
    r, route, _ = waking(lab)
    r.begin()
    steps(r, 3)
    assert r.observe_step(["right"], going_back.FRAMES)
    steps(r, 3)
    assert len(route.story) == 3
    r.finish()


# ------------------------------------------------------------ looking ahead


@pytest.mark.parametrize(
    ("queued", "played"),
    [((4, 4, WAKE, 4), (4, 4)), ((WAKE, 4), None), ((4, WAKE), (4,))],
)
def test_a_look_ahead_plays_only_the_moves_before_a_wake_press(
    lab: Lab,
    monkeypatch: pytest.MonkeyPatch,
    queued: tuple[int, ...],
    played: tuple[int, ...] | None,
) -> None:
    r, _ = looking(lab)
    near = Near(monkeypatch, r.watch)
    seen = Played(monkeypatch)
    r.begin()
    steps(r, 5)
    right = lab.move("right")
    moves = tuple(right if move == 4 else move for move in queued)
    r._forced.extend(moves)  # a way being played, with a wake press in it
    near.now = THING
    r.step()
    if played is None:
        assert seen.moves == []
    else:
        assert seen.moves == [tuple(right for _ in played)]
    r.finish()
