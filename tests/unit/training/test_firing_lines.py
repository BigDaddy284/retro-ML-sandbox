"""T-1214: the firing lines and the aim come from what the game answered about its
buttons (T-1212, T-1213), not from what was seen to fly by.

Which way the player points is read off the stick, as far as the answers bear it out:
in a game that fires the way the stick points, all 8 ways; in one that fires the way
the player faces, left and right turn it and up does not.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.training import service as service_module
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.shooting import FireAnswers, Fired, FiringLines
from retro_ai_lab.training.shots import AIM_FOR
from retro_ai_lab.understanding import Knowledge
from tests.unit.training import test_diagonal_moves as saving
from tests.unit.training.test_fire_answers import a_go, a_known_player
from tests.unit.training.test_firing_seats import held_for, lines
from tests.unit.training.test_vision_what_cost_a_life import a_watch

service_lab = saving.lab  # the training service with its stores (pytest fixture)

E, NE, N, NW, WEST, SW, S, SE = range(8)
B = frozenset({"b"})


def faces_only() -> FiringLines:
    """The game fires the way the player faces: asked with up held it was facing right,
    with down held left."""
    told = FireAnswers()
    for held, way in {
        ("right",): E,
        ("left",): WEST,
        ("up",): E,
        ("down",): WEST,
        ("up", "left"): WEST,
    }.items():
        for _ in range(2):
            told.told(held, {"a": (), "b": (Fired(way, (8, 10), 3.0),)})
    return FiringLines(told)


def test_the_lines_are_the_games_answers() -> None:
    told = FireAnswers()
    own = FiringLines(told)
    assert own.lines == frozenset() and not own.shooting
    for _ in range(2):
        told.told(("right",), {"b": (Fired(E, (6, 4), 4.0),)})
    assert own.lines == {E} and own.shooting  # an answer given later counts at once
    assert not FiringLines().shooting


@pytest.mark.parametrize("way", range(8))
def test_it_aims_the_way_the_stick_points(way: int) -> None:
    own = lines(*range(8))
    own.look(10, B | set(held_for(way)), held_for(way))
    assert own.aim(10) == way


def test_the_aim_is_the_last_press_of_a_button_that_fires() -> None:
    own = faces_only()
    assert own.aim(0) is None
    own.look(10, {"right"}, {"right"})
    assert own.aim(10) is None  # it points right and has fired nothing
    own.look(12, {"right", "a"}, {"right", "a"})
    assert own.aim(12) is None  # a fires nothing
    own.look(14, B, B)  # standing: the way it last pointed
    assert own.aim(14) == E
    own.look(16, {"left"}, {"left"})
    assert own.aim(16) == E  # turned round, not fired yet
    own.look(18, B | {"left"}, B | {"left"})
    assert own.aim(18) == WEST
    assert own.aim(18 + AIM_FOR) == WEST and own.aim(19 + AIM_FOR) is None
    assert own.aim(17) is None  # before the press


def test_a_way_the_shot_does_not_follow_turns_nobody() -> None:
    own = faces_only()
    own.look(10, B | {"left"}, B | {"left"})
    # With up held it was once seen to fire right: it was facing right then.
    own.look(12, B | {"up"}, B | {"up"})
    assert own.aim(12) == WEST
    # Up and left together do turn it: the shot goes left, as the stick does in part.
    own.look(14, B | {"right"}, B | {"right"})
    assert own.aim(14) == E
    own.look(16, B | {"up", "left"}, B | {"up", "left"})
    assert own.aim(16) == WEST


@pytest.mark.parametrize(
    ("held", "sent", "way"),
    [
        (("right",), (NE, E, SE), E),  # a weapon that sprays: the middle of it
        (("left",), (E, WEST), WEST),  # once it had not turned round yet
        (("up", "left"), (N, WEST), None),  # one or the other: not known which
        (("up",), (E, WEST), None),
    ],
)
def test_where_several_ways_were_seen_the_one_the_stick_points_counts(
    held: tuple[str, ...], sent: tuple[int, ...], way: int | None
) -> None:
    told = FireAnswers()
    for _ in range(2):
        told.told(held, {"b": tuple(Fired(d, (6, 4), 4.0) for d in sent)})
    own = FiringLines(told)
    own.look(10, B | set(held), held)
    assert own.aim(10) == way


def test_a_button_seen_to_fire_once_only_fires_nothing_yet() -> None:
    told = FireAnswers()
    for _ in range(2):
        told.told(("right",), {"b": (Fired(E, (6, 4), 4.0),)})
    told.told(("up",), {"a": (Fired(N, (6, 4), 4.0),)})
    own = FiringLines(told)
    own.look(10, {"right", "a"}, {"right", "a"})
    assert own.aim(10) is None


def test_what_the_last_step_held_says_where_it_points() -> None:
    own = lines(E, N, NE)
    # Up in one step and right in the next, fire in the first: it points right now.
    own.look(10, B | {"up", "right"}, {"right"})
    assert own.aim(10) == E


def test_before_it_ever_pointed_anywhere_the_aim_is_not_known() -> None:
    own = lines(E, WEST)
    own.look(10, B, B)
    assert own.aim(10) is None
    own.look(12, B | {"up"}, B | {"up"})  # never asked with up held
    assert own.aim(12) is None


def test_a_go_starts_with_no_aim() -> None:
    own = lines(E)
    own.look(10, B | {"right"}, B | {"right"})
    own.forget_aim()
    assert own.aim(10) is None
    own.look(12, B, B)
    assert own.aim(12) is None  # nor the way it pointed in the go before
    assert own.lines == {E}


def test_the_watch_is_told_what_is_pressed() -> None:
    from tests.unit.training.test_vision import HERO, screen

    watch = a_watch()
    watch.lines = lines(E, N)
    watch.look(
        screen([(40, 100, HERO)]), pressed=B | {"up", "right"}, held=frozenset({"up"}), step=6
    )
    assert watch.lines.aim(6) == N
    # Without the last step's own, all that was held since the last look stands in.
    watch.look(screen([(40, 100, HERO)]), pressed=B | {"right"}, step=8)
    assert watch.lines.aim(8) == E
    # A trial's presses are not the go's.
    other = watch.trial(watch.mark())
    assert other.lines.lines == {E, N} and other.lines.aim(8) == E  # it goes on from here
    other.look(screen([(40, 100, HERO)]), pressed=B | {"up"}, step=8)
    assert other.lines.aim(8) == N and watch.lines.aim(8) == E
    watch.begin_go()
    assert watch.lines.aim(8) is None
    with pytest.raises(ConfigurationError):
        watch.lines = FireAnswers()  # type: ignore[assignment]


def test_the_services_watch_reads_the_games_answers(
    service_lab: saving.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = service_lab
    k = saving.first_connect(lab)
    a_known_player(k, monkeypatch)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t.watch is not None and not t.watch.lines.shooting
    for _ in range(2):
        t.shooting.told(("left",), {"b": (Fired(WEST, (6, 4), 4.0),)})
    assert t.watch.lines.lines == {WEST}
    a_go(t)
    t.stop()
    # Saved with the game, and there from the first step of the next run.
    lab.connection.disconnect()
    lab.connection.connect("fake", seed=3)
    again = lab.discovery.knowledge
    assert again is not None
    monkeypatch.setattr(service_module, "find_player_in_game", lambda *a, **kw: None)
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t.watch is not None and t.watch.lines.lines == {WEST}
    t.stop()


def test_directions_counted_the_old_way_are_not_read() -> None:
    old = Knowledge("game").to_dict()
    assert "firing_lines" not in old
    old["firing_lines"] = {"seen": [9] * 8, "finder": 3}
    assert "firing_lines" not in Knowledge.from_dict(old).to_dict()
