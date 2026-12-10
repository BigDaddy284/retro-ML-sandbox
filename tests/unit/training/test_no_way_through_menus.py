"""T-1137: a way that leads to a dead end on a menu is forgotten.

On Boss's PC (Batman, t1133, 9 Dec) the goes started on the title, where nothing moves
with the AI's buttons, so each go looked for the AI on the screen as it played (T-1124).
Go 2's presses went to the password screen and typed letters for 219 steps; values
that change there paid a little, and the 219 steps became the way. Goes 3 and 4 played
them again, straight back into the password screen, and stood there until the go ended
"stuck". A go that plays the whole way and then stands still, while the AI has still
not seen itself, forgets the way: it leads to a dead end, not to play.

A go that looks for itself and goes on being paid keeps its way as before: on a game
where the AI never sees itself (T-1103, the real game of the bench) that way is what
going back by the life count wins from one go to the next.
"""

from __future__ import annotations

import logging

import pytest

from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab
from tests.unit.training.test_remembered_way import planted, remembering

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

WAY = 10
SAID = "that way leads to a dead end"


def play(
    lab: Lab,
    caplog: pytest.LogCaptureFixture,
    seeker: object,
    then: list[int],
    **kw: object,
) -> tuple[str, tuple[int, ...], list[str]]:
    """A go that begins with a way of ``WAY`` steps walking right and then plays
    ``then``; ``seeker`` is what the go asks whether the AI is on the screen (None:
    nobody asks). Returns how the go ended, the way remembered after it, and what the
    log said of a dead end."""
    r, route, harness = remembering(lab, ways_per_go=0, **kw)
    walk = lab.move("right")
    planted(route, harness, [walk] * WAY)
    lab.agent.script.extend(then)
    r.set_play_seeker(seeker)  # type: ignore[arg-type]
    r.begin()
    assert r.remembered == WAY
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training.episode"):
        while r.step():
            pass
        ended = r.finish().ended_by
    said = [rec.getMessage() for rec in caplog.records if SAID in rec.getMessage()]
    return ended or "", route.moves, said


def never(*_a: object) -> bool:
    return False


# ------------------------------------------------------------ criterion 1


def test_a_way_into_a_dead_end_while_looking_for_itself_is_forgotten(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    stand = lab.move()
    ended, way, said = play(lab, caplog, never, [stand] * 200)
    assert ended == "stuck"
    assert way == ()
    assert said == [
        f"The AI played the {WAY} steps it remembers and the game then stood still, "
        "before it ever saw itself on the screen: that way leads to a dead end (a menu, "
        "most likely), not to play. It forgets the way, and its next go tries afresh "
        "from the start."
    ]


# ------------------------------------------------------------ criterion 2


def test_where_it_sees_itself_from_the_start_a_dead_end_keeps_the_way(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    stand = lab.move()
    ended, way, said = play(lab, caplog, None, [stand] * 200)
    assert ended == "stuck"
    assert way and said == []  # kept (played again it may be cut where it was paid most)


def test_a_go_that_found_itself_on_the_way_keeps_it(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    stand = lab.move()
    looks: list[int] = []

    def found(*_a: object) -> bool:
        looks.append(1)
        return True  # something moved with its buttons at the first look

    ended, way, said = play(lab, caplog, found, [stand] * 200)
    assert looks == [1] and ended == "stuck"
    assert way and said == []  # kept (played again it may be cut where it was paid most)


def test_a_go_that_looks_and_plays_on_keeps_its_way(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    """As on a game where the AI never sees itself (T-1103): no dead end, no forgetting."""
    walk = lab.move("right")
    ended, way, said = play(lab, caplog, never, [walk] * 2_000, max_steps=20)  # over before the gap
    assert ended == "max_steps"
    assert way and said == []
