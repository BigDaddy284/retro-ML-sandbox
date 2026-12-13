"""T-1166: the wake button is not pressed where the game answers as it does at the start.

T-1164 still played a wake press the game listens before and after. On Boss's PC
(13 Dec) that was Bomberman's wake button, A, which lays a bomb: pressed about every
41 steps of play and kept in the way remembered, 462 times in a 30-minute run. In
Blaster Master it was Start opening the weapon menu. Now what the buttons move at a
standstill is compared with what they move where the go began: where it is the same
the game is in play, and nothing is pressed.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.training import episode as module
from retro_ai_lab.training.earned import Still, moves_here, same_answer, still_screen
from retro_ai_lab.training.route import WAKE
from retro_ai_lab.understanding.wakeup import probe_inputs
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import FRAMES, Lab, steps
from tests.unit.training.test_still_screen_asked import (
    CURSOR,
    NOTHING,
    PAUSES,
    PLAYING,
    STILL,
    Asked,
    asked,
    console,
    game_over,
    holding,
    stands,
)
from tests.unit.training.test_wake_press_in_the_way import waking

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
__all__ = ["asked"]  # (the fixture of the questions asked, from T-1164's tests)

LOG = "retro_ai_lab.training.episode"
IN_PLAY = "The game answers as it does in play"
MENU = frozenset({("ram", CURSOR)})


def starts(held: list[list[str]]) -> list[int]:
    """The steps at which Start was held."""
    return [n for n, buttons in enumerate(held) if buttons == ["start"]]


# ------------------------------------------------------------ what the buttons move


def test_the_probe_tells_what_the_buttons_changed(lab: Lab) -> None:
    before = lab.game.snapshot()
    probe = probe_inputs(lab.connection, PLAYING)
    assert probe.matters and probe.driven
    assert all(region == "ram" for region, _ in probe.driven)
    assert moves_here(lab.connection, PLAYING) == probe.driven
    assert lab.game.snapshot() == before


def test_where_the_buttons_change_nothing_it_is_empty(lab: Lab) -> None:
    game_over(lab)
    probe = probe_inputs(lab.connection, PLAYING)
    assert not probe.matters and probe.driven == frozenset()
    assert moves_here(lab.connection, PLAYING) == frozenset()


def test_buttons_that_undo_each_other_are_told_one_by_one(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Up and down, left and right put the cursor back where it was (T-1057).
    box = console(lab, monkeypatch, NOTHING)
    play = moves_here(lab.connection, PLAYING)
    box.menu = True
    assert moves_here(lab.connection, PLAYING) == MENU and not MENU & play


def test_the_answer_tells_what_moves_and_is_the_same_answer_whatever_does(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = console(lab, monkeypatch, NOTHING)
    play = moves_here(lab.connection, PLAYING)
    asked_in_play = still_screen(lab.connection, buttons=PLAYING, frames_per_step=FRAMES)
    assert asked_in_play.moves == play and asked_in_play == Still(True)
    pressed = still_screen(
        lab.connection, buttons=PLAYING, press=("start",), frames_per_step=FRAMES
    )
    assert pressed.moves == play and pressed == Still(True, True)
    box.menu = True
    on_menu = still_screen(
        lab.connection, buttons=PLAYING, press=("start",), frames_per_step=FRAMES
    )
    assert on_menu.moves == MENU and on_menu == Still(True, True) and box.menu
    box.menu = False
    game_over(lab)
    dead = still_screen(lab.connection, buttons=PLAYING, frames_per_step=FRAMES)
    assert dead.moves == frozenset() and dead == Still(False)


# ------------------------------------------------------------ the comparison


def at(*offsets: int) -> frozenset[tuple[str, int]]:
    return frozenset(("ram", offset) for offset in offsets)


@pytest.mark.parametrize(
    ("here", "there", "same"),
    [
        (at(2, 4), at(2, 4), True),
        (at(2, 4), at(2, 4, 7, 8, 9, 23), True),  # all of the smaller
        (at(2, 4, 7, 8, 9, 23), at(2, 4), True),
        (at(2, 5), at(2, 4), True),  # half of the smaller
        (at(2, 5, 6), at(2, 4, 7), False),  # a third
        (at(2, 5, 6, 7), at(2, 4), True),  # half of the smaller, which is the second
        (at(41), at(2, 4), False),
        (at(41), at(41, 2, 4), True),
        (at(), at(2, 4), False),
        (at(2, 4), at(), False),
        (at(), at(), False),
        (frozenset({("ram", 2)}), frozenset({("wram", 2)}), False),  # another memory
    ],
)
def test_the_same_answer_is_half_of_the_smaller_shared(
    here: frozenset[tuple[str, int]], there: frozenset[tuple[str, int]], same: bool
) -> None:
    assert same_answer(here, there) is same


# ------------------------------------------------------------ a go


def test_in_play_the_wake_button_is_not_pressed(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, _ = waking(lab, ask_still=True)
    console(lab, monkeypatch, NOTHING)
    stands(lab, 8, then=10)
    held = holding(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        play = r._start_moves  # type: ignore[attr-defined]
        steps(r, 18)
    assert starts(held) == [] and WAKE not in route.story
    assert r.unsticks == 0 and r.played_on_still >= 1 and play
    # The press was tried, off the record, and the game listens after it too: what
    # keeps it from being played is where the game is.
    assert asked[0][0] == ("start",) and asked[0][2] == Still(True, True)
    assert all(answer.moves == play for _, _, answer in asked)
    said = [m for m in caplog.messages if IN_PLAY in m]
    assert said == [
        f"Nothing the AI sees has changed for {STILL} steps, which used to mean a dead "
        f"screen and a press of start. The AI asked the game first: its buttons change "
        f"{len(play)} values here, {len(play)} of them among the {len(play)} they change "
        f"where the go began. {IN_PLAY}, so nothing is pressed and the go plays on."
    ]
    r.finish()


def test_it_is_said_once_a_go_and_again_in_the_next(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, _, _ = waking(lab, ask_still=True)
    console(lab, monkeypatch, NOTHING)
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(2):
            stands(lab, 4 * STILL)
            r.begin()
            steps(r, 4 * STILL)
            r.finish()
    assert len([m for m in caplog.messages if IN_PLAY in m]) == 2


def test_on_a_menu_the_press_is_played_at_the_same_step_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    pressed = []
    for ask in (False, True):
        r, route, _ = waking(lab, ask_still=ask)
        box = console(lab, monkeypatch, NOTHING)
        stands(lab, 2 * STILL + 2)
        held = holding(lab)
        r.begin()
        box.menu = True
        steps(r, STILL + 1)
        assert not box.menu and route.story[STILL] == WAKE and r.unsticks == 1
        pressed.append(starts(held))
        r.finish()
    assert pressed == [[STILL], [STILL]]
    assert [(answer, answer.moves) for _, _, answer in asked] == [(Still(True, True), MENU)]


def test_after_the_menu_the_game_is_in_play_and_left_alone(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, route, _ = waking(lab, ask_still=True)
    box = console(lab, monkeypatch, NOTHING)
    stands(lab, 4 * STILL)
    held = holding(lab)
    r.begin()
    box.menu = True
    steps(r, 4 * STILL)
    assert starts(held) == [STILL] and route.story.count(WAKE) == 1
    r.finish()


def test_a_pause_is_not_pressed_as_before(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, _, _ = waking(lab, ask_still=True)
    box = console(lab, monkeypatch, PAUSES)
    stands(lab, 3 * STILL)
    held = holding(lab)
    r.begin()
    for _ in range(3 * STILL):
        assert r.step() and not box.paused
    assert starts(held) == []
    r.finish()


def test_a_dead_screen_is_woken_as_before(lab: Lab) -> None:
    r, _, _ = waking(lab, ask_still=True)
    stands(lab, 2 * STILL)
    held = holding(lab)
    r.begin()
    assert r._start_moves  # type: ignore[attr-defined]
    steps(r, 2)
    game_over(lab)
    steps(r, STILL + 2)
    assert len(starts(held)) == 1 and not lab.game.state.game_over
    r.finish()


# ------------------------------------------------------------ nothing to compare with


def test_a_start_that_does_not_listen_gives_nothing_to_compare(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The goes begin on a dead screen: woken, and then in play a press the game
    # listens before and after is played as before.
    r, _, harness = waking(lab, ask_still=True)
    console(lab, monkeypatch, NOTHING)
    game_over(lab)
    harness.checkpoint()
    stands(lab, 8, then=10)
    held = holding(lab)
    r.begin()
    assert r._start_moves == frozenset()  # type: ignore[attr-defined]
    steps(r, 18)
    assert starts(held) == [STILL, 2 * STILL, 3 * STILL]
    r.finish()


def test_a_go_begun_where_the_game_is_compares_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _, _ = waking(lab, ask_still=True)
    console(lab, monkeypatch, NOTHING)
    stands(lab, STILL)
    r.begin()
    assert r._start_moves  # type: ignore[attr-defined]
    steps(r, STILL)
    r.finish()
    # The next go carries on from wherever the game is: the note is not kept.
    stands(lab, 8, then=10)
    held = holding(lab)
    r.begin(restore=False)
    assert r._start_moves == frozenset()  # type: ignore[attr-defined]
    steps(r, 18)
    assert starts(held) == [STILL, 2 * STILL, 3 * STILL]
    r.finish()


def test_only_a_go_that_asks_notes_its_start(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    noted = []
    monkeypatch.setattr(module, "moves_here", lambda *a, **kw: noted.append(a) or frozenset())
    r, _, _ = waking(lab)
    r.begin()
    assert noted == [] and r._start_moves == frozenset()  # type: ignore[attr-defined]
    r.finish()
    # Nor one with no wake button: there is no press to keep from being made.
    r, _, _ = waking(lab, ask_still=True, unstick_buttons=())
    r.begin()
    assert noted == [] and r._start_moves == frozenset()  # type: ignore[attr-defined]
    r.finish()
    r, _, harness = waking(lab, ask_still=True)
    r.begin()
    assert len(noted) == 1
    r.finish()
    # Once for each checkpoint: the next go from the same one does not ask again,
    # and has the same note; a new checkpoint is asked about.
    monkeypatch.setattr(module, "moves_here", lambda *a, **kw: noted.append(a) or MENU)
    r.begin()
    assert len(noted) == 1 and r._start_moves == frozenset()  # type: ignore[attr-defined]
    r.finish()
    harness.checkpoint()
    r.begin()
    assert len(noted) == 2 and r._start_moves == MENU  # type: ignore[attr-defined]
    r.finish()


def test_the_note_leaves_the_game_where_it_was(lab: Lab) -> None:
    after = []
    for ask in (False, True):
        r, _, _ = waking(lab, ask_still=ask)
        r.begin()
        after.append((lab.game.snapshot(), lab.observation.frame, lab.adapter.held))
        r.finish()
    assert after[0] == after[1]


def test_a_dropped_link_while_noting_leaves_the_go_without_a_note(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    def dropped(*args: object, **kw: object) -> frozenset[tuple[str, int]]:
        raise EmulatorError("The emulator stopped responding.")

    monkeypatch.setattr(module, "moves_here", dropped)
    r, _, _ = waking(lab, ask_still=True)
    console(lab, monkeypatch, NOTHING)
    stands(lab, 8)
    held = holding(lab)
    r.begin()
    assert r.running and r._start_moves == frozenset()  # type: ignore[attr-defined]
    steps(r, STILL + 1)
    assert starts(held) == [STILL]  # nothing to compare with: as before
    r.finish()
    # The next go asks again, and with the link back it has its note.
    monkeypatch.setattr(module, "moves_here", lambda *a, **kw: MENU)
    r.begin()
    assert r._start_moves == MENU  # type: ignore[attr-defined]
    r.finish()
