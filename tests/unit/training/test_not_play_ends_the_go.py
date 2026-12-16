"""T-1170: a standstill on a screen that is not play ends the go.

On Boss's PC Bomberman played ten goes running that were the same: all lives gone by
step 300, the title screen by step 539, and 700 more steps on the title, where Start
and Select move a cursor. Asked, the game "listens", so the go was "not stuck" and
played on to the step limit. Now what the buttons move at such a standstill is held
against what they move where the go began, and a screen that is not play, three
times asked running, ends the go, with what it remembers ended before that screen.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.services.experiments import ExperimentHarness
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training import episode as module
from retro_ai_lab.training.earned import as_at_start, same_answer
from retro_ai_lab.training.episode import NOT_PLAY_ASKS, NOW_SLOT
from retro_ai_lab.training.moments import LEAD
from retro_ai_lab.training.route import Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import FRAMES, Lab, steps
from tests.unit.training.test_still_screen_asked import (
    CURSOR,
    NOTHING,
    PAUSES,
    Asked,
    Console,
    asked,
    console,
    holding,
)
from tests.unit.training.test_wake_press_in_the_way import planted_waking, waking

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

__all__ = ["asked"]

LOG = "retro_ai_lab.training.episode"
# The learner walks right and left by turns. What the AI sees of that changes at
# the 77th step and never stands for more than nine steps before it, and no life is
# lost. So a menu put up there begins a standstill at that very step, and no
# standstill is asked about on the way.
WALKED = 77
K = 12  # steps of nothing changing before the screen counts as standing still


# ------------------------------------------------------------ the comparison


def spots(*offsets: int) -> frozenset[tuple[str, int]]:
    return frozenset(("ram", n) for n in offsets)


def test_play_is_where_half_of_what_moves_at_the_start_moves() -> None:
    start = spots(1, 2, 3, 4, 5, 6)
    assert as_at_start(start, start)
    assert as_at_start(start, spots(1, 2, 3, 90, 91))  # half of it, and more beside
    assert not as_at_start(start, spots(1, 2, 90, 91))  # a third of it
    assert not as_at_start(start, spots())
    assert not as_at_start(start, spots(90))
    # A start that moves nothing is nothing to go by.
    assert not as_at_start(spots(), spots()) and not as_at_start(spots(), spots(1))
    # A title that shares the bytes mirroring the controller: T-1166's looser
    # comparison calls it the same place, this one does not.
    title = spots(1, 2, 90)
    assert same_answer(title, start) and not as_at_start(start, title)


# ------------------------------------------------------------ in training


def walking(lab: Lab) -> None:
    lab.agent.script.extend(([lab.move("right")] * 16 + [lab.move("left")] * 16) * 12)


def to_a_change(r: EpisodeRunner, at_least: int) -> None:
    """Step on, at least ``at_least`` steps, to a step at which the AI sees a change."""
    steps(r, at_least)
    while r._same_state:
        assert r.step()


def on_a_menu(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, **kw: object
) -> tuple[EpisodeRunner, Route, ExperimentHarness, Console]:
    """A go with no wake button whose learner walks ``WALKED`` steps, at which the
    console is put on a menu: the pad moves a cursor and nothing else."""
    kw.setdefault("ask_still", True)
    kw.setdefault("unstick_buttons", ())
    r, route, harness = waking(lab, unstick_after=K, max_steps=380, **kw)
    box = console(lab, monkeypatch, NOTHING)
    walking(lab)
    r.begin()
    steps(r, WALKED)
    assert r._same_state == 0 and len(route.story) == WALKED
    box.menu = True
    return r, route, harness, box


def played_out(r: EpisodeRunner) -> int:
    played = 0
    while r.step():
        played += 1
    return played


def not_play(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if "not play" in m]


def test_a_menu_ends_the_go_at_the_third_ask(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    assert NOT_PLAY_ASKS == 3
    r, route, _, _ = on_a_menu(lab, monkeypatch)
    with caplog.at_level(logging.INFO, logger=LOG):
        played = played_out(r)
    # Asked after each K steps of nothing changing: twice the go plays on.
    assert played == NOT_PLAY_ASKS * K
    assert len(asked) == NOT_PLAY_ASKS
    assert all(press == () and answer.listens for press, _, answer in asked)
    assert all(answer.moves == frozenset({("ram", CURSOR)}) for _, _, answer in asked)
    start = r._start_moves
    assert len(start) >= 2 and ("ram", CURSOR) not in start
    assert not_play(caplog) == [
        f"Nothing the AI sees has changed since step {WALKED}, and asked 3 times the game "
        "answers, but not as it does in play: its buttons change 1 values here, 0 "
        f"of the {len(start)} they change where the go began. This is a screen that is not "
        "play (a title or a menu after the game is over). The go ends here, and "
        f"what the AI remembers of it ends {LEAD} steps before that screen, so that "
        "the next go plays on from where the game was still played."
    ]
    assert len(route.story) == WALKED - LEAD
    result = r.finish()
    assert result.ended_by == "stuck"
    assert len(route.moves) <= WALKED - LEAD  # as much of it as paid best


def test_the_way_that_led_onto_the_menu_is_cut(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = waking(lab, unstick_buttons=(), unstick_after=K, ask_still=True)
    box = console(lab, monkeypatch, NOTHING)
    # The way it remembers: the walk, and K steps more that were played on the menu.
    walk = (([lab.move("right")] * 16 + [lab.move("left")] * 16) * 4)[: WALKED + K]
    planted_waking(route, harness, tuple(walk))
    walking(lab)
    assert r.begin() and not box.menu
    steps(r, WALKED)
    assert r._same_state == 0
    box.menu = True
    with caplog.at_level(logging.INFO, logger=LOG):
        assert played_out(r) == NOT_PLAY_ASKS * K
    (said,) = not_play(caplog)
    assert said.endswith(
        f"ends {LEAD} steps before that screen (the way it began with: {WALKED - LEAD} steps "
        f"of it instead of {WALKED + K}), so that the next go plays on from where the game "
        "was still played."
    )
    assert r.finish().ended_by == "stuck"
    assert route.moves == tuple(walk[: WALKED - LEAD])


def test_standing_still_in_play_plays_on(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, _ = waking(lab, unstick_buttons=(), unstick_after=K, ask_still=True)
    console(lab, monkeypatch, NOTHING)
    lab.agent.script.extend([lab.move("right")] * 13 + [lab.move()] * 200)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        steps(r, 13 + 12 * K)
    assert len(asked) >= 2 * NOT_PLAY_ASKS
    assert r._start_moves
    assert all(as_at_start(r._start_moves, answer.moves) for _, _, answer in asked)
    assert not not_play(caplog)
    assert r.running and len(route.story) == 13 + 12 * K
    assert r.finish().ended_by == "stopped"


def test_the_start_is_noted_once_and_the_game_left_where_it_was(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, route, harness, box = on_a_menu(lab, monkeypatch)
    assert r._start_moves == frozenset()  # with no wake button nothing is noted at the start
    steps(r, K)
    held = holding(lab)
    before = box.snapshot()
    saved, loaded = len(lab.saved), len(lab.loaded)
    assert r.step()  # the first ask
    assert lab.saved[saved:].count(NOW_SLOT) == 1
    assert lab.loaded[loaded:].count(harness.slot) == 1
    assert lab.loaded[-1] == NOW_SLOT
    assert lab.saved[saved:].index(NOW_SLOT) == 0 or NOW_SLOT in lab.saved[saved:]
    assert box.menu and r._start_moves
    # The game is where it would be had that step only been played.
    after = box.snapshot()
    box.restore(before)
    for _ in range(FRAMES):
        box.step(held[-1])
    assert box.snapshot() == after
    # Not noted again at the asks after, nor in the next go from the same checkpoint.
    loaded = len(lab.loaded)
    played_out(r)
    assert harness.slot not in lab.loaded[loaded:]
    r.finish()
    walking(lab)
    r.begin()
    to_a_change(r, len(route.moves) + 3)
    box.menu = True
    loaded = len(lab.loaded)
    assert played_out(r) == NOT_PLAY_ASKS * K
    assert harness.slot not in lab.loaded[loaded:]
    assert r.finish().ended_by == "stuck"


def test_a_link_that_drops_while_the_start_is_noted_ends_the_go_disconnected(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _, _, _ = on_a_menu(lab, monkeypatch)

    def dropped(*args: object, **kw: object) -> frozenset[tuple[str, int]]:
        raise EmulatorError("gone")

    monkeypatch.setattr(module, "moves_here", dropped)
    assert played_out(r) == K
    assert r.finish().ended_by == "disconnected"


def test_a_start_that_moves_nothing_is_nothing_to_go_by(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, route, _, _ = on_a_menu(lab, monkeypatch)
    monkeypatch.setattr(module, "moves_here", lambda *a, **kw: frozenset())
    steps(r, 20 * K)
    assert len(asked) >= 2 * NOT_PLAY_ASKS
    assert len(route.story) == WALKED + 20 * K
    assert r.finish().ended_by == "stopped"


def test_sharing_a_little_of_a_start_that_moves_more_is_not_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The start moves three values and the menu one of them: the same place by
    # T-1166's looser comparison, and not play by this one.
    r, _, _, _ = on_a_menu(lab, monkeypatch)
    start = frozenset({("ram", CURSOR), ("ram", 900), ("ram", 901)})
    assert same_answer(frozenset({("ram", CURSOR)}), start)
    monkeypatch.setattr(module, "moves_here", lambda *a, **kw: start)
    assert played_out(r) == NOT_PLAY_ASKS * K
    assert r.finish().ended_by == "stuck"


def test_an_answer_as_at_the_start_starts_the_count_again(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, _, _, _ = on_a_menu(lab, monkeypatch)
    answers = iter([False, False, True, False, False, False])
    monkeypatch.setattr(module, "as_at_start", lambda start, here: next(answers))
    assert played_out(r) == 6 * K
    assert len(asked) == 6 and next(answers, None) is None
    assert r.finish().ended_by == "stuck"


def test_a_go_not_begun_from_the_checkpoint_compares_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, _, harness = waking(lab, unstick_buttons=(), unstick_after=K, ask_still=True)
    box = console(lab, monkeypatch, NOTHING)
    walking(lab)
    r.begin(restore=False)
    steps(r, WALKED)
    box.menu = True
    loaded = len(lab.loaded)
    steps(r, 20 * K)
    assert len(asked) >= 2 * NOT_PLAY_ASKS and harness.slot not in lab.loaded[loaded:]
    assert r.finish().ended_by == "stopped"


def test_a_change_the_ai_sees_starts_the_count_again(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, _, _, box = on_a_menu(lab, monkeypatch)
    steps(r, 2 * K + 1)  # two asks on the menu
    assert len(asked) == 2
    box.menu = False
    to_a_change(r, 1)  # the game plays, and the AI sees it
    box.menu = True
    asked.clear()
    assert played_out(r) == NOT_PLAY_ASKS * K
    assert len(asked) == NOT_PLAY_ASKS
    assert r.finish().ended_by == "stuck"


def test_a_go_that_does_not_ask_ends_stuck_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, route, harness, _ = on_a_menu(lab, monkeypatch, ask_still=False)
    loaded = len(lab.loaded)
    assert played_out(r) == K
    assert asked == [] and harness.slot not in lab.loaded[loaded:]
    assert len(route.story) == WALKED + K  # nothing is cut: as before
    assert r.finish().ended_by == "stuck"


def test_with_a_wake_button_the_press_is_tried_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, _, harness, box = on_a_menu(lab, monkeypatch, unstick_buttons=("start",))
    loaded = len(lab.loaded)
    with caplog.at_level(logging.INFO, logger=LOG):
        steps(r, 4 * K)
    assert r.unsticks == 1 and not box.menu  # Start left the menu
    assert harness.slot not in lab.loaded[loaded:]
    assert not not_play(caplog)
    assert r.finish().ended_by == "stopped"


def test_with_a_wake_button_that_would_pause_nothing_is_compared(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    # Standing still in play, where Start pauses: the press is not made (T-1164),
    # and the go is not held against its start either, whatever that would say.
    r, _, _ = waking(lab, unstick_after=K, ask_still=True)
    console(lab, monkeypatch, PAUSES)
    compared: list[object] = []
    monkeypatch.setattr(module, "as_at_start", lambda *a: bool(compared.append(a)))
    lab.agent.script.extend([lab.move("right")] * 13 + [lab.move()] * 200)
    r.begin()
    steps(r, 13 + 12 * K)
    assert len(asked) >= 2 * NOT_PLAY_ASKS and asked[0][2].pauses
    assert compared == [] and r.unsticks == 0
    assert r.finish().ended_by == "stopped"
