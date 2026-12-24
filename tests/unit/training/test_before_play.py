"""T-1216: a go ends when the game is back on a menu it was led through into play.

On Boss's PC (23 Dec) Smash T.V. went back to its MODE SELECT menu after the last life,
and the goes stayed there for 536 to 990 steps, paid for moving the cursor. The app had
been led from that very screen into play when training began, so it can know it again.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest

import retro_ai_lab.training.service as service_module
from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.types import Frame
from retro_ai_lab.training import EpisodeRunner, Mode
from retro_ai_lab.training.before_play import ALIKE, SCREENS, BeforePlay
from retro_ai_lab.training.episode import BACK_FOR, _Sign
from retro_ai_lab.training.moments import LEAD
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_going_back import FRAMES, steps
from tests.unit.training.test_service import Lab
from tests.unit.training.test_vision_what_cost_a_life import a_watch
from tests.unit.training.test_wake_press_in_the_way import waking
from tests.unit.training.test_way_in import PLAYER, play_goes

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)
walk_lab = going_back.lab  # the same with a go's learner led by hand

BLACK, WHITE, RED, BLUE, GREEN = (
    (0, 0, 0),
    (255, 255, 255),
    (228, 0, 88),
    (0, 88, 248),
    (0, 168, 0),
)
Box = tuple[int, int, int, int, tuple[int, int, int]]


def drawn(
    *boxes: Box, back: tuple[int, int, int] = BLACK, size: tuple[int, int] = (80, 60)
) -> Frame:
    """A picture of these boxes (x, y, width, height, colour) on one colour."""
    px = np.empty((size[1], size[0], 3), dtype=np.uint8)
    px[:] = back
    for x, y, w, h, colour in boxes:
        px[y : y + h, x : x + w] = colour
    return Frame(size[0], size[1], 3, px.tobytes())


ROWS: tuple[Box, ...] = tuple((20, y, 40, 6, WHITE) for y in (10, 20, 30, 40))
MENU = drawn(*ROWS, (10, 10, 6, 6, RED))
CURSOR_DOWN = drawn(*ROWS, (10, 40, 6, 6, RED))
SECOND = drawn((10, 10, 60, 10, BLUE), (10, 40, 60, 10, BLUE))
PLAY = drawn((0, 50, 80, 10, GREEN), (30, 40, 8, 10, RED), (60, 40, 8, 10, WHITE))
LATER = drawn((0, 50, 80, 10, GREEN), (50, 30, 8, 10, RED), (20, 10, 30, 4, WHITE))
READY = drawn(  # where play begins, with a word over it
    (0, 50, 80, 10, GREEN), (30, 40, 8, 10, RED), (60, 40, 8, 10, WHITE), (30, 5, 20, 8, WHITE)
)
BLANK = drawn()


def noted(*screens: Frame, play: Frame | None = PLAY) -> BeforePlay:
    before = BeforePlay()
    before.saw(screens, play)
    return before


# ------------------------------------------------------------------- the pictures


def test_a_menu_is_known_again_wherever_its_cursor_is() -> None:
    before = noted(MENU, SECOND)
    assert before.shows(MENU) and before.shows(CURSOR_DOWN) and before.shows(SECOND)
    assert before.shows(PLAY) is False and before.shows(LATER) is False


def test_how_much_of_what_is_drawn_must_be_the_same() -> None:
    assert ALIKE == 0.6
    bars = [(0, 4 * n, 80, 2, WHITE) for n in range(10)]
    before = noted(drawn(*bars))
    # Both draw the same 6 bars of 10; then the one shows 4 bars the other has not, too.
    assert before.shows(drawn(*bars[:6])) is True
    assert before.shows(drawn(*bars[:5])) is False
    assert before.shows(drawn(*bars, (0, 40, 80, 20, RED))) is False  # as much again beside
    # The background is no likeness: two bars on black are not the ten.
    assert before.shows(drawn(*bars[:2])) is False


def test_another_background_is_another_screen() -> None:
    assert noted(MENU).shows(drawn(*ROWS, (10, 10, 6, 6, RED), back=BLUE)) is False


def test_a_screen_of_one_colour_says_nothing() -> None:
    before = noted(MENU, BLANK)
    assert before.shows(BLANK) is None
    assert before.shows(drawn(back=BLUE)) is None
    assert not noted(BLANK)  # and is not noted


def test_a_picture_like_where_play_begins_is_not_noted() -> None:
    before = noted(READY)
    assert not before and before.shows(READY) is False
    assert noted(READY, play=None)  # with no picture of play it cannot be told
    assert noted(MENU)


def test_pictures_of_another_size_are_other_screens() -> None:
    before = noted(MENU)
    assert before.shows(drawn(*ROWS, size=(90, 60))) is False
    grey = Frame(80, 60, 1, bytes(range(80)) * 60)
    assert before.shows(grey) is False
    assert noted(MENU, play=grey)


def test_the_same_picture_is_kept_once_and_so_many_at_most() -> None:
    before = noted(MENU, MENU, SECOND)
    assert len(before) == 2
    before.saw([drawn((2 * n, n, 20, 20, RED)) for n in range(SCREENS + 5)], None)
    assert len(before) == SCREENS
    assert before.shows(MENU)  # the first are kept


# ------------------------------------------------------------------- in a go


class Shows:
    """Stands in for the screen: the picture in ``now`` is what each step shows."""

    def __init__(self, lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = PLAY
        adapter = lab.adapter
        step = adapter.step

        def stepping(*a: object, **kw: object):  # type: ignore[no-untyped-def]
            result = step(*a, **kw)  # type: ignore[arg-type]
            return replace(result, frame=self.now) if kw.get("screenshot") else result

        monkeypatch.setattr(adapter, "step", stepping)


def going(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch, before: BeforePlay | None
) -> tuple[EpisodeRunner, Shows]:
    """A go of 400 steps at most whose learner walks to and fro, so that what the AI
    sees keeps changing: nothing else ends it."""
    r, _, _ = waking(lab, unstick_after=380, max_steps=400, watch=a_watch())
    lab.agent.script.extend(([lab.move("right")] * 16 + [lab.move("left")] * 16) * 15)
    shows = Shows(lab, monkeypatch)
    r.set_before_play(before)
    r.begin()
    return r, shows


def until_the_end(r: EpisodeRunner) -> int:
    played = 0
    while r.step():
        played += 1
    return played


def test_a_go_back_on_the_menu_ends_and_forgets_the_menu(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert BACK_FOR == 60 and FRAMES == 4  # four seconds
    r, shows = going(walk_lab, monkeypatch, noted(MENU, SECOND))
    steps(r, 100)
    shows.now = MENU
    steps(r, 20)
    shows.now = SECOND  # from one menu to the next: still no play
    steps(r, 20)
    shows.now = CURSOR_DOWN
    with caplog.at_level(logging.INFO):
        until_the_end(r)
    assert r.steps == 100 + BACK_FOR
    route = r._route
    assert route is not None and len(route.story) == 100 - LEAD
    assert [m for m in caplog.messages if "before play" in m] == [
        "Since step 100 the screen shows what it showed before play began, when the AI was "
        "led from a title or a menu into the game. The game is over, or was left. The go "
        f"ends here, and what the AI remembers of it ends {LEAD} steps before that screen, "
        "so that the next go plays on from where the game was still played."
    ]
    assert r.finish().ended_by == "stuck"


def test_a_blank_screen_neither_counts_nor_starts_the_count_again(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, shows = going(walk_lab, monkeypatch, noted(MENU))
    steps(r, 20)
    shows.now = BLANK
    steps(r, BACK_FOR + 20)  # a long fade: no menu yet
    shows.now = MENU
    steps(r, 20)
    shows.now = BLANK
    steps(r, 10)
    shows.now = MENU
    until_the_end(r)
    assert r.steps == 20 + BACK_FOR + 20 + BACK_FOR


def test_another_screen_starts_the_count_again(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, shows = going(walk_lab, monkeypatch, noted(MENU))
    steps(r, 20)
    shows.now = MENU
    steps(r, BACK_FOR - 2)
    shows.now = LATER
    steps(r, 2)
    shows.now = MENU
    until_the_end(r)
    assert r.steps == 20 + BACK_FOR + BACK_FOR


@pytest.mark.parametrize("start", [MENU, BLANK])
def test_a_go_that_begins_on_the_menu_is_not_ended_by_it(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch, start: Frame
) -> None:
    r, shows = going(walk_lab, monkeypatch, noted(MENU))
    shows.now = start
    steps(r, 10)
    shows.now = MENU
    steps(r, 3 * BACK_FOR)
    assert r.finish().ended_by == "stopped"


@pytest.mark.parametrize("before", [None, BeforePlay()])
def test_with_nothing_noted_a_go_plays_on(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch, before: BeforePlay | None
) -> None:
    r, shows = going(walk_lab, monkeypatch, before)
    steps(r, 20)
    shows.now = MENU
    steps(r, 3 * BACK_FOR)
    assert r.finish().ended_by == "stopped"


def test_each_go_counts_for_itself(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, shows = going(walk_lab, monkeypatch, noted(MENU))
    steps(r, 20)
    shows.now = MENU
    steps(r, BACK_FOR - 10)
    r.finish()
    r.begin()  # this one is on the menu from the first
    steps(r, 2 * BACK_FOR)
    assert r.finish().ended_by == "stopped"


def test_a_last_life_put_off_is_counted(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, shows = going(walk_lab, monkeypatch, noted(MENU))
    steps(r, 20)
    told: list[str] = []
    over = r._signals._count_over
    sign = _Sign("ram:9", "Lives went from 0 to 255: gone", life=True, restarted=False)
    r._signals._life_later = {sign.value: sign}
    monkeypatch.setattr(r._signals, "_count_over", lambda s: (told.append(s.value), over(s)))
    monkeypatch.setattr(r, "_over_asked_again", lambda: True)  # T-1175 not in the way
    shows.now = MENU
    until_the_end(r)
    assert told == [sign.value] and r.steps == 20 + BACK_FOR + 1
    assert r.finish().ended_by == "game_over"


def test_the_runner_wants_pictures_of_screens(walk_lab: going_back.Lab) -> None:
    r, _, _ = waking(walk_lab)
    with pytest.raises(ConfigurationError):
        r.set_before_play([MENU])  # type: ignore[arg-type]


# ------------------------------------------------------------------- the service


class Game:
    """Stands in for a game: MENU, then with Start and a wait SECOND, then with A and
    a wait PLAY. Found on the screen in play alone. Loading a spot puts its screen back."""

    def __init__(self, lab: Lab, monkeypatch: pytest.MonkeyPatch, menu: Frame = MENU) -> None:
        self.at = "menu"
        self.menu = menu
        self.spots: dict[str, str] = {}
        adapter = lab.adapter()
        load, save, step = adapter.load_state, adapter.save_state, adapter.step

        def loading(slot: str) -> None:
            load(slot)
            self.at = self.spots.get(slot, "menu")

        def saving(slot: str) -> None:
            save(slot)
            self.spots[slot] = self.at

        def stepping(frames: int = 1, *, pressed=None, **kw: object):  # type: ignore[no-untyped-def]
            names = {b.name for b in pressed or ()}
            leads = {("menu", "start"): "second", ("second", "a"): "play"}
            for name in names:
                self.at = leads.get((self.at, name), self.at)
            result = step(frames, pressed=pressed, **kw)
            return replace(result, frame=self.picture()) if kw.get("screenshot") else result

        monkeypatch.setattr(adapter, "load_state", loading)
        monkeypatch.setattr(adapter, "save_state", saving)
        monkeypatch.setattr(adapter, "step", stepping)
        monkeypatch.setattr(adapter, "capture_frame", self.picture)
        monkeypatch.setattr(
            service_module,
            "find_player_in_game",
            lambda *a, **kw: PLAYER if self.at == "play" else None,
        )

    def picture(self) -> Frame:
        return {"menu": self.menu, "second": SECOND, "play": PLAY}[self.at]


def test_led_into_play_by_presses_the_screens_on_the_way_are_noted(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connect()
    game = Game(lab, monkeypatch)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.before_play is None
    assert t.step()
    assert t.harness is not None and game.spots[t.harness.slot] == "play"
    before = t.before_play
    assert before is not None and len(before) == 2
    assert before.shows(MENU) and before.shows(SECOND) and before.shows(PLAY) is False
    assert t.episode is not None and t.episode.before_play is before
    t.stop()
    t.start(Mode.INDEPENDENT)  # stopped and begun again: still known
    assert t.step() and t.before_play is before
    t.stop()
    lab.connection.disconnect()
    lab.connection.connect("fake", seed=3)
    assert t.before_play is None  # a new game, for all it knows


def test_a_start_that_looks_like_play_is_not_noted(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connect()
    Game(lab, monkeypatch, menu=READY)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t.before_play is not None and len(t.before_play) == 1
    assert t.before_play.shows(SECOND) and t.before_play.shows(READY) is False
    t.stop()


def test_play_found_by_a_go_notes_the_start_it_left(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connect()
    game = Game(lab, monkeypatch)
    monkeypatch.setattr(service_module.TrainingService, "_way_in", lambda self, harness: False)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step() and t.before_play is None
    game.at = "play"
    play_goes(lab, 1)
    assert t.step()
    assert t.harness is not None and game.spots[t.harness.slot] == "play" and game.at == "play"
    assert t.before_play is not None and len(t.before_play) == 1 and t.before_play.shows(MENU)
    t.stop()


def test_where_the_pictures_cannot_be_had_play_begins_all_the_same(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab.connect()
    game = Game(lab, monkeypatch)

    def none(*_a: object, **_kw: object) -> None:
        raise ConfigurationError("no pictures today")

    monkeypatch.setattr(service_module.BeforePlay, "saw", none)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    with caplog.at_level(logging.INFO):
        assert t.step()
    assert t.harness is not None and game.spots[t.harness.slot] == "play" and game.at == "play"
    assert t.before_play is None and any("no pictures today" in m for m in caplog.messages)
    t.stop()
