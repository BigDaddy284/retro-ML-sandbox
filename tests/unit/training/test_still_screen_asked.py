"""T-1164: a screen that stands still is asked about before the wake button is pressed.

On Boss's PC (12 Dec) the AI pressed Start in the middle of Adventure Island and
Arkanoid, where it pauses: nothing it saw had changed for 25 steps, which it took for
a dead screen. The presses were kept in the way it remembers. Goes of games with no
wake button ended "stuck" in play. Now the game is asked first whether its buttons
still change anything there, and whether the press would take that away.
"""

from __future__ import annotations

import logging
import struct
from collections.abc import Iterable

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake.toy_hopper import GAME_OVER, LAYOUT, WALKER_SLOTS, ToyHopper
from retro_ai_lab.services import ButtonsHeld
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training import episode as module
from retro_ai_lab.training.earned import STILL_WAITS, Still, still_screen
from retro_ai_lab.training.route import WAKE
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import FRAMES, Lab, steps
from tests.unit.training.test_wake_press_in_the_way import waking

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
STILL = 5  # steps of nothing changing before the screen counts as standing still
PLAYING = ("up", "down", "left", "right")  # the buttons the game is asked with
PAUSES, NOTHING, BANNER = "pauses", "nothing", "banner"
# The menu's cursor: a byte the practice game leaves alone while it stands (the last
# walker slot's place on the screen), and how far each direction moves it.
CURSOR = LAYOUT.walkers + 3 * WALKER_SLOTS - 1
CURSOR_MOVES = {"up": 1, "down": 255, "left": 16, "right": 240}


class Console:
    """The practice game behind a console whose Start does what a test says.

    ``PAUSES``: a press of Start stops everything until it is pressed again.
    ``BANNER``: a press of Start shows a banner for ``banner`` frames, during which
    the game runs on and takes no button. ``NOTHING``: Start does nothing in play.
    Everything else is the game's own.

    ``menu`` (T-1166): the console is on a menu. The game stands, the pad moves a
    cursor kept in a byte of memory the game does not use there, and a press of
    Start leaves the menu (with ``BANNER``, the banner first).
    """

    def __init__(self, game: ToyHopper, start: str, banner: int = 0) -> None:
        self._game = game
        self.start = start
        self.banner = banner
        self.paused = False
        self.banner_left = 0
        self.menu = False
        self._was = False  # Start was held on the frame before

    def __getattr__(self, name: str) -> object:
        return getattr(self._game, name)

    def step(self, pressed: Iterable[str] = ()) -> None:
        held = frozenset(pressed)
        press = "start" in held and not self._was
        self._was = "start" in held
        if self.menu and not self.banner_left:
            if press:
                self.menu = False
                self.banner_left = self.banner if self.start == BANNER else 0
            else:
                moved = sum(by for name, by in CURSOR_MOVES.items() if name in held)
                self._game._ram[CURSOR] = (self._game._ram[CURSOR] + moved) & 0xFF
            return
        if press and self.start == PAUSES:
            self.paused = not self.paused
        if press and self.start == BANNER and not self.banner_left:
            self.banner_left = self.banner
        if self.paused:
            return
        if self.banner_left:
            self.banner_left -= 1
            self._game.step(())
            return
        self._game.step(held - {"start"})

    def snapshot(self) -> bytes:
        flags = struct.pack("<???H", self.paused, self._was, self.menu, self.banner_left)
        return self._game.snapshot() + flags

    def restore(self, snapshot: bytes) -> None:
        plain = len(self._game.snapshot())  # a save made before the console was put in
        self.paused, self._was, self.menu, self.banner_left = (
            struct.unpack("<???H", snapshot[plain:])
            if len(snapshot) > plain
            else (False, False, False, 0)
        )
        self._game.restore(snapshot[:plain])


def console(lab: Lab, monkeypatch: pytest.MonkeyPatch, start: str, banner: int = 0) -> Console:
    made = Console(lab.game, start, banner)
    monkeypatch.setattr(lab.adapter, "_game", made)
    return made


def holding(lab: Lab) -> list[list[str]]:
    """What the AI holds at each step from now on."""
    held: list[list[str]] = []
    lab.bus.subscribe(ButtonsHeld, lambda e: held.append(sorted(e.buttons)))
    return held


class Asked(list[tuple[tuple[str, ...], int, Still]]):
    """Each question asked of a still screen: the press tried, the wait, the answer."""


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    questions = Asked()
    ask = module.still_screen

    def asking(connection: object, **kw: object) -> Still:
        answer = ask(connection, **kw)  # type: ignore[arg-type]
        questions.append((tuple(kw["press"]), kw["wait"], answer))  # type: ignore[arg-type]
        return answer

    monkeypatch.setattr(module, "still_screen", asking)
    return questions


def stands(lab: Lab, still: int, then: int = 0) -> None:
    """The learner holds nothing for ``still`` steps, then walks right for ``then``."""
    lab.agent.script.extend([lab.move()] * still + [lab.move("right")] * then)


def game_over(lab: Lab) -> None:
    """The practice game on its dead screen: only Start gets it going."""
    lab.game._ram[LAYOUT.mode] = GAME_OVER


# ------------------------------------------------------------ the question itself


def test_a_dead_screen_does_not_listen(lab: Lab) -> None:
    game_over(lab)
    before = lab.game.snapshot()
    assert still_screen(
        lab.connection, buttons=PLAYING, press=("start",), frames_per_step=FRAMES
    ) == Still(False, None)
    assert Still(False, None).dead and not Still(False, None).pauses
    assert lab.game.snapshot() == before and lab.adapter.held == frozenset()


def test_play_listens_and_a_press_that_pauses_takes_that_away(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = console(lab, monkeypatch, PAUSES)
    before = box.snapshot()
    answer = still_screen(lab.connection, buttons=PLAYING, press=("start",), frames_per_step=FRAMES)
    assert answer == Still(True, False) and answer.pauses and not answer.dead
    # The game is where it was: not paused, not a frame on, nothing held.
    assert box.snapshot() == before and not box.paused
    assert lab.adapter.held == frozenset()
    # With no press to try, only the first question is asked.
    assert still_screen(lab.connection, buttons=PLAYING, frames_per_step=FRAMES) == Still(
        True, None
    )
    assert not Still(True, None).pauses and not Still(True, None).dead


def test_a_press_the_game_listens_after_does_not_pause(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    console(lab, monkeypatch, NOTHING)
    answer = still_screen(lab.connection, buttons=PLAYING, press=("start",), frames_per_step=FRAMES)
    assert answer == Still(True, True) and not answer.pauses and not answer.dead


@pytest.mark.parametrize(("wait", "after"), [(300, False), (399, False), (600, True)])
def test_the_wait_tells_a_banner_from_a_pause(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, wait: int, after: bool
) -> None:
    box = console(lab, monkeypatch, BANNER, banner=440)
    before = box.snapshot()
    answer = still_screen(
        lab.connection, buttons=PLAYING, press=("start",), frames_per_step=FRAMES, wait=wait
    )
    assert answer == Still(True, after)
    assert box.snapshot() == before and not box.banner_left


@pytest.mark.parametrize(("banner", "back"), [(250, 300), (440, 600), (1100, 1200)])
def test_a_screen_that_does_not_listen_now_and_will_by_itself_comes_back(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, banner: int, back: int
) -> None:
    box = console(lab, monkeypatch, BANNER)
    box.banner_left = banner
    before = box.snapshot()
    answer = still_screen(lab.connection, buttons=PLAYING, press=("start",), frames_per_step=FRAMES)
    # Asked after 300, 600, 1,200 and 2,400 frames: back at the first past the banner.
    assert answer == Still(False, None, back)
    assert answer.comes_back and not answer.dead and not answer.pauses
    assert box.snapshot() == before and box.banner_left == banner
    assert lab.adapter.held == frozenset()


def test_a_screen_that_stays_deaf_past_the_last_wait_is_dead(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = console(lab, monkeypatch, BANNER)
    box.banner_left = 3000
    assert still_screen(lab.connection, buttons=PLAYING, frames_per_step=FRAMES) == Still(False)
    assert Still(False).dead and not Still(False).comes_back
    # The waits are the caller's to give: back within a longer one.
    assert still_screen(
        lab.connection, buttons=PLAYING, frames_per_step=FRAMES, waits=(100, 3200)
    ) == Still(False, None, 3200)
    assert not Still(True).comes_back and not Still(True, True).comes_back


def test_the_question_refuses_misuse(lab: Lab) -> None:
    ask = still_screen
    for wrong in ((), "right", None, ("",), (3,)):
        with pytest.raises(ConfigurationError):
            ask(lab.connection, buttons=wrong, frames_per_step=FRAMES)  # type: ignore[arg-type]
    for wrong in ("start", None, ("",), (3,)):
        with pytest.raises(ConfigurationError):
            ask(lab.connection, buttons=PLAYING, press=wrong, frames_per_step=FRAMES)  # type: ignore[arg-type]
    for wrong in (0, -1, True, 1.5, "4"):
        with pytest.raises(ConfigurationError):
            ask(lab.connection, buttons=PLAYING, frames_per_step=wrong)  # type: ignore[arg-type]
    for wrong in (-1, True, 1.5, "300"):
        with pytest.raises(ConfigurationError):
            ask(lab.connection, buttons=PLAYING, frames_per_step=FRAMES, wait=wrong)  # type: ignore[arg-type]
    for wrong in ("300", None, (0,), (-5,), (True,), (1.5,), (600, 300), (300, 300)):
        with pytest.raises(ConfigurationError):
            ask(lab.connection, buttons=PLAYING, frames_per_step=FRAMES, waits=wrong)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        ask(lab.connection, buttons=("right", "turbo"), frames_per_step=FRAMES)
    with pytest.raises(ConfigurationError):
        ask(lab.connection, buttons=PLAYING, press=("turbo",), frames_per_step=FRAMES)
    assert STILL_WAITS == (300, 600, 1200, 2400)


# ------------------------------------------------------------ a go


def test_a_press_that_would_pause_is_not_played(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, _ = waking(lab, ask_still=True)
    box = console(lab, monkeypatch, PAUSES)
    stands(lab, 12, then=10)
    held = holding(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        for _ in range(22):
            assert r.step()
            assert not box.paused  # never, on the record
    assert r.ask_still and r.unsticks == 0 and r.played_on_still == 1
    assert held == [[]] * 12 + [["right"]] * 10
    assert WAKE not in route.story and len(route.story) == 22
    # Asked when the screen had stood still long enough, and again each STILL steps it
    # lasted (what the AI sees of where it is changes only some steps into the walk).
    assert [(press, wait, answer.pauses) for press, wait, answer in asked] == [
        (("start",), 300, True),
        (("start",), 600, True),
        (("start",), 1200, True),
    ]
    said = [m for m in caplog.messages if "as a pause does" in m]
    assert said == [
        f"Nothing the AI sees has changed for {STILL} steps, which used to mean a dead screen "
        "and a press of start. The AI asked the game first: its buttons still change things "
        "here, and after that press they no longer do (it takes the controls away, as a pause "
        "does). So nothing is pressed and the go plays on."
    ]
    assert r.finish().ended_by != "stuck"
    assert WAKE not in route.moves


def test_without_asking_the_same_go_pauses_the_game(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, route, _ = waking(lab)
    box = console(lab, monkeypatch, PAUSES)
    stands(lab, 12, then=10)
    held = holding(lab)
    r.begin()
    steps(r, STILL + 1)
    assert not r.ask_still and asked == []
    assert held[STILL] == ["start"] and box.paused and route.story[STILL] == WAKE
    r.finish()


@pytest.mark.parametrize("ask", [False, True])
def test_a_dead_screen_is_woken_at_the_same_step_as_before(
    lab: Lab, asked: Asked, ask: bool
) -> None:
    r, route, harness = waking(lab, ask_still=ask)
    game_over(lab)
    harness.checkpoint()
    held = holding(lab)
    r.begin()
    steps(r, STILL + 3)
    assert held[:STILL] == [["right"]] * STILL and held[STILL] == ["start"]
    assert not lab.game.state.game_over and r.unsticks == 1 and r.played_on_still == 0
    assert route.story[STILL] == WAKE
    assert [(press, answer) for press, _, answer in asked] == (
        [(("start",), Still(False, None))] if ask else []
    )
    r.finish()


@pytest.mark.parametrize("ask", [False, True])
def test_with_no_wake_button_a_dead_screen_ends_the_go_stuck_as_before(lab: Lab, ask: bool) -> None:
    lab.teach()
    game_over(lab)
    r = lab.runner(unstick_after=STILL, ask_still=ask)
    r.begin()
    played = 0
    while r.step():
        played += 1
    assert played == STILL and r.finish().ended_by == "stuck"


def test_unasked_a_press_the_game_listens_after_is_played_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    # (Asked, it is not played in play since T-1166, and is on a menu: see
    # test_no_wake_press_in_play.py.)
    r, route, _ = waking(lab)
    console(lab, monkeypatch, NOTHING)
    stands(lab, 8, then=10)
    held = holding(lab)
    r.begin()
    steps(r, 18)
    # Each press leaves what the AI sees as it was, so it is pressed again STILL steps on.
    pressed = [n for n, buttons in enumerate(held) if buttons == ["start"]]
    assert pressed == [STILL, 2 * STILL, 3 * STILL]
    assert [n for n, move in enumerate(route.story) if move == WAKE] == pressed
    assert r.unsticks == 3 and r.played_on_still == 0
    assert asked == []
    r.finish()


def test_the_game_is_where_it_would_be_had_nothing_been_asked(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On a menu the press is played asked or not (in play it is not, asked, since
    # T-1166): the questions, and the note of the start, leave the game as it was.
    box = console(lab, monkeypatch, NOTHING)
    ends = []
    for ask in (False, True):
        r, _, _ = waking(lab, ask_still=ask)
        stands(lab, 6, then=3)
        seen = lab.observation.frame
        r.begin()
        box.menu = True
        steps(r, 9)
        assert r.unsticks == 1 and not box.menu
        state = lab.game.state
        counted = lab.observation.frame - seen
        ends.append((state.frame, state.x, state.lives, counted, r.steps, r.reward))
        r.finish()
    assert ends[0] == ends[1] and ends[0][0] > 0


def test_with_no_wake_button_a_game_that_listens_is_not_stuck(
    lab: Lab, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    lab.teach()
    r = lab.runner(unstick_after=STILL, ask_still=True)
    walk, stand = 10, 30
    lab.agent.script.extend([lab.move("right")] * walk + [lab.move()] * stand)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        steps(r, walk + stand)
    assert r.running
    # Nothing to press, so only the first question: once for each STILL steps a
    # standstill lasted (the first of them a stretch of the walk).
    assert [(press, answer) for press, _, answer in asked] == [((), Still(True, None))] * 6
    assert [m for m in caplog.messages if "used to end the go as stuck" in m] == [
        f"Nothing the AI sees has changed for {STILL} steps, which used to end the go as stuck. "
        "The AI asked the game first: its buttons still change things here, so the go is not "
        "stuck and plays on."
    ]
    assert r.finish().ended_by != "stuck"


@pytest.mark.parametrize("ask", [False, True])
def test_a_go_that_saw_nothing_change_from_its_first_step_still_ends_stuck(
    lab: Lab, asked: Asked, ask: bool
) -> None:
    # With no wake button, that is the service's to ask about, from the start (T-1100).
    lab.teach()
    r = lab.runner(unstick_after=STILL, ask_still=ask)
    stands(lab, 30)
    r.begin()
    played = 0
    while r.step():
        played += 1
    assert played == STILL and r.stuck_from_start and asked == []
    assert r.finish().ended_by == "stuck"


def test_without_asking_a_game_that_listens_ends_the_go_stuck(lab: Lab) -> None:
    lab.teach()
    r = lab.runner(unstick_after=STILL)
    lab.agent.script.extend([lab.move("right")] * 10 + [lab.move()] * 30)
    r.begin()
    played = 0
    while r.step():
        played += 1
    assert not r.stuck_from_start and r.finish().ended_by == "stuck"
    assert played < 10 + 30


def test_a_press_that_takes_a_while_is_played_once_the_wait_covers_it(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    # (From a menu, since T-1166: in play no wake press is tried at all.)
    r, route, _ = waking(lab, ask_still=True)
    box = console(lab, monkeypatch, BANNER, banner=440)
    stands(lab, 40)
    held = holding(lab)
    r.begin()
    box.menu = True
    steps(r, 2 * STILL + 1)
    # Not at the first question (300 frames, the banner still up), at the second (600).
    assert [n for n, buttons in enumerate(held) if buttons == ["start"]] == [2 * STILL]
    assert [(wait, answer) for _, wait, answer in asked] == [
        (300, Still(True, False)),
        (600, Still(True, True)),
    ]
    assert route.story[2 * STILL] == WAKE
    r.finish()


def test_a_pause_is_never_pressed_however_long_the_screen_stands(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, _ = waking(lab, ask_still=True)
    box = console(lab, monkeypatch, PAUSES)
    stands(lab, 8 * STILL + 2)
    held = holding(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        for _ in range(8 * STILL + 2):
            assert r.step() and not box.paused
    assert ["start"] not in held and WAKE not in route.story and r.played_on_still == 1
    # The press is tried with each wait once; after the last, only the first question.
    assert [(press, wait) for press, wait, _ in asked] == [
        (("start",), 300),
        (("start",), 600),
        (("start",), 1200),
        (("start",), 2400),
        ((), 2400),
        ((), 2400),
        ((), 2400),
        ((), 2400),
    ]
    assert len([m for m in caplog.messages if "as a pause does" in m]) == 1
    assert len([m for m in caplog.messages if "It is not pressed again while this lasts" in m]) == 1
    r.finish()


def test_another_standstill_is_asked_about_afresh(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, _, _ = waking(lab, ask_still=True)
    console(lab, monkeypatch, PAUSES)
    stands(lab, STILL + 1, then=12)
    stands(lab, STILL + 3)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        steps(r, 2 * STILL + 16)
    # Three standstills as the AI sees them: standing, a stretch of the walk in which
    # what it sees of where it is does not change, and standing again. Each begins at
    # the first wait; the log says it once a go.
    assert [wait for _, wait, _ in asked] == [300, 600, 300, 300] and r.played_on_still == 3
    assert all(answer.pauses for _, _, answer in asked)
    assert len([m for m in caplog.messages if "as a pause does" in m]) == 1
    r.finish()
    r.begin()
    assert r.played_on_still == 0
    r.finish()


BACK = (
    "Nothing the AI sees has changed for {still} steps, {used_to}. The AI asked the game "
    "first: its buttons do nothing here now, and left alone they work again within {back} "
    "frames (the game is taking its time, as over a lost life). So {so} and the go plays on."
)


def test_a_screen_the_game_comes_back_from_by_itself_is_not_woken(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, _ = waking(lab, ask_still=True)
    box = console(lab, monkeypatch, BANNER)
    stands(lab, 70)
    held = holding(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        box.banner_left = 220  # the game takes no button for 55 steps, and then plays on
        steps(r, 60)
    assert ["start"] not in held and WAKE not in route.story and r.unsticks == 0
    assert not box.banner_left and r.played_on_still == 1
    # Asked once: the buttons are due back within 300 frames (75 steps), and the
    # standstill is not asked about again before then.
    assert asked == [(("start",), 300, Still(False, None, 300))]
    assert [m for m in caplog.messages if "left alone they work again" in m] == [
        BACK.format(
            still=STILL,
            used_to="which used to mean a dead screen and a press of start",
            back=300,
            so="nothing is pressed",
        )
    ]
    steps(r, 10)
    r.finish()


def test_without_asking_the_same_screen_is_pressed_on(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, route, _ = waking(lab)
    box = console(lab, monkeypatch, BANNER)
    stands(lab, 70)
    held = holding(lab)
    r.begin()
    box.banner_left = 220
    steps(r, STILL + 1)
    assert held[STILL] == ["start"] and route.story[STILL] == WAKE
    r.finish()


def test_with_no_wake_button_a_game_taking_its_time_does_not_end_the_go_stuck(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    lab.teach()
    r = lab.runner(unstick_after=STILL, ask_still=True)
    box = console(lab, monkeypatch, BANNER)
    walk = 12
    lab.agent.script.extend([lab.move("right")] * walk + [lab.move()] * 80)
    r.begin()
    steps(r, walk)  # something has changed since the go's first step
    asked.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        box.banner_left = 220  # the game takes no button for 55 steps, and then plays on
        steps(r, 70)
    assert r.running and not box.banner_left
    assert asked[0] == ((), 300, Still(False, None, 300))
    said = [m for m in caplog.messages if "left alone they work again" in m]
    assert len(said) == 1
    still = int(said[0].split("has changed for ")[1].split(" steps")[0])
    assert STILL <= still < 2 * STILL
    assert said[0] == BACK.format(
        still=still,
        used_to="which used to end the go as stuck",
        back=300,
        so="the go is not stuck",
    )
    assert r.finish().ended_by != "stuck"


def test_without_asking_a_game_taking_its_time_ends_the_go_stuck(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.teach()
    r = lab.runner(unstick_after=STILL, max_steps=4000)
    box = console(lab, monkeypatch, BANNER)
    r.begin()
    box.banner_left = 220
    played = 0
    while r.step():
        played += 1
    # (Walking right all the way: nothing it sees changes once the game stops listening.)
    assert box.banner_left and played < 220 // FRAMES and r.finish().ended_by == "stuck"


def test_the_pause_over_a_lost_life_is_waited_out_with_no_life_count_known(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    # The game's own dying pause, 120 frames long, on a console whose Start pauses,
    # and an AI that reads no life count: nothing it sees changes while the game
    # takes the life, nor over stretches of the walk before it.
    lab.teach(lives=False)
    lab.game.reset()
    lab.game.dying_frames = 120
    box = console(lab, monkeypatch, PAUSES)
    r = lab.runner(unstick_after=STILL, unstick_buttons=("start",), ask_still=True)
    held = holding(lab)
    r.begin()
    for _ in range(going_back.DIED_AT + 40):
        assert r.step() and not box.paused
    assert lab.game.state.lives == 2  # the life went, and the player was put back
    assert ["start"] not in held and r.unsticks == 0
    # In the walk the game listens and the press would pause it; in the dying pause
    # it does not listen, and does again by itself.
    kinds = ["back" if a.comes_back else "pauses" if a.pauses else "other" for _, _, a in asked]
    assert set(kinds) == {"back", "pauses"} and kinds.count("back") == 1
    r.finish()


def test_without_asking_the_pause_over_a_lost_life_gets_a_press(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.teach(lives=False)
    lab.game.reset()
    lab.game.dying_frames = 120
    console(lab, monkeypatch, NOTHING)
    r = lab.runner(unstick_after=STILL, unstick_buttons=("start",))
    held = holding(lab)
    r.begin()
    steps(r, going_back.DIED_AT + 40)
    dying = range(going_back.DIED_AT, going_back.DIED_AT + 120 // FRAMES)
    assert any(held[n] == ["start"] for n in dying)
    r.finish()


def test_a_dropped_link_while_asking_ends_the_go_disconnected(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _, _ = waking(lab, ask_still=True)
    stands(lab, 12)

    def dropped(*args: object, **kw: object) -> Still:
        raise EmulatorError("The emulator stopped responding.")

    monkeypatch.setattr(module, "still_screen", dropped)
    r.begin()
    played = 0
    while r.step():
        played += 1
    assert played == STILL and r.finish().ended_by == "disconnected"


def test_asking_is_true_or_false(lab: Lab) -> None:
    for wrong in (None, 1, "yes"):
        with pytest.raises(ConfigurationError):
            lab.runner(ask_still=wrong)
    assert not lab.runner().ask_still
    assert isinstance(lab.runner(ask_still=True), EpisodeRunner)
