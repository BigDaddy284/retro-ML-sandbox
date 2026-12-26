"""T-1238: a go ends at the game over screen, once the game has shown what it is. T-1254:
the dead screens of a game are told apart by their pictures."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError, Frame
from retro_ai_lab.training import episode
from retro_ai_lab.training import service as module
from retro_ai_lab.training.dead_screens import LOOK_AGAIN, LOOKS, SAME, SURE, DeadScreens
from retro_ai_lab.training.episode import DEAD_PRESSES, EpisodeRunner
from retro_ai_lab.training.moments import LEAD
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.route import WAKE
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.player import find_player_in_game
from tests.unit.training import test_dead_screen_ends_the_go as ends
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_still_screen_asked import (
    NOTHING,
    STILL,
    Asked,
    asked,
    console,
    game_over,
    holding,
)

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
training_lab = in_training.lab  # the same, with the training service (pytest fixture)

__all__ = ["asked"]


# ------------------------------------------------------------ the count


def test_three_goes_running_settle_it() -> None:
    assert SURE == 3
    screens = DeadScreens()
    for _ in range(SURE):
        assert not screens.ends_a_go()
        screens.told(over=True)
    assert screens.ends_a_go()


def test_play_after_one_starts_the_count_again() -> None:
    screens = DeadScreens()
    for _ in range(SURE):
        screens.told(over=True)
    assert screens.ends_a_go()
    screens.told(over=False)
    assert not screens.ends_a_go()
    for _ in range(SURE - 1):
        screens.told(over=True)
    assert not screens.ends_a_go()
    screens.told(over=True)
    # And it is some goes before one looks again, however many ended there before.
    assert [screens.ends_a_go() for _ in range(LOOK_AGAIN)] == [True] * (LOOK_AGAIN - 1) + [False]


def test_one_go_in_eight_looks_again() -> None:
    assert LOOK_AGAIN == 8
    screens = DeadScreens()
    for _ in range(SURE):
        screens.told(over=True)
    said = []
    for _ in range(3 * LOOK_AGAIN):
        said.append(screens.ends_a_go())
        if not said[-1]:
            screens.told(over=True)  # it looked, and it is still so
    assert said == ([True] * (LOOK_AGAIN - 1) + [False]) * 3


# ------------------------------------------------------------ told apart by the picture (T-1254)


def picture(seed: int, *, other: int = 0) -> Frame:
    """A picture of 100 blocks, all its own for each ``seed``, ``other`` of them changed."""
    pixels = np.random.default_rng(seed).integers(1, 200, (80, 80, 3), dtype=np.uint8)
    for n in range(other):
        y, x = 8 * (n // 10), 8 * (n % 10)
        pixels[y : y + 8, x : x + 8] = 255
    return Frame(80, 80, 3, pixels.tobytes())


MAP, OVER, MENU = picture(1), picture(2), picture(3)


def a_go_of(screens: DeadScreens, *, map_first: bool = True) -> bool:
    """A go through a map with play after it, to the end of the game. Was it ended at a
    screen it met?"""
    screens.begin_go()
    if map_first:
        if screens.ends_a_go(MAP):
            return True
        screens.meets(MAP)
        screens.told(over=False)
    for screen in (OVER, MENU):
        if screens.ends_a_go(screen):
            return True
        screens.meets(screen)
    screens.told(over=True)
    return False


def test_a_map_with_play_after_it_does_not_hide_the_game_over_screen() -> None:
    screens = DeadScreens()
    assert [a_go_of(screens) for _ in range(SURE + 1)] == [False] * SURE + [True]
    screens.begin_go()
    assert not screens.ends_a_go(MAP) and screens.ends_a_go(OVER)


def test_a_screen_never_met_ends_no_go() -> None:
    """The first room was never cleared in the goes that showed the game over screen:
    the map met at last is not the end of the game."""
    screens = DeadScreens()
    for _ in range(SURE):
        assert not a_go_of(screens, map_first=False)
    screens.begin_go()
    assert not screens.ends_a_go(MAP) and not screens.ends_a_go(None)
    assert screens.ends_a_go(OVER)


def test_a_go_that_looks_again_looks_at_every_screen_to_the_end() -> None:
    screens = DeadScreens()
    ended = [a_go_of(screens) for _ in range(SURE + 2 * LOOK_AGAIN)]
    assert ended == [False] * SURE + ([True] * (LOOK_AGAIN - 1) + [False]) * 2


def test_play_after_a_screen_sets_back_all_the_go_has_met_since_it_was_played() -> None:
    screens = DeadScreens()
    for _ in range(SURE):
        a_go_of(screens)
    screens.begin_go()
    screens.meets(MENU)
    screens.told(over=False)
    assert not screens.ends_a_go(MENU) and screens.ends_a_go(OVER)
    # What was met in a go cut short is nothing to the next.
    screens.begin_go()
    screens.meets(OVER)
    screens.begin_go()
    screens.meets(MENU)
    screens.told(over=False)
    assert screens.ends_a_go(OVER)


def test_what_was_played_after_is_not_counted_with_what_is_met_later() -> None:
    screens = DeadScreens()
    screens.meets(MAP)
    screens.told(over=False)
    for _ in range(SURE):
        screens.meets(OVER)
        screens.told(over=True)
    assert screens.ends_a_go(OVER) and not screens.ends_a_go(MAP)


def test_a_go_cut_short_while_it_looks_again_leaves_the_next_to_end() -> None:
    screens = DeadScreens()
    for _ in range(SURE):
        a_go_of(screens)
    assert [a_go_of(screens) for _ in range(LOOK_AGAIN - 1)] == [True] * (LOOK_AGAIN - 1)
    screens.begin_go()
    assert not screens.ends_a_go(OVER)  # it looks on, and is stopped
    screens.begin_go()
    assert screens.ends_a_go(OVER)


def test_a_screen_is_known_though_a_little_of_it_changed() -> None:
    assert SAME == 0.1
    screens = DeadScreens()
    for n in range(SURE):
        screens.begin_go()
        screens.meets(picture(2, other=n))
        screens.told(over=True)
    assert screens.ends_a_go(picture(2, other=9)) and not screens.ends_a_go(picture(2, other=12))
    assert screens.ends_a_go(OVER) and not screens.ends_a_go(Frame(16, 8, 3, bytes(16 * 8 * 3)))


def test_a_screen_met_twice_in_a_go_is_counted_once() -> None:
    screens = DeadScreens()
    for _ in range(SURE - 1):
        screens.begin_go()
        for _ in range(SURE):
            screens.meets(OVER)
            assert screens.has_met(OVER) and not screens.has_met(MAP)
        screens.told(over=True)
    assert not screens.ends_a_go(OVER)


def test_only_so_many_screens_are_kept_and_the_one_longest_unmet_goes() -> None:
    screens = DeadScreens()
    for _ in range(SURE):
        a_go_of(screens)
    for n in range(LOOKS - 2):
        screens.begin_go()
        screens.meets(OVER)  # met again and again: it is kept
        screens.meets(picture(100 + n))
    screens.begin_go()
    assert screens.ends_a_go(OVER)
    for n in range(LOOKS):
        screens.meets(picture(200 + n))
    screens.begin_go()
    assert not screens.ends_a_go(OVER)


# ------------------------------------------------------------ in a go


def go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, screens: DeadScreens | None, walked: int = 40
) -> EpisodeRunner:
    """A go that walks ``walked`` steps and is put on a dead screen Start does not leave."""
    r, _, _ = ends.dead_from(lab, monkeypatch, walked, ask_still=True, dead_screens=screens)
    return r


def sure() -> DeadScreens:
    screens = DeadScreens()
    for _ in range(SURE):
        screens.told(over=True)
    return screens


def test_the_goes_that_show_it_and_the_one_after(
    lab: Lab,
    monkeypatch: pytest.MonkeyPatch,
    asked: Asked,
    caplog: pytest.LogCaptureFixture,
) -> None:
    screens = DeadScreens()
    r, route, _ = ends.dead_from(lab, monkeypatch, 40, ask_still=True, dead_screens=screens)
    presses = []
    for n in range(SURE + 1):
        if n:
            lab.agent.script.clear()
            lab.agent.script.extend([lab.move("right")] * 200)
            r.begin()
            steps(r, 10)
            game_over(lab)
        before, questions = r.unsticks, len(asked)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=ends.LOG):
            while r.step():
                pass
        presses.append(r.unsticks - before)
        story = len(route.story)
        assert r.finish().ended_by == "stuck"
    assert presses == [DEAD_PRESSES] * SURE + [0]
    assert len(asked) - questions == 1 and asked[-1][2].dead  # asked once, all the same
    (line,) = [m.getMessage() for m in caplog.records if "game over screen" in m.getMessage()]
    since = r.steps - STILL
    assert line == (
        f"The game has stood dead since step {since}: asked, its buttons change nothing. In "
        "the goes before, nothing the AI could play came after such a screen, so this is the "
        f"game over screen. The go ends here, and what the AI remembers of it ends {LEAD} "
        "steps before the screen went dead."
    )
    assert story == max(0, since - LEAD) and WAKE not in route.moves


def test_a_go_told_nothing_presses_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r = go(lab, monkeypatch, None)
    while r.step():
        pass
    assert r.unsticks == DEAD_PRESSES and r.finish().ended_by == "stuck"


def test_play_after_the_screen_counts_against_it(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    told: list[bool] = []
    screens = DeadScreens()
    monkeypatch.setattr(screens, "told", lambda *, over: told.append(over))
    r = go(lab, monkeypatch, screens)
    box = lab.adapter._game
    while r.unsticks < 1:
        assert r.step()
    # Start is the game's own from here: it wakes the game, and a life goes later on.
    monkeypatch.setattr(lab.adapter, "_game", box._game)
    while r.unsticks < 2:
        assert r.step()
    while not told and r.step():
        pass
    assert told == [False]
    # Dead again: the go ends stuck, and that screen was the end.
    console(lab, monkeypatch, NOTHING)
    game_over(lab)
    while r.step():
        pass
    assert r.finish().ended_by == "stuck" and told == [False, True]


def woken(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start is the game's own again, and gets it going: it is played on."""
    monkeypatch.setattr(lab.adapter, "_game", lab.adapter._game._game)
    lab.game.step({"start"})
    lab.game.step()


@pytest.mark.parametrize("what", ["take_scores", "take_setbacks"])
def test_a_score_and_a_life_are_both_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, what: str
) -> None:
    told: list[bool] = []
    screens = DeadScreens()
    monkeypatch.setattr(screens, "told", lambda *, over: told.append(over))
    r = go(lab, monkeypatch, screens)
    monkeypatch.setattr(r._signals, "take_scores", lambda: 0)
    monkeypatch.setattr(r._signals, "take_setbacks", lambda: 0)
    while r.unsticks < 1:
        assert r.step()
    assert told == []
    woken(lab, monkeypatch)
    monkeypatch.setattr(r._signals, what, lambda: 1)
    steps(r, 3)
    # Said once, and no longer a go that stands at the end of the game.
    assert r.finish(ended_by="stuck").ended_by == "stuck" and told == [False]


def rising(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, *, started: frozenset[tuple[str, int]]
) -> tuple[EpisodeRunner, list[bool], list[int]]:
    """A go past its first wake press on a dead screen, a score rising at every step from
    here on; what it tells the count, and the steps the game is asked about play at."""
    told: list[bool] = []
    asked_at: list[int] = []
    screens = DeadScreens()
    monkeypatch.setattr(screens, "told", lambda *, over: told.append(over))
    r = go(lab, monkeypatch, screens)
    monkeypatch.setattr(r._signals, "take_scores", lambda: 0)
    monkeypatch.setattr(r._signals, "take_setbacks", lambda: 0)
    while r.unsticks < 1:
        assert r.step()
    r._start_moves = started
    real = episode.moves_here

    def moves_here(connection: object, buttons: object) -> frozenset[tuple[str, int]]:
        asked_at.append(r.steps)
        return real(connection, buttons)  # type: ignore[arg-type]

    monkeypatch.setattr(episode, "moves_here", moves_here)
    monkeypatch.setattr(r._signals, "take_scores", lambda: 1)
    return r, told, asked_at


def in_play(lab: Lab) -> frozenset[tuple[str, int]]:
    """What the pad moves in the practice game."""
    moves = episode.moves_here(lab.connection, episode.control_buttons(lab.space))
    assert moves
    return moves


def test_a_score_on_a_screen_that_is_not_play_is_no_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    """T-1241: the high score written over the game over screen."""
    r, told, asked_at = rising(lab, monkeypatch, started=in_play(lab))
    before = lab.game.snapshot()
    assert r._ask_played_on() and lab.game.snapshot() == before and told == []
    asked_at.clear()
    steps(r, 3)
    assert told == [] and len(asked_at) == 2  # at each step after one that rose
    monkeypatch.setattr(r._signals, "take_scores", lambda: 0)
    steps(r, 3)
    assert len(asked_at) == 3  # and not again until the next
    assert r.finish(ended_by="stuck").ended_by == "stuck" and told == [True]


def test_a_score_in_play_is_play(lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked) -> None:
    started = in_play(lab)
    r, told, asked_at = rising(lab, monkeypatch, started=started)
    woken(lab, monkeypatch)
    steps(r, 4)
    assert told == [False] and len(asked_at) == 1  # said once, and asked no more
    assert r.finish(ended_by="stuck").ended_by == "stuck" and told == [False]


def test_a_life_lost_is_play_unasked(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, told, asked_at = rising(lab, monkeypatch, started=in_play(lab))
    monkeypatch.setattr(r._signals, "take_setbacks", lambda: 1)
    steps(r, 1)
    assert told == [False] and asked_at == []
    steps(r, 2)
    assert told == [False] and asked_at == []


def test_where_the_start_is_not_known_a_score_is_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, told, asked_at = rising(lab, monkeypatch, started=frozenset())
    monkeypatch.setattr(r, "_start_noted_late", lambda: frozenset())
    steps(r, 3)
    assert told == [False] and asked_at == []


def test_a_link_that_drops_while_asking_ends_the_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, told, _ = rising(lab, monkeypatch, started=in_play(lab))
    steps(r, 1)

    def gone(*a: object) -> frozenset[tuple[str, int]]:
        raise EmulatorError("gone")

    monkeypatch.setattr(episode, "moves_here", gone)
    assert not r.step()
    assert r.finish().ended_by == "disconnected" and told == []


def test_a_rise_at_a_goes_end_is_not_carried_into_the_next(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, _, _ = rising(lab, monkeypatch, started=in_play(lab))
    steps(r, 1)
    assert r._rose_after_dead
    r.finish()
    r.begin()
    assert not r._rose_after_dead


def test_a_go_cut_short_counts_neither_way(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    told: list[bool] = []
    screens = DeadScreens()
    monkeypatch.setattr(screens, "told", lambda *, over: told.append(over))
    r = go(lab, monkeypatch, screens)
    while r.unsticks < 1:
        assert r.step()
    shown = r._shown()
    assert r.finish().ended_by == "stopped" and told == []
    assert screens.has_met(shown)
    r.begin()
    assert not screens.has_met(shown)  # the next go has met nothing yet


def test_a_screen_that_listens_ends_no_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    monkeypatch.setattr(EpisodeRunner, "_shown", lambda self: None)  # the one that is sure
    r, _, _ = ends.waking(lab, ask_still=True, dead_screens=sure())
    box = ends.DeafToStart(lab.game, NOTHING)
    monkeypatch.setattr(lab.adapter, "_game", box)
    lab.agent.script.extend([lab.move("right")] * 10 + [lab.move()] * 400)
    r.begin()
    steps(r, 10)
    box.menu = True
    held = holding(lab)
    steps(r, 6 * STILL)
    assert ["start"] in held and r.finish().ended_by == "stopped"


def given_up(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, started: frozenset[tuple[str, int]] | None
) -> tuple[EpisodeRunner, list[bool]]:
    """A go past its first wake press on a dead screen, about to be given up as nothing
    has been gained for long; ``started`` is what the buttons move where it began."""
    told: list[bool] = []
    screens = DeadScreens()
    monkeypatch.setattr(screens, "told", lambda *, over: told.append(over))
    r = go(lab, monkeypatch, screens)
    monkeypatch.setattr(r._signals, "take_scores", lambda: 0)
    monkeypatch.setattr(r._signals, "take_setbacks", lambda: 0)
    while r.unsticks < 1:
        assert r.step()
    monkeypatch.setattr(r, "_start_noted_late", lambda: started or frozenset())
    r._gain_within = 1
    r._paid_at = r.own_steps
    return r, told


def test_a_go_given_up_past_the_screen_with_no_play_there_met_the_end(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    """T-1254: a menu follows the game over screen, and its buttons work."""
    started = in_play(lab)
    r, told = given_up(lab, monkeypatch, started)
    while r.step():
        assert told == []
    assert r.finish().ended_by == "no_gain" and told == [True]


def test_a_go_given_up_in_play_did_not_meet_the_end(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    """A map between two rooms, and nothing found to do in the room after it."""
    started = in_play(lab)
    r, told = given_up(lab, monkeypatch, started)
    woken(lab, monkeypatch)
    while r.step():
        pass
    assert r.finish().ended_by == "no_gain" and told == [False]


def test_a_go_given_up_where_the_start_is_not_known_tells_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, told = given_up(lab, monkeypatch, None)
    while r.step():
        pass
    assert r.finish().ended_by == "no_gain" and told == []


def test_a_go_given_up_that_met_no_dead_screen_is_not_asked(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, told = given_up(lab, monkeypatch, in_play(lab))
    r._dead_met = False
    monkeypatch.setattr(episode, "moves_here", lambda *a: pytest.fail("asked"))
    while r.step():
        pass
    assert r.finish().ended_by == "no_gain" and told == []


def test_a_link_that_drops_as_a_go_is_given_up(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, told = given_up(lab, monkeypatch, in_play(lab))

    def gone(*a: object) -> frozenset[tuple[str, int]]:
        raise EmulatorError("gone")

    monkeypatch.setattr(episode, "moves_here", gone)
    while r.step():
        pass
    assert r.finish().ended_by == "disconnected" and told == []


def test_each_dead_screen_of_a_go_is_met_by_its_picture(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    """The first is no end in the goes before, the second is: the go ends there."""
    shown = [MAP]
    screens = DeadScreens()
    for _ in range(SURE):
        a_go_of(screens)
    monkeypatch.setattr(EpisodeRunner, "_shown", lambda self: shown[-1])
    r = go(lab, monkeypatch, screens)
    while r.unsticks < 1:
        assert r.step()
    assert screens.has_met(MAP) and not screens.has_met(OVER)
    shown.append(OVER)
    while r.step():
        pass
    assert r.unsticks == 1 and r.finish().ended_by == "stuck"


def test_the_picture_is_the_last_one_looked_at_or_asked_for(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = lab.runner()
    r.begin()
    assert r._shown() == lab.connection.call(lambda a: a.capture_frame())
    r._last_seen = MAP
    assert r._shown() is MAP
    r.finish()
    r.begin()
    assert r._last_seen is None  # of the go before

    def none(*a: object) -> Frame:
        raise EmulatorError("no screen")

    monkeypatch.setattr(lab.adapter, "capture_frame", none)
    assert r._shown() is None


def test_a_go_that_looks_keeps_the_picture(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    player = find_player_in_game(lab.connection, ["up", "down", "left", "right"])
    assert player is not None
    r = lab.runner(watch=ScreenWatch(player), look_every=2)
    lab.agent.script.extend([lab.move("right")] * 10)
    r.begin()
    steps(r, 3)  # the third is one it looks at
    shown = lab.connection.call(lambda a: a.capture_frame())
    monkeypatch.setattr(lab.adapter, "capture_frame", lambda: pytest.fail("asked"))
    assert r._shown() == shown
    steps(r, 2)
    assert r._shown() != shown


def test_what_a_runner_takes(lab: Lab) -> None:
    with pytest.raises(ConfigurationError, match="dead_screens"):
        lab.runner(dead_screens=3)


# ------------------------------------------------------------ the service


def test_the_service_keeps_a_count_per_game(
    training_lab: in_training.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[dict[str, object]] = []
    real = module.EpisodeRunner

    def building(*args: object, **kw: object) -> object:
        made.append(kw)
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "EpisodeRunner", building)
    t = training_lab.training()
    for _ in range(2):
        training_lab.connect()
        t.start(Mode.INDEPENDENT)
        assert t.step()
        t.stop()
        training_lab.connection.disconnect()
    counts = [kw["dead_screens"] for kw in made]
    assert all(isinstance(c, DeadScreens) for c in counts)
    assert counts[0] is not counts[-1]
