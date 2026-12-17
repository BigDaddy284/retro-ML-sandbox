"""T-1175: a game over that was put off is asked about again while the screen keeps
moving.

T-1171 believes a life count that ran out once the game stops being played, and finds
that out where nothing the AI sees changes for long enough to ask. On Boss's PC
(17 Dec) Bomberman's title moved what the AI sees every 64 steps and Arkanoid's demo
every 30 or so: in 600 steps after the last life the game was asked once, at the very
end, or never. With a sign put off the go now asks every ``OVER_ASK_EVERY`` steps.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training import episode as module
from retro_ai_lab.training.episode import OVER_ASK_EVERY, OVER_ASKS_MOST, OVER_NOES
from tests.unit.training import test_game_over_needs_a_dead_screen as needs
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_game_over_after_all import (
    DEAD,
    LOG,
    NOT_PLAY,
    after_all,
    out_of_lives_in_play,
)
from tests.unit.training.test_game_over_needs_a_dead_screen import LIVES_NAME, counter
from tests.unit.training.test_going_back import LAYOUT, Lab
from tests.unit.training.test_not_play_ends_the_go import WALKED, K, walking
from tests.unit.training.test_still_screen_asked import NOTHING, console
from tests.unit.training.test_wake_press_in_the_way import waking

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
bus = needs.bus

__all__ = ["bus"]

EVERY = OVER_ASK_EVERY


class Asks(list[int]):
    """The steps at which the runner asked what the buttons move, from now on."""


def asking(r: EpisodeRunner, monkeypatch: pytest.MonkeyPatch) -> Asks:
    asks = Asks()
    real = module.moves_here

    def moves(*a: object, **kw: object) -> frozenset[tuple[str, int]]:
        asks.append(r._steps)
        return real(*a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "moves_here", moves)
    return asks


def moving(r: EpisodeRunner, lab: Lab, count: int) -> int:
    """Up to ``count`` steps during which what the AI sees keeps changing, whatever
    the game does (a title's cycle, a demo): the steps played."""
    played = 0
    for _ in range(count):
        lab.game._ram[LAYOUT.x_low] = (lab.game._ram[LAYOUT.x_low] + 16) & 0xFF
        if not r.step():
            break
        played += 1
        assert r._same_state < K  # no standstill long enough: nothing else asks
    return played


def playing(r: EpisodeRunner, count: int) -> None:
    """``count`` steps of the walk, the game in play."""
    for _ in range(count):
        assert r.step()


def test_a_menu_that_keeps_moving_after_the_last_life_is_the_game_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert (EVERY, OVER_NOES) == (40, 3) and K < EVERY
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    since = r._over_since
    assert since is not None and since <= r._steps
    asks = asking(r, monkeypatch)
    box.menu = True
    with caplog.at_level(logging.INFO, logger=LOG):
        played = moving(r, lab, 300)
    # Asked at 40, 80 and 120 steps after the sign (the first time, the start is noted
    # too), and the go ends in the step of the third answer.
    assert sorted(set(asks)) == [since + EVERY, since + 2 * EVERY, since + 3 * EVERY]
    assert len(asks) == OVER_NOES + 1
    assert r._steps == since + 3 * EVERY + 1 and played < 3 * EVERY
    assert after_all(caplog) == [
        f"{LIVES_NAME} went from 0 to 255 earlier in this go, and the game, asked then, "
        f"still played on. That value has not changed since, and now the game {NOT_PLAY}. "
        "So that was the last life going: the game is over, and the go ends."
    ]
    result = r.finish()
    # Two lives counted as the count fell, and the last with the game over.
    assert result.ended_by == "game_over" and result.setbacks == 3


def test_a_game_that_no_longer_listens_is_the_game_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    box.paused = True  # nothing answers the pad, as in a demo
    with caplog.at_level(logging.INFO, logger=LOG):
        played = moving(r, lab, 300)
    assert played < 3 * EVERY and r._steps == r._over_since + 3 * EVERY + 1
    (said,) = after_all(caplog)
    assert f"now the game {DEAD}." in said
    assert r.finish().ended_by == "game_over"


def test_in_play_after_the_sign_it_is_asked_a_few_times_and_plays_on(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(module, "OVER_ASKS_MOST", 3)
    assert OVER_ASKS_MOST == 8
    r, _, _ = out_of_lives_in_play(lab, monkeypatch)
    since = r._over_since
    assert since is not None and since <= r._steps
    asks = asking(r, monkeypatch)
    with caplog.at_level(logging.INFO, logger=LOG):
        playing(r, 6 * EVERY)
    assert sorted(set(asks)) == [since + EVERY, since + 2 * EVERY, since + 3 * EVERY]
    assert not after_all(caplog) and r._signals.put_off
    assert (r._over_asked, r._over_noes) == (3, 0)
    assert r.finish().ended_by == "stopped"


def test_a_card_between_answers_for_is_no_game_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    since = r._over_since
    assert since is not None
    asks = asking(r, monkeypatch)

    def to_the_ask(menu: bool) -> None:
        """To the step of the next question, on the menu or in play."""
        box.menu = menu
        left = EVERY - (r._steps - since - 1) % EVERY
        if menu:
            assert moving(r, lab, left) == left
        else:
            playing(r, left)

    with caplog.at_level(logging.INFO, logger=LOG):
        to_the_ask(True)
        assert r._over_noes == 1
        to_the_ask(False)
        assert r._over_noes == 0  # played again: the count starts anew
        to_the_ask(True)
        to_the_ask(True)
        assert r._over_noes == OVER_NOES - 1
        to_the_ask(False)
        assert r._over_noes == 0
    assert r._over_asked == 5 and len(asks) == 6
    assert not after_all(caplog) and r.finish().ended_by == "stopped"


def test_a_sign_dropped_is_asked_about_no_more(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    asks = asking(r, monkeypatch)
    box.menu = True
    assert moving(r, lab, EVERY) == EVERY and len(asks) == 2 and r._over_noes == 1
    box.menu = False
    counter(lab, 255, 254)  # it went on round: a counter
    assert not r._signals.put_off
    playing(r, 3 * EVERY)
    assert len(asks) == 2 and (r._over_since, r._over_noes) == (None, 0)
    # The next go asks nothing until a sign is put off in it.
    r.finish()
    walking(lab)
    r.begin()
    assert (r._over_since, r._over_asked, r._over_noes) == (None, 0, 0)
    playing(r, EVERY + 5)
    assert len(asks) == 2


def test_with_nothing_put_off_nothing_is_asked(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, _, _ = waking(lab, unstick_buttons=(), unstick_after=K, ask_still=True, max_steps=380)
    box = console(lab, monkeypatch, NOTHING)
    walking(lab)
    r.begin()
    asks = asking(r, monkeypatch)
    playing(r, WALKED)
    box.menu = True  # not play, and no life count ran out: a card, a shop
    assert moving(r, lab, 4 * EVERY) == 4 * EVERY
    assert asks == [] and r.finish().ended_by == "stopped"


def test_with_the_starts_moves_unknown_nothing_is_asked(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    monkeypatch.setattr(r, "_start_noted_late", lambda: frozenset())
    asks = asking(r, monkeypatch)
    box.menu = True
    with caplog.at_level(logging.INFO, logger=LOG):
        assert moving(r, lab, 4 * EVERY) == 4 * EVERY
    assert asks == [] and not after_all(caplog) and r._over_asked == 0


def test_a_link_that_drops_while_asking_ends_the_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    box.menu = True
    assert moving(r, lab, EVERY) == EVERY  # the start noted, and one answer

    def dropped(*a: object, **kw: object) -> frozenset[tuple[str, int]]:
        raise EmulatorError("the link dropped")

    monkeypatch.setattr(module, "moves_here", dropped)
    assert moving(r, lab, 2 * EVERY) < EVERY
    assert r.finish().ended_by == "disconnected"
