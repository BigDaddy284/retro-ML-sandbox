"""T-1171: a sign of the game being over that was put off is believed once the game
stops being played.

On Boss's PC (16 Dec) Bomberman's last life read "Lives at ram[104] went from 0 to
255". The AI asked the game in that step, the level was still on the screen and
moving, so "the game plays on" and the value was read no more: the go ran on over
GAME OVER and the title with that life uncounted. Now the sign is kept while the
value does not change again, and the first standstill that is dead or is not play
says the game is over after all.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training import episode as module
from retro_ai_lab.training.earned import Still
from tests.unit.training import test_game_over_needs_a_dead_screen as needs
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_game_over_needs_a_dead_screen import (
    BELOW,
    GUESS,
    LIVES_NAME,
    NAME,
    NOT_OVER,
    OTHER,
    OTHER_NAME,
    a_go,
    counter,
    game_over,
    reads,
    taken,
)
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_not_play_ends_the_go import NOT_PLAY_ASKS, WALKED, K, walking
from tests.unit.training.test_still_screen_asked import NOTHING, PAUSES, Console, console
from tests.unit.training.test_wake_press_in_the_way import waking

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
bus = needs.bus

__all__ = ["bus"]

LOG = "retro_ai_lab.training.episode"
DEAD = "does not listen to its buttons"
NOT_PLAY = "answers its buttons, but not as it does where the go began"


class Asked(list[tuple[tuple[str, ...], Still]]):
    """Each question asked of the game from now on: the press tried and the answer."""


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    questions = Asked()
    ask = module.still_screen

    def asking(connection: object, **kw: object) -> Still:
        answer = ask(connection, **kw)  # type: ignore[arg-type]
        questions.append((tuple(kw.get("press", ())), answer))  # type: ignore[arg-type]
        return answer

    monkeypatch.setattr(module, "still_screen", asking)
    return questions


def after_all(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if "So that was the last life going" in m]


# ------------------------------------------------------------ the signals


def test_a_sign_the_game_played_on_after_is_put_off(bus: EventBus) -> None:
    signals = a_go(bus)
    assert not signals.put_off
    reads(bus, GUESS, 2, 1, 0, 255)
    assert signals.waiting and not signals.put_off
    signals.settle(False)
    assert signals.put_off and not signals.waiting
    assert taken(signals) == (0, 2, False) and signals.last_reset == ""


def test_put_off_it_counts_after_all_as_it_would_have(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 255)
    signals.settle(False)
    assert taken(signals) == (0, 2, False)
    with caplog.at_level(logging.INFO, logger=LOG):
        assert signals.over_after_all(DEAD) is True
    # The restart, told by the count, and the last life counted with it.
    assert taken(signals) == (1, 1, True)
    assert signals.last_reset == f"{NAME} went from 0 to 255: {BELOW} (frame 7)"
    assert after_all(caplog) == [
        f"{NAME} went from 0 to 255 earlier in this go, and the game, asked then, still "
        f"played on. That value has not changed since, and now the game {DEAD}. So that "
        "was the last life going: the game is over, and the go ends."
    ]
    # Once: nothing is put off any more, and the value stays unread.
    assert not signals.put_off and signals.over_after_all(DEAD) is False
    assert taken(signals)[:2] == (0, 0) and len(after_all(caplog)) == 1
    reads(bus, GUESS, 255, 254, 0, 255)
    assert not signals.waiting and not signals.put_off


def test_with_nothing_put_off_nothing_is_over(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0)
    assert signals.over_after_all(NOT_PLAY) is False
    assert taken(signals) == (0, 2, False)
    # A sign still waiting to be asked about is not one put off.
    reads(bus, GUESS, 0, 255)
    assert signals.waiting and signals.over_after_all(NOT_PLAY) is False
    assert signals.waiting and taken(signals)[0] == 0


@pytest.mark.parametrize("then", [(23, 22), (23, 24), (23, 0)])
def test_a_value_that_changes_again_was_a_counter(bus: EventBus, then: tuple[int, int]) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 23)
    signals.settle(False)
    assert signals.put_off
    reads(bus, GUESS, *then)
    assert not signals.put_off and signals.over_after_all(DEAD) is False
    assert taken(signals)[0] == 0 and signals.last_reset == ""


def test_another_value_changing_leaves_the_sign(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 255)
    signals.settle(False)
    reads(bus, OTHER, 5, 4, 3)
    assert signals.put_off and signals.over_after_all(DEAD) is True
    assert signals.last_reset.startswith(f"{NAME} went from 0 to 255")


def test_two_signs_put_off_both_count(bus: EventBus, caplog: pytest.LogCaptureFixture) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 255)
    reads(bus, OTHER, 1, 0, 3)
    signals.settle(False)
    with caplog.at_level(logging.INFO, logger=LOG):
        assert signals.over_after_all(NOT_PLAY)
    assert taken(signals)[0] == 2
    assert [m.split(" went")[0] for m in after_all(caplog)] == [NAME, OTHER_NAME]


def test_a_life_already_told_as_a_fall_is_not_counted_again(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 5, 4, 3, 5)  # set anew: no life with it
    signals.settle(False)
    assert taken(signals) == (0, 2, False)
    assert signals.over_after_all(DEAD)
    assert taken(signals) == (1, 0, True)


def test_a_new_go_and_a_go_put_back_have_nothing_put_off(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 255)
    signals.settle(False)
    signals.forget_falls()  # the go was put back
    assert not signals.put_off
    reads(bus, GUESS, 2, 1, 0, 255)
    signals.settle(False)
    assert signals.put_off
    signals.stop()
    signals.start()  # the next go
    assert not signals.put_off and signals.over_after_all(DEAD) is False


@pytest.mark.parametrize("guessed, ask", [(False, True), (True, False)])
def test_a_persons_value_and_a_go_that_cannot_ask_put_nothing_off(
    bus: EventBus, guessed: bool, ask: bool
) -> None:
    signals = a_go(bus, guessed=guessed, ask=ask)
    reads(bus, GUESS, 2, 1, 0, 255)
    # Counted at once, as before: nothing waits and nothing is put off.
    assert not signals.waiting and not signals.put_off
    assert taken(signals)[0] == 1


# ------------------------------------------------------------ in training


def out_of_lives_in_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, start: str = NOTHING, **kw: object
) -> tuple[EpisodeRunner, Console, list[str]]:
    """A go that walks ``WALKED`` steps; on the way its life count runs out and goes
    below nought, the game still in play: asked, it plays on, and the sign is put off."""
    kw.setdefault("unstick_buttons", ())
    r, _, _ = waking(lab, unstick_after=K, ask_still=True, max_steps=380, **kw)
    box = console(lab, monkeypatch, start)
    said: list[str] = []
    walking(lab)
    r.begin()
    steps(r, WALKED - 2)
    counter(lab, 2, 1, 0, 255)
    steps(r, 2)
    assert r._same_state == 0 and r._signals.put_off
    return r, box, said


def played_out(r: EpisodeRunner) -> int:
    played = 0
    while r.step():
        played += 1
    return played


def test_with_no_wake_button_a_menu_after_the_last_life_is_the_game_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    asked.clear()
    box.menu = True
    with caplog.at_level(logging.INFO, logger=LOG):
        played = played_out(r)
    # At the first ask on the menu, not the third (T-1170).
    assert NOT_PLAY_ASKS > 1 and played == K and len(asked) == 1
    assert after_all(caplog) == [
        f"{LIVES_NAME} went from 0 to 255 earlier in this go, and the game, asked then, "
        f"still played on. That value has not changed since, and now the game {NOT_PLAY}. "
        "So that was the last life going: the game is over, and the go ends."
    ]
    assert not [m for m in caplog.messages if "This is a screen that is not play" in m]
    result = r.finish()
    assert result.ended_by == "game_over"
    assert r.last_reset.startswith(f"{LIVES_NAME} went from 0 to 255: {BELOW}")


def test_a_counter_that_went_on_round_leaves_the_menu_to_the_third_ask(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked
) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch)
    counter(lab, 255, 254)
    box.menu = True
    assert played_out(r) == NOT_PLAY_ASKS * K
    assert r.finish().ended_by == "stuck"


def test_standing_still_in_play_after_the_sign_plays_on(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, _, _ = out_of_lives_in_play(lab, monkeypatch)
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * 300)
    asked.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        steps(r, 8 * K)
    assert len(asked) >= 4 and not after_all(caplog)
    assert r._signals.put_off and r.finish().ended_by == "stopped"


def test_with_a_wake_button_the_dead_screen_after_the_last_life_is_the_game_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, _, _ = out_of_lives_in_play(lab, monkeypatch, unstick_buttons=("start",))
    game_over(lab)
    asked.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        played = played_out(r)
    assert len(asked) == 1 and asked[0][1].dead
    assert played <= K + 2 and r.unsticks <= 1
    (said,) = after_all(caplog)
    assert f"now the game {DEAD}." in said
    assert r.finish().ended_by == "game_over"


def test_with_a_wake_button_a_menu_after_the_last_life_is_the_game_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, box, _ = out_of_lives_in_play(lab, monkeypatch, unstick_buttons=("start",))
    box.menu = True
    asked.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        played = played_out(r)
    assert len(asked) == 1 and asked[0][1].listens and played <= K + 2
    (said,) = after_all(caplog)
    assert f"now the game {NOT_PLAY}." in said
    assert r.finish().ended_by == "game_over"


def test_with_a_wake_button_that_would_pause_standing_in_play_plays_on(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    r, _, _ = out_of_lives_in_play(lab, monkeypatch, PAUSES, unstick_buttons=("start",))
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * 300)
    asked.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        steps(r, 8 * K)
    assert len(asked) >= 4 and asked[0][1].pauses
    assert not after_all(caplog) and r.unsticks == 0
    assert r._signals.put_off and r.finish().ended_by == "stopped"


def test_a_go_that_does_not_ask_reads_the_count_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _, _ = waking(lab, unstick_buttons=(), unstick_after=K, max_steps=380)
    console(lab, monkeypatch, NOTHING)
    walking(lab)
    r.begin()
    steps(r, 10)
    counter(lab, 2, 1, 0, 255)
    assert not r.step()  # the game over at once, in play, as it was before T-1165
    assert r.finish().ended_by == "game_over"
    assert not r._signals.put_off


def test_the_log_of_the_first_answer_is_as_it_was(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=LOG):
        out_of_lives_in_play(lab, monkeypatch)
    (said,) = [m for m in caplog.messages if NOT_OVER in m]
    assert said.endswith("that value is not read for it again in this go.")
    assert module.NOT_PLAY_ASKS == NOT_PLAY_ASKS
