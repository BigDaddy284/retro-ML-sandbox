"""T-1165: a life count guess tells the game over only where the game shows a dead screen.

On Boss's PC (13 Dec) every go that ended "by game over" and was looked at, seven in
four games of nine, was still in play. The values were counters that run down by one
to nought and start again from their top (0 to 23, 0 to 5, 0 to 3, 0 to 255), which
is what a count of lives does when the last life goes (T-1050). Now such a sign on a
guess of the AI's own is put to the game first: only on a dead screen is the game
over. A dead screen shown since the count last fell says so beforehand.
"""

from __future__ import annotations

import logging
from itertools import pairwise

import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_hopper import DYING, GAME_OVER, LAYOUT
from retro_ai_lab.services import DiscoveryUpdated
from retro_ai_lab.training import episode as module
from retro_ai_lab.training.earned import Still
from retro_ai_lab.training.episode import EpisodeSignals
from retro_ai_lab.training.route import WAKE
from retro_ai_lab.understanding import VariableKind
from retro_ai_lab.understanding.events import EventKind, GameEvent
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import FRAMES, Lab, steps
from tests.unit.training.test_wake_press_in_the_way import planted_waking, waking

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
GUESS, OTHER = "ram:20", "ram:54"
NAME, OTHER_NAME = "Lives at ram[20]", "Lives at ram[54]"
BELOW = "it fell below nought, so every life is lost"
ANEW = "it was set back to what it was when the go began"
NOT_OVER = "this is no dead screen, the game plays on"
LIVES_NAME = f"Lives at ram[{LAYOUT.lives}]"  # the practice game's count, as the lab names it
STILL = 5  # steps of nothing changing before the screen counts as standing still


def tell(bus: EventBus, *events: GameEvent) -> None:
    bus.publish(DiscoveryUpdated((), (), tuple(events), ()))


def change(value: str, before: int, after: int, *, frame: int = 7) -> GameEvent:
    """A life count guess changing, as the detector tells it."""
    kind = EventKind.SETBACK if after < before else EventKind.RECOVERY
    return GameEvent(kind, frame, value, "", before, after)


def reads(bus: EventBus, value: str, *values: int) -> None:
    """The value reads each of ``values`` in turn, one update each."""
    for before, after in pairwise(values):
        tell(bus, change(value, before, after))


@pytest.fixture
def bus() -> EventBus:
    return EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))


def a_go(bus: EventBus, *, guessed: bool = True, ask: bool = True) -> EpisodeSignals:
    """A go's signals with two life counts read, the AI's own guesses or a person's,
    and the game asked first about a sign of the game being over, or not."""
    made = EpisodeSignals(bus)
    made.watch_setbacks(frozenset({GUESS, OTHER}))
    made.watch_lives({GUESS: NAME, OTHER: OTHER_NAME}, guessed=guessed)
    made.ask_first(ask)
    made.start()
    return made


def taken(signals: EpisodeSignals) -> tuple[int, int, bool]:
    """Restarts and lives lost since last asked, and whether the count told them all."""
    _, restarts = signals.take()
    return restarts, signals.take_setbacks(), signals.over


# ------------------------------------------------------------ the sign waits


@pytest.mark.parametrize("top", [3, 23, 255])
def test_below_nought_on_a_guess_waits_for_the_game_to_be_asked(bus: EventBus, top: int) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0)
    assert not signals.waiting
    reads(bus, GUESS, 0, top)
    assert signals.waiting
    assert taken(signals) == (0, 2, False) and signals.last_reset == ""


def test_set_anew_on_a_guess_waits_too(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 5, 4, 3, 5)
    assert signals.waiting and taken(signals) == (0, 2, False)


# ------------------------------------------------------------ the game plays on


def test_in_play_it_is_no_game_over_and_the_value_is_read_no_more(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 23)
    with caplog.at_level(logging.INFO, logger=LOG):
        signals.settle(False)
    assert not signals.waiting and taken(signals) == (0, 2, False)
    said = [r.getMessage() for r in caplog.records if NOT_OVER in r.getMessage()]
    assert len(said) == 1 and said[0].startswith(f"{NAME} went from 0 to 23, which a count")
    # The counter goes round again, and a dead screen comes: nothing is read of it.
    reads(bus, GUESS, 23, 22, 21)
    signals.dead_screen()
    reads(bus, GUESS, 21, 2)
    assert not signals.waiting and taken(signals)[0] == 0
    assert signals.last_reset == ""


def test_the_other_guess_is_still_read(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 23)
    signals.settle(False)
    reads(bus, OTHER, 1, 0, 255)
    assert signals.waiting
    signals.settle(True)
    assert taken(signals) == (1, 4, True)
    assert signals.last_reset == f"{OTHER_NAME} went from 0 to 255: {BELOW} (frame 7)"


# ------------------------------------------------------------ a dead screen


def test_on_a_dead_screen_the_game_is_over_as_it_was(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 255)
    signals.settle(True)
    # The restart, told by the count, and the last life counted with it (T-1053).
    assert not signals.waiting and taken(signals) == (1, 3, True)
    assert signals.last_reset == f"{NAME} went from 0 to 255: {BELOW} (frame 7)"
    assert signals.last_reset_ids == ()


def test_set_anew_on_a_dead_screen_counts_no_life(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 5, 4, 3)
    assert taken(signals) == (0, 2, False)
    reads(bus, GUESS, 3, 5)
    signals.settle(True)
    assert taken(signals) == (1, 0, True)
    assert signals.last_reset == f"{NAME} went from 3 to 5: {ANEW} (frame 7)"


def test_a_life_told_as_a_fall_already_is_not_counted_twice(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0)
    assert taken(signals) == (0, 2, False)
    tell(bus, GameEvent(EventKind.SETBACK, 7, GUESS, "", 0, 255))  # told as a fall
    signals.settle(True)
    assert taken(signals) == (1, 1, True)


def test_two_signs_waiting_are_settled_together(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, OTHER, 1, 0, 9)
    reads(bus, GUESS, 2, 1, 0, 255)
    signals.settle(True)
    assert taken(signals) == (2, 5, True)
    # The reason is the last one counted: the values in their order.
    assert signals.last_reset.startswith(f"{OTHER_NAME} went from 0 to 9")


def test_with_the_detectors_restart_its_reason_stands(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0)
    home = GameEvent(EventKind.RESET, 9, None, "Progress went back to its starting value.")
    tell(bus, home, change(GUESS, 0, 255))
    assert signals.waiting
    signals.settle(True)
    restarts, _, over = taken(signals)
    assert (restarts, over) == (2, False)
    assert signals.last_reset == "Progress went back to its starting value. (frame 9)"


# ------------------------------------------------------------ a dead screen shown before


def test_after_a_dead_screen_the_sign_counts_at_once(bus: EventBus) -> None:
    # The game over, its dead screen, and only the new game sets the count anew.
    signals = a_go(bus)
    reads(bus, GUESS, 3, 2, 1, 0)
    signals.dead_screen()
    reads(bus, GUESS, 0, 3)
    assert not signals.waiting and taken(signals) == (1, 3, True)
    assert signals.last_reset == f"{NAME} went from 0 to 3: {ANEW} (frame 7)"


def test_a_fall_by_one_after_the_dead_screen_needs_a_new_one(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 3, 2)
    signals.dead_screen()
    reads(bus, GUESS, 2, 1)  # the game went on: that dead screen was not its end
    reads(bus, GUESS, 1, 3)
    assert signals.waiting and taken(signals) == (0, 2, False)


def test_a_rise_by_one_after_the_dead_screen_does_not(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 5, 4, 3, 2)
    signals.dead_screen()
    reads(bus, GUESS, 2, 3)  # a life given: the dead screen is still the last thing shown
    reads(bus, GUESS, 3, 5)
    assert not signals.waiting and taken(signals) == (1, 3, True)


def test_a_dead_screen_is_for_every_count_read(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0)
    reads(bus, OTHER, 5, 4, 3)
    signals.dead_screen()
    reads(bus, OTHER, 3, 5)
    assert not signals.waiting and taken(signals)[0] == 1
    reads(bus, GUESS, 0, 2)
    assert not signals.waiting and taken(signals)[0] == 1


# ------------------------------------------------------------ whose value, and who asks


def test_a_persons_value_is_read_as_before(bus: EventBus) -> None:
    signals = a_go(bus, guessed=False)
    reads(bus, GUESS, 2, 1, 0, 255)
    assert not signals.waiting and taken(signals) == (1, 3, True)
    reads(bus, GUESS, 255, 2)
    assert not signals.waiting and taken(signals) == (1, 1, True)


def test_where_the_game_cannot_be_asked_a_guess_is_read_as_before(bus: EventBus) -> None:
    signals = a_go(bus, ask=False)
    reads(bus, GUESS, 2, 1, 0, 23)
    assert not signals.waiting and taken(signals) == (1, 3, True)
    assert not EpisodeSignals(bus).waiting  # (and nobody asks unless told to)


# ------------------------------------------------------------ a new go


def test_a_new_go_has_nothing_waiting(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 255)
    assert signals.waiting
    signals.start()
    assert not signals.waiting
    signals.settle(True)  # (nothing to settle)
    assert taken(signals) == (0, 0, False)


def test_a_go_put_back_has_nothing_waiting(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 2, 1, 0, 255)
    signals.forget_falls()
    assert not signals.waiting
    # What it read of the count is read afresh: a dead screen before the falls that
    # follow is not theirs.
    signals.dead_screen()
    reads(bus, GUESS, 3, 2, 1, 3)
    assert signals.waiting


# ------------------------------------------------------------ the runner


class Asked(list[Still]):
    """Each answer of the game to "is this a dead screen" (no press tried)."""


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    answers = Asked()
    ask = module.still_screen

    def asking(connection: object, **kw: object) -> Still:
        answer = ask(connection, **kw)  # type: ignore[arg-type]
        if not kw.get("press"):
            answers.append(answer)
        return answer

    monkeypatch.setattr(module, "still_screen", asking)
    return answers


def the_count(lab: Lab) -> str:
    best = lab.knowledge.best(VariableKind.LIVES)
    assert best is not None
    return best.id


def counter(lab: Lab, *values: int) -> None:
    """The AI's life count guess reads each of ``values`` in turn, as the detector
    would tell it of a value that is something else."""
    count = the_count(lab)
    for before, after in pairwise(values):
        tell(lab.bus, change(count, before, after, frame=lab.observation.frame))


def game_over(lab: Lab) -> None:
    """The practice game on its dead screen: only Start gets it going."""
    lab.game._ram[LAYOUT.mode] = GAME_OVER


def walking(lab: Lab, r: module.EpisodeRunner, count: int) -> None:
    lab.agent.script.extend([lab.move("right")] * count)
    steps(r, count)


def test_a_counter_going_round_in_play_does_not_end_the_go(
    lab: Lab, asked: Asked, caplog: pytest.LogCaptureFixture
) -> None:
    lab.teach()
    r = lab.runner(max_steps=30, unstick_after=None, ask_still=True)
    r.begin()
    walking(lab, r, 3)
    counter(lab, 2, 1, 0, 23)
    frame, x = lab.observation.frame, lab.game.state.x
    with caplog.at_level(logging.INFO, logger=LOG):
        walking(lab, r, 1)
    # Asked once, off the record: the game listens, and is where it would have been.
    assert asked == [Still(True)]
    assert lab.observation.frame == frame + FRAMES and lab.game.state.x > x
    assert len([m for m in caplog.messages if NOT_OVER in m]) == 1
    counter(lab, 23, 22, 0, 23)  # round again: not read, not asked
    while r.step():
        pass
    assert len(asked) == 1
    result = r.finish()
    assert result.ended_by == "max_steps" and r.last_reset == ""


def test_without_asking_the_same_counter_ends_the_go_as_before(lab: Lab, asked: Asked) -> None:
    lab.teach()
    r = lab.runner(max_steps=30, unstick_after=None)
    r.begin()
    walking(lab, r, 3)
    counter(lab, 2, 1, 0, 23)
    lab.agent.script.append(lab.move("right"))
    assert not r.step()
    assert asked == [] and r.finish().ended_by == "game_over"
    assert r.last_reset.startswith(f"{LIVES_NAME} went from 0 to 23: {BELOW}")


def test_on_the_games_dead_screen_the_go_ends_by_game_over_at_that_step(
    lab: Lab, asked: Asked
) -> None:
    lab.teach()
    r = lab.runner(max_steps=30, unstick_after=None, ask_still=True)
    r.begin()
    walking(lab, r, 3)
    counter(lab, 2, 1, 0, 255)
    game_over(lab)
    lab.agent.script.append(lab.move("right"))
    assert not r.step()
    assert asked == [Still(False, None)] and asked[0].dead
    result = r.finish()
    assert (result.ended_by, result.steps) == ("game_over", 4)
    assert r.last_reset.startswith(f"{LIVES_NAME} went from 0 to 255: {BELOW}")


def test_a_game_only_taking_its_time_is_not_over(lab: Lab, asked: Asked) -> None:
    # The sign in the pause after a lost life: the buttons do nothing now, and work
    # again by themselves. No dead screen.
    lab.teach()
    r = lab.runner(max_steps=30, unstick_after=None, ask_still=True)
    r.begin()
    walking(lab, r, 3)
    counter(lab, 2, 1, 0, 23)
    lab.game._ram[LAYOUT.mode] = DYING
    lab.game._ram[LAYOUT.dying] = 40
    lab.agent.script.append(lab.move("right"))
    assert r.step()
    assert len(asked) == 1 and asked[0].comes_back and not asked[0].dead
    assert lab.game._ram[LAYOUT.dying] == 40 - FRAMES  # (the game is where it was)
    r.finish()


def test_a_dead_screen_woken_and_then_the_count_set_anew_is_the_game_over(
    lab: Lab, asked: Asked
) -> None:
    r, _, _ = waking(lab, ask_still=True)
    r.begin()
    walking(lab, r, 2)
    counter(lab, 3, 2, 1)
    game_over(lab)
    lab.agent.script.extend([lab.move("right")] * (STILL + 4))
    steps(r, STILL + 1)  # nothing changes, the game says it is a dead screen: Start
    assert r.unsticks == 1 and not lab.game.state.game_over
    counter(lab, 1, 3)  # the new game gives the lives anew
    assert not r.step()
    assert asked == []  # nothing to ask: the dead screen was shown
    assert r.finish().ended_by == "game_over"
    assert r.last_reset.startswith(f"{LIVES_NAME} went from 1 to 3: {ANEW}")


def test_a_wake_press_the_way_remembers_was_a_dead_screen_too(lab: Lab, asked: Asked) -> None:
    r, route, harness = waking(lab, ask_still=True)
    right = lab.move("right")
    way = (right, right, WAKE, right, right)
    planted_waking(route, harness, way)
    r.begin()
    steps(r, 2)
    counter(lab, 3, 2, 1)
    steps(r, 1)  # the wake press, played as the way remembers it
    assert r.unsticks == 1
    counter(lab, 1, 3)
    assert not r.step()
    assert asked == [] and r.finish().ended_by == "game_over"


def test_a_dropped_link_while_asking_ends_the_go_disconnected(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.teach()
    r = lab.runner(max_steps=30, unstick_after=None, ask_still=True)
    r.begin()
    walking(lab, r, 3)
    counter(lab, 2, 1, 0, 23)

    def dropped(*args: object, **kw: object) -> Still:
        raise EmulatorError("The emulator stopped responding.")

    monkeypatch.setattr(module, "still_screen", dropped)
    lab.agent.script.append(lab.move("right"))
    assert not r.step()
    assert r.finish().ended_by == "disconnected"


def test_the_runner_tells_its_signals_whether_to_ask(lab: Lab) -> None:
    lab.teach()
    assert lab.runner(ask_still=True)._signals._ask_first is True  # type: ignore[attr-defined]
    assert lab.runner()._signals._ask_first is False  # type: ignore[attr-defined]
