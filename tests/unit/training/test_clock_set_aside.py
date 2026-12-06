"""T-1128: a clock both questions say is no life count is set aside for the go.

On Boss's PC (6 Dec, T-1127's build) Batman played stage 1-1 and the AI counted 16
lives lost where Batman never died. Three of its guesses were clocks: ram[1607] fell
one every 24 steps, wram[7550] and wram[7838] one every 4. Each time, the game said
the value fell at the same steps whatever was played, and that the player could still
play just before it, and the next fall was counted as a life lost all the same, until
the AI's review dropped the guess, up to 48 seconds later. A life count falls as the
play goes wrong and as the controls go: a value the game answers both ways about is
set aside for the rest of the go, as a life count guess that falls by more than one
is (T-1125).
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.services import DiscoveryUpdated
from retro_ai_lab.training import episode
from retro_ai_lab.training.earned import Control, Fall
from retro_ai_lab.understanding import VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_falls_asked import Asked, go, lives_of
from tests.unit.training.test_fell_anyway import COUNT, CountdownHopper
from tests.unit.training.test_going_back import SURE, Lab
from tests.unit.training.test_jumping_life_count import GUESS, HEALTH, NAME, a_go, reads

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
CLOCK = f"Countdown at ram[{COUNT}]"  # as the go names the lives it counts on
WHY = "fell at the same steps whatever was played, and the player could still play just before it"
LINE = (
    f"{{}} {WHY}: a life count does neither, so it is no count of lives. Its falls are not "
    "counted as lives lost for the rest of this go."
)


@pytest.fixture
def bus() -> EventBus:
    return EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))


def said(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOG]


# ------------------------------------------------------------ criterion 1


def test_a_guess_put_aside_counts_no_more(bus: EventBus, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    signals = a_go(bus)
    reads(bus, GUESS, 8, 7)
    assert signals.take_setbacks() == 1  # counted before it was asked about
    assert signals.take_falls() == (GUESS,) and signals.take_guess_falls() == (GUESS,)
    assert signals.put_aside(GUESS, WHY)
    assert signals.set_aside == (GUESS,)
    reads(bus, GUESS, 7, 6, 5)
    assert signals.take_setbacks() == 0
    assert signals.take_falls() == () and signals.take_guess_falls() == ()
    assert said(caplog) == [LINE.format(NAME)]
    assert not signals.put_aside(GUESS, WHY)  # once
    assert said(caplog) == [LINE.format(NAME)]
    # The next go counts afresh.
    signals.start()
    assert signals.set_aside == ()
    reads(bus, GUESS, 5, 4)
    assert signals.take_setbacks() == 1


def test_only_the_ais_own_life_count_guesses(bus: EventBus) -> None:
    signals = a_go(bus)
    assert not signals.put_aside(HEALTH, WHY)  # lives are not counted on it
    assert not signals.put_aside("ram:7", WHY)  # not watched at all
    assert signals.set_aside == ()
    theirs = a_go(EventBus(), guessed=False)
    assert not theirs.put_aside(GUESS, WHY)  # a person's value: never
    assert theirs.set_aside == ()


def test_a_restore_reads_afresh(bus: EventBus) -> None:
    signals = a_go(bus)
    signals.put_aside(GUESS, WHY)
    signals.forget_falls()  # the go put back: as T-1125's set-aside
    assert signals.set_aside == ()


# ------------------------------------------------------------ criterion 2


def countdown_go(lab: Lab, **kw: object):  # type: ignore[no-untyped-def]
    """The practice hopper with a clock in its memory, the AI's best lives guess (as
    Batman's were), and a go that stands still and asks both questions of the real
    discovery service."""
    countdown = CountdownHopper(0)
    lab.adapter._game = countdown
    lab.game = countdown
    lab.teach()
    clock = lab.knowledge.propose(
        "ram", COUNT, kind=VariableKind.LIVES, name="Countdown", evidence=[SURE[0]] * 2
    )
    lab.bus.publish(DiscoveryUpdated((clock,), (), (), ()))
    assert lives_of(lab).id == clock.id
    discovery = lab.discovery
    lab.agent.script.extend([lab.move()] * 45)
    kw.setdefault("fall_worth_asking", discovery.fall_worth_asking)
    kw.setdefault("fall_answered", discovery.fall_answered)
    kw.setdefault("control_worth_asking", discovery.control_worth_asking)
    kw.setdefault("control_answered", discovery.control_answered)
    return go(lab, None, **kw), clock


def test_a_clock_both_questions_answer_against_is_counted_once(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, _ = countdown_go(lab)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab"):
        for _ in range(45):
            assert r.step()
    assert lab.game.state.lives == toy_hopper.START_LIVES
    # It ticked at steps 10, 20, 30 and 40: the first was counted and asked about, and
    # the clock set aside; the rest were not counted.
    result = r.finish()
    assert result.setbacks == 1 and result.first_setback_step == 10
    lines = said(caplog)
    assert lines.count(LINE.format(CLOCK)) == 1
    asked = [line for line in lines if "asked the game" in line]
    assert len(asked) == 1 and "it fell at the same steps every time" in asked[0]


def test_not_where_the_controls_went(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The game says the controls went just before each fall, as they do when a life
    goes: the falls are counted, every one, as before."""
    monkeypatch.setattr(episode, "control_at_fall", lambda *a, **kw: Control(False, 8))
    r, _ = countdown_go(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(45):
            assert r.step()
    assert r.finish().setbacks == 4
    assert LINE.format(CLOCK) not in said(caplog)


def test_not_where_the_play_made_it_fall(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The game says another move made it fall elsewhere or not at all: the play's.
    Counted, every one, as before."""
    Asked(monkeypatch, lab, Fall(False, 1))
    r, _ = countdown_go(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(45):
            assert r.step()
    assert r.finish().setbacks == 4
    assert LINE.format(CLOCK) not in said(caplog)


def test_not_where_only_one_question_is_asked(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    """No one to ask about the controls: as before T-1128."""
    r, _ = countdown_go(lab, control_worth_asking=None, control_answered=None)
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(45):
            assert r.step()
    assert r.finish().setbacks == 4
    assert LINE.format(CLOCK) not in said(caplog)


def test_each_fall_by_its_own_answers(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Still playing before the first tick, which the play made; the controls gone
    before the second, which came whatever was played: neither tick has both answers
    against it, and nothing is set aside."""
    controls = iter([Control(True, None), Control(False, 8)] * 2)
    falls = iter([Fall(False, 1), Fall(True, 15)] * 2)
    monkeypatch.setattr(episode, "control_at_fall", lambda *a, **kw: next(controls))
    Asked(monkeypatch, lab, lambda value: next(falls))
    r, _ = countdown_go(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(25):
            assert r.step()
    assert r.signals.set_aside == ()
    assert r.finish().setbacks == 2
    assert LINE.format(CLOCK) not in said(caplog)
