"""T-1109: when a life goes, a go asks the game whether it went whatever was played.

On Boss's PC the AI counted a clock's ticks in Batman as lives lost, 16 or 17 a
go. T-1107 asks the game, T-1108 counts the answers; here a go asks, from the
oldest moment a search for the life would go back to, and the whole of it is
tried on the practice hopper with a countdown in its memory, through the real
services.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.services.discovery import FALLS_ANYWAY, DiscoveryUpdated
from retro_ai_lab.training import episode
from retro_ai_lab.training import service as module
from retro_ai_lab.training.earned import Fall
from retro_ai_lab.training.episode import (
    FALL_ON,
    NOW_SLOT,
    EpisodeRunner,
    EpisodeSignals,
)
from retro_ai_lab.training.moments import EVERY, Moments
from retro_ai_lab.training.records import Mode
from retro_ai_lab.understanding.events import EventKind, GameEvent
from retro_ai_lab.understanding.knowledge import Variable, VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_fell_anyway import COUNT, CountdownHopper
from tests.unit.training.test_going_back import DIED_AT, FRAMES, SURE, Lab
from tests.unit.training.test_last_chance_in_a_go import LOG, SIX, said
from tests.unit.training.test_rises_asked import SECONDS, Keeper
from tests.unit.training.test_rises_asked import go as going

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
training_lab = in_training.lab  # the same, with the training service (pytest fixture)

EARNED = Fall(False, 1)
ANYWAY = Fall(True, 15)


def setback(
    var_id: str | None, frame: int = 7, kind: EventKind = EventKind.SETBACK
) -> DiscoveryUpdated:
    return DiscoveryUpdated((), (), (GameEvent(kind, frame, var_id, "", 3, 2),), ())


class Asked:
    """Stands before ``fell_anyway`` in the runner: notes what each asking was given,
    and the game as it was. It answers what the test says; told nothing, it lets the
    game answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, lab: Lab, answer: object = "game") -> None:
        self.real = episode.fell_anyway
        self.lab = lab
        self.answer = answer
        self.calls: list[dict[str, object]] = []
        self.games: list[bytes] = []
        monkeypatch.setattr(episode, "fell_anyway", self)

    def __call__(
        self, connection: object, slot: str, length: int, space: object, **kw: object
    ) -> Fall | None:
        assert connection is self.lab.connection and space is self.lab.space
        self.calls.append({"slot": slot, "length": length, **kw})
        self.games.append(self.lab.game.snapshot())
        answer = self.answer
        if answer == "game":
            return self.real(connection, slot, length, space, **kw)  # type: ignore[arg-type]
        if callable(answer):
            answer = answer(kw["value"])
        if isinstance(answer, Exception):
            raise answer
        assert answer is None or isinstance(answer, Fall)
        return answer


def go(lab: Lab, keeper: Keeper | None, **kw: object) -> EpisodeRunner:
    """A go about to start that keeps moments, may search once, and asks ``keeper``
    about falls."""
    if keeper is not None:
        kw.update(fall_worth_asking=keeper.worth, fall_answered=keeper.answered)
    return going(lab, None, **kw)


def lives_of(lab: Lab) -> Variable:
    found = lab.knowledge.best(VariableKind.LIVES)
    assert found is not None
    return found


def test_the_signals_note_what_a_life_was_counted_on() -> None:
    bus = EventBus()
    signals = EpisodeSignals(bus)
    bus.publish(setback("a"))  # no go is running: nobody's
    signals.start()
    assert signals.take_falls() == ()
    # Every value's falls count while none is watched: each value once.
    for var_id in ("b", "a", "b"):
        bus.publish(setback(var_id))
    bus.publish(setback(None))  # a setback that names no value
    assert signals.take_falls() == ("b", "a")
    assert signals.take_falls() == ()  # taking clears them
    assert signals.take_setbacks() == 4
    # Watched: only the watched values' falls count, a person's DOWN too.
    signals.watch_setbacks(frozenset({"a", "p"}))
    bus.publish(setback("b"))
    bus.publish(setback("a"))
    bus.publish(setback("p", kind=EventKind.DOWN))
    assert signals.take_falls() == ("a", "p")
    # A new go starts with none, and none is noted once the go is over.
    bus.publish(setback("a"))
    signals.start()
    assert signals.take_falls() == ()
    signals.stop()
    bus.publish(setback("a"))
    assert signals.take_falls() == ()


def test_the_runner_asks_from_the_newest_moment(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert (FALL_ON, EVERY) == (45, 20)
    keeper = Keeper()
    asked = Asked(monkeypatch, lab, EARNED)
    seeking: list[bytes] = []
    real_seek = EpisodeRunner._seek

    def seek(self: EpisodeRunner) -> bool:
        seeking.append(lab.game.snapshot())
        return real_seek(self)

    monkeypatch.setattr(EpisodeRunner, "_seek", seek)
    r = go(lab, keeper)  # it walks right, and the life goes at the gap
    lives = lives_of(lab)
    for _ in range(DIED_AT - 1):
        assert r.step()
    assert asked.calls == [] and keeper.asked == []  # no life went: nothing asked
    with caplog.at_level(logging.INFO, logger=LOG):
        assert r.step()
    assert r.steps == DIED_AT and r.ways_sought == 1
    # Moments at steps 0 and 20: the newest is asked from, for the 16 steps since it
    # and three seconds more.
    assert asked.calls == [
        {
            "slot": SIX[1],
            "length": DIED_AT - EVERY + FALL_ON,
            "frames_per_step": FRAMES,
            "value": lives,
            "seconds": SECONDS,
        }
    ]
    assert keeper.asked == [lives.id] and keeper.told == [(lives.id, False)]
    # Before the search for a way past, and with the game as it was when it was asked.
    assert len(seeking) == 1 and seeking[0] == asked.games[0]
    assert lab.saved.count(NOW_SLOT) >= 1 and lab.loaded[0] == NOW_SLOT
    lines = [line for line in said(caplog) if "asked the game" in line]
    assert lines == [
        "Lives fell at step 36 and a life was counted. The AI asked the game: played again "
        "from 16 steps before with another move held, it fell at other steps or not at all "
        "(1 plays), so that life was the play's."
    ]
    r.finish()


def test_the_game_answers_and_is_put_back(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked = Asked(monkeypatch, lab)  # the game itself answers
    seeking: list[bytes] = []
    real_seek = EpisodeRunner._seek

    def seek(self: EpisodeRunner) -> bool:
        seeking.append(lab.game.snapshot())
        return real_seek(self)

    monkeypatch.setattr(EpisodeRunner, "_seek", seek)
    keeper = Keeper()
    r = go(lab, keeper)
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(DIED_AT):
            assert r.step()
    lives = lives_of(lab)
    assert keeper.told == [(lives.id, False)]
    assert seeking == asked.games  # where it was, all of it, its dice included
    lines = [line for line in said(caplog) if "asked the game" in line]
    assert len(lines) == 1 and lines[0].endswith("(1 plays), so that life was the play's.")
    r.finish()


def test_when_it_does_not_ask(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch, lab, EARNED)
    # Nobody to ask or to tell.
    r = go(lab, None)
    for _ in range(DIED_AT):
        assert r.step()
    assert r.ways_sought == 1 and asked.calls == []
    r.finish()
    # Not worth asking about: nothing played.
    keeper = Keeper(lambda var_id: False)
    r = go(lab, keeper)
    for _ in range(DIED_AT):
        assert r.step()
    assert keeper.asked == [lives_of(lab).id] and keeper.told == [] and asked.calls == []
    r.finish()
    # No moments to go back to.
    keeper = Keeper()
    lab.game.reset()
    r = lab.runner(fall_worth_asking=keeper.worth, fall_answered=keeper.answered)
    r.begin()
    for _ in range(DIED_AT):
        assert r.step()
    assert lab.game.state.lives == toy_hopper.START_LIVES - 1
    assert keeper.asked == [] and asked.calls == []
    r.finish()
    # Moments only every 100 steps: the one at the start is the newest, and asked from.
    r = go(lab, keeper, moments=Moments(SIX, every=100))
    for _ in range(DIED_AT):
        assert r.step()
    assert [c["length"] for c in asked.calls] == [DIED_AT + FALL_ON]
    r.finish()


def test_no_answer_tells_nothing_and_a_dropped_link_ends_the_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = Asked(monkeypatch, lab, None)
    keeper = Keeper()
    r = go(lab, keeper)
    for _ in range(DIED_AT):
        assert r.step()
    assert len(asked.calls) == 1 and keeper.told == [] and r.ways_sought == 1
    r.finish()
    asked.answer = EmulatorError("The link dropped.")
    r = go(lab, keeper)
    for _ in range(DIED_AT - 1):
        assert r.step()
    assert not r.step()
    assert not r.signals.listening
    assert r.finish().ended_by == "disconnected"


def test_misuse_is_refused(lab: Lab) -> None:
    keeper = Keeper()
    for kw in ({"fall_worth_asking": keeper.worth}, {"fall_answered": keeper.answered}):
        with pytest.raises(ConfigurationError, match="go together"):
            lab.runner(**kw)
    for worth, answered in (("yes", keeper.answered), (keeper.worth, 3), (True, False)):
        with pytest.raises(ConfigurationError, match="must be callable"):
            lab.runner(fall_worth_asking=worth, fall_answered=answered)
    lab.runner(fall_worth_asking=keeper.worth, fall_answered=keeper.answered)  # both: fine


def test_the_service_hands_the_runner_the_asking(
    training_lab: in_training.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[dict[str, object]] = []
    real = module.EpisodeRunner

    def building(*args: object, **kw: object) -> object:
        made.append(kw)
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "EpisodeRunner", building)
    discovery = training_lab.discovery
    t = training_lab.training()
    training_lab.connect()
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert made[0]["fall_worth_asking"] == discovery.fall_worth_asking
    assert made[0]["fall_answered"] == discovery.fall_answered
    t.stop()
    training_lab.connection.disconnect()
    other = training_lab.training(ways_per_go=0)
    training_lab.connect()
    other.start(Mode.INDEPENDENT)
    assert other.step()
    assert made[-1]["fall_worth_asking"] is None and made[-1]["fall_answered"] is None
    other.stop()


def test_a_clock_taken_for_lives_is_dropped_and_the_life_count_kept(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    """The practice hopper with a countdown in its memory, the real question and the
    real discovery service: nothing stands in."""
    countdown = CountdownHopper(0)
    lab.adapter._game = countdown
    lab.game = countdown
    lab.teach()
    # The AI's best lives guess, as Batman's clock was on Boss's PC: lives lost are
    # counted on it.
    clock = lab.knowledge.propose(
        "ram", COUNT, kind=VariableKind.LIVES, name="Countdown", evidence=[SURE[0]] * 2
    )
    lab.bus.publish(DiscoveryUpdated((clock,), (), (), ()))
    (lives,) = (v for v in lab.knowledge if v.name == "Lives")
    assert lives.offset == toy_hopper.LAYOUT.lives and lives_of(lab).id == clock.id
    discovery = lab.discovery
    # It stands still for 45 steps: the countdown falls every ten.
    stand = lab.move()
    lab.agent.script.extend([stand] * 45)
    r = go(
        lab,
        None,
        fall_worth_asking=discovery.fall_worth_asking,
        fall_answered=discovery.fall_answered,
    )
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(45):
            assert r.step()
    assert lab.game.state.lives == toy_hopper.START_LIVES
    assert discovery.unlost.counts(clock.id) == (2, 2)  # asked twice, then the verdict
    assert not discovery.fall_worth_asking(clock.id)
    lines = [line for line in said(caplog) if "asked the game" in line]
    assert lines and all(line.startswith("Countdown fell at step ") for line in lines)
    assert "it fell at the same steps every time" in lines[0]
    # The AI's next two looks at its guesses: doubted, then dropped.
    assert [v.id for v in discovery.doubt_bouncing()] == [clock.id]
    assert [v.id for v in discovery.doubt_bouncing()] == [clock.id]
    assert lab.knowledge.get(clock.id).rejected
    assert any(e.kind == FALLS_ANYWAY for e in lab.knowledge.get(clock.id).evidence)
    r.finish()
    # The next go counts lives lost on the life count. Walking right, a life goes at
    # the gap: asked about, the play's, kept.
    r = go(
        lab,
        None,
        fall_worth_asking=discovery.fall_worth_asking,
        fall_answered=discovery.fall_answered,
    )
    assert r.signals.watched == frozenset({lives.id})
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        while lab.game.state.lives == toy_hopper.START_LIVES and r.steps < 200:
            assert r.step()
    assert lab.game.state.lives == toy_hopper.START_LIVES - 1
    asked, anyway = discovery.unlost.counts(lives.id)
    assert asked >= 1 and anyway == 0  # (a life the search kept back was asked about too)
    assert not lab.knowledge.get(lives.id).rejected
    assert discovery.doubt_bouncing() == ()
    assert not lab.knowledge.get(lives.id).rejected
    r.finish()
