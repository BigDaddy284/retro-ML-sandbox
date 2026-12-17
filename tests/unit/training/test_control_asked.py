"""T-1118: a go asks the game about the controls at every fall of a lives guess.

T-1116 asks whether the player still had the controls just before a value fell;
T-1117 counts the answers for and against a lives guess. Here a go asks, at the
falls of every lives guess, counted on or not, from the newest moment far enough
back; tried on the practice hopper through the real services.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.services.discovery import DiscoveryUpdated
from retro_ai_lab.storage.knowledge import export
from retro_ai_lab.training import episode
from retro_ai_lab.training import service as module
from retro_ai_lab.training.earned import CONTROL_BEFORE, Control
from retro_ai_lab.training.episode import NOW_SLOT, EpisodeRunner, EpisodeSignals, control_buttons
from retro_ai_lab.training.moments import EVERY, Moments
from retro_ai_lab.training.records import Mode
from retro_ai_lab.understanding.events import EventKind
from retro_ai_lab.understanding.knowledge import (
    LOST_CONTROL,
    PLAYED_ON,
    Evidence,
    VariableKind,
    control_rank,
)
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_falls_asked import lives_of, setback
from tests.unit.training.test_fell_anyway import COUNT, CountdownHopper
from tests.unit.training.test_going_back import DIED_AT, FRAMES, Lab
from tests.unit.training.test_last_chance_in_a_go import SIX
from tests.unit.training.test_rises_asked import SECONDS
from tests.unit.training.test_rises_asked import go as going

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
training_lab = in_training.lab  # the same, with the training service (pytest fixture)

DIED = Control(False, 8)


class Keeper:
    """Stands in for the discovery service: says which values are worth asking about,
    and notes what it is told."""

    def __init__(self, worth: object = None) -> None:
        self.is_worth = worth if callable(worth) else (lambda var_id: True)
        self.asked: list[str] = []
        self.told: list[tuple[str, bool, int | None]] = []

    def worth(self, var_id: str) -> bool:
        self.asked.append(var_id)
        return bool(self.is_worth(var_id))

    def answered(self, var_id: str, before: bool, back_after: int | None) -> None:
        self.told.append((var_id, before, back_after))


class Asked:
    """Stands before ``control_at_fall`` in the runner: notes what each asking was
    given, and the game as it was. It answers what the test says; told nothing, it
    lets the game answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, lab: Lab, answer: object = "game") -> None:
        self.real = episode.control_at_fall
        self.lab = lab
        self.answer = answer
        self.calls: list[dict[str, object]] = []
        self.games: list[bytes] = []
        monkeypatch.setattr(episode, "control_at_fall", self)

    def __call__(
        self, connection: object, slot: str, moves: object, space: object, **kw: object
    ) -> Control | None:
        assert connection is self.lab.connection and space is self.lab.space
        self.calls.append({"slot": slot, "moves": tuple(moves), **kw})  # type: ignore[call-overload]
        self.games.append(self.lab.game.snapshot())
        if self.answer == "game":
            return self.real(connection, slot, moves, space, **kw)  # type: ignore[arg-type]
        if isinstance(self.answer, Exception):
            raise self.answer
        assert self.answer is None or isinstance(self.answer, Control)
        return self.answer


def go(lab: Lab, keeper: Keeper | None, **kw: object) -> EpisodeRunner:
    """A go about to start that keeps moments, may search once, and asks ``keeper``
    about the controls."""
    if keeper is not None:
        kw.update(control_worth_asking=keeper.worth, control_answered=keeper.answered)
    return going(lab, None, **kw)


def test_the_signals_note_every_value_that_fell() -> None:
    bus = EventBus()
    signals = EpisodeSignals(bus)
    bus.publish(setback("a"))  # no go is running: nobody's
    signals.start()
    assert signals.take_guess_falls() == ()
    signals.watch_setbacks(frozenset({"a"}))  # watched or not, every value's
    for var_id in ("b", "a", "b"):
        bus.publish(setback(var_id))
    bus.publish(setback("p", kind=EventKind.DOWN))
    bus.publish(setback(None))  # names no value
    bus.publish(setback("r", kind=EventKind.UP))  # not a fall
    assert signals.take_guess_falls() == ("b", "a", "p")
    assert signals.take_guess_falls() == ()  # taking clears them
    assert signals.take_falls() == ("a",)  # what a life was counted on is as it was
    bus.publish(setback("a"))
    signals.start()  # a new go starts with none
    assert signals.take_guess_falls() == ()
    signals.stop()
    bus.publish(setback("a"))
    assert signals.take_guess_falls() == ()


def test_the_runner_asks_at_a_life_lost(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert (CONTROL_BEFORE, EVERY) == (8, 20)
    keeper = Keeper()
    asked = Asked(monkeypatch, lab, DIED)
    seeking: list[bytes] = []
    real_seek = EpisodeRunner._seek

    def seek(self: EpisodeRunner) -> bool:
        seeking.append(lab.game.snapshot())
        return real_seek(self)

    monkeypatch.setattr(EpisodeRunner, "_seek", seek)
    r = go(lab, keeper)  # it walks right, and the life goes at the gap
    lives = lives_of(lab)
    right = lab.move("right")
    for _ in range(DIED_AT - 1):
        assert r.step()
    assert asked.calls == [] and keeper.told == []  # nothing fell: nothing asked
    assert r.step()
    assert r.steps == DIED_AT and r.ways_sought == 1
    # Moments at steps 0 and 20: the one at 20 lies 16 steps back, 8 or more.
    (call,) = asked.calls
    assert call["slot"] == SIX[1]
    assert call["moves"] == (right,) * (DIED_AT - EVERY)
    assert call["frames_per_step"] == FRAMES and call["seconds"] == SECONDS
    assert call["buttons"] == control_buttons(lab.space) == ("up", "down", "left", "right")
    assert lives.id in keeper.asked
    assert keeper.told == [(lives.id, False, 8)]
    # Before the search for a way past, and with the game as it was when it was asked.
    assert len(seeking) == 1 and seeking[0] == asked.games[0]
    assert lab.loaded[0] == NOW_SLOT
    r.finish()


def test_the_game_answers_and_is_put_back(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch, lab)  # the game itself answers
    seeking: list[bytes] = []
    real_seek = EpisodeRunner._seek

    def seek(self: EpisodeRunner) -> bool:
        seeking.append(lab.game.snapshot())
        return real_seek(self)

    monkeypatch.setattr(EpisodeRunner, "_seek", seek)
    keeper = Keeper()
    r = go(lab, keeper)
    for _ in range(DIED_AT):
        assert r.step()
    lives = lives_of(lab)
    assert keeper.told == [(lives.id, False, 8)]  # the controls went, back 8 steps after
    assert seeking == asked.games  # where it was, all of it, its dice included
    r.finish()


def test_when_it_does_not_ask(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch, lab, DIED)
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
    assert lives_of(lab).id in keeper.asked and keeper.told == [] and asked.calls == []
    r.finish()
    # No moments kept.
    keeper = Keeper()
    lab.game.reset()
    r = lab.runner(control_worth_asking=keeper.worth, control_answered=keeper.answered)
    r.begin()
    for _ in range(DIED_AT):
        assert r.step()
    assert keeper.told == [] and asked.calls == []
    r.finish()
    # Moments only every 100 steps: the one at the start is 36 steps back, asked from.
    r = go(lab, keeper, moments=Moments(SIX, every=100))
    for _ in range(DIED_AT):
        assert r.step()
    assert [len(c["moves"]) for c in asked.calls] == [DIED_AT]  # type: ignore[arg-type]
    r.finish()
    # Moments every 30 steps: the one at 30 lies 6 steps back, too few; the one at the
    # start is asked from.
    asked.calls.clear()
    r = go(lab, keeper, moments=Moments(SIX, every=30))
    for _ in range(DIED_AT):
        assert r.step()
    assert [(c["slot"], len(c["moves"])) for c in asked.calls] == [(SIX[0], DIED_AT)]  # type: ignore[arg-type]
    r.finish()


def test_one_question_a_step_for_every_value_that_fell(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = Asked(monkeypatch, lab, DIED)
    keeper = Keeper()
    r = go(lab, keeper)
    lives = lives_of(lab)
    # A lives guess on a noise byte, believed but not counted on: it falls often.
    noise = lab.knowledge.propose(
        "ram", COUNT, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 3.0)]
    )
    lab.bus.publish(DiscoveryUpdated((noise,), (), (), ()))
    # One the detector does not watch, named as fallen with the life below.
    quiet = lab.knowledge.propose("ram", COUNT - 1, kind=VariableKind.LIVES)
    for _ in range(DIED_AT - 1):
        assert r.step()
    assert asked.calls and all(id_ == noise.id for id_, _, _ in keeper.told)
    # Never from a moment fewer than CONTROL_BEFORE steps back: nothing to ask there.
    assert all(len(c["moves"]) >= CONTROL_BEFORE for c in asked.calls)  # type: ignore[arg-type]
    real = r.signals.take_guess_falls

    def with_quiet() -> tuple[str, ...]:
        fell = real()
        return (*fell, quiet.id) if lives.id in fell else fell

    monkeypatch.setattr(r.signals, "take_guess_falls", with_quiet)
    calls, told = len(asked.calls), len(keeper.told)
    assert r.step()
    assert len(asked.calls) == calls + 1  # one question for the step
    now = keeper.told[told:]
    assert (lives.id, False, 8) in now and (quiet.id, False, 8) in now
    assert len({(b, a) for _, b, a in now}) == 1  # each told the same answer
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


def test_the_buttons_asked_about() -> None:
    """The directions where the moves hold two or more; else every button they hold.
    A pad's other buttons may change memory whatever the game is doing (the mode
    button on the real-game bench did, in every dying pause)."""
    pad = ActionSpace.from_buttons(["a", "b", "mode", "up", "down", "left", "right", "start"])
    assert control_buttons(pad) == ("up", "down", "left", "right")
    assert control_buttons(ActionSpace.from_buttons(["a", "b", "left", "right"])) == (
        "left",
        "right",
    )
    assert control_buttons(ActionSpace.from_buttons(["a", "b", "left"])) == ("a", "b", "left")
    assert control_buttons(ActionSpace.from_buttons(["fire", "jump"])) == ("fire", "jump")


def test_misuse_is_refused(lab: Lab) -> None:
    keeper = Keeper()
    for kw in ({"control_worth_asking": keeper.worth}, {"control_answered": keeper.answered}):
        with pytest.raises(ConfigurationError, match="go together"):
            lab.runner(**kw)
    for worth, answered in (("yes", keeper.answered), (keeper.worth, 3)):
        with pytest.raises(ConfigurationError, match="must be callable"):
            lab.runner(control_worth_asking=worth, control_answered=answered)
    lab.runner(control_worth_asking=keeper.worth, control_answered=keeper.answered)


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
    assert made[0]["control_worth_asking"] == discovery.control_worth_asking
    assert made[0]["control_answered"] == discovery.control_answered
    t.stop()
    training_lab.connection.disconnect()
    other = training_lab.training(ways_per_go=0)
    training_lab.connect()
    other.start(Mode.INDEPENDENT)
    assert other.step()
    assert made[-1]["control_worth_asking"] is None and made[-1]["control_answered"] is None
    other.stop()


def test_through_the_real_services(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    """The practice hopper with a countdown in its memory, the real question and the
    real discovery service: nothing stands in. The countdown falls while the player
    plays; the life count as the controls go and come back."""
    countdown = CountdownHopper(0)
    lab.adapter._game = countdown
    lab.game = countdown
    lab.teach()
    # A lives guess the AI believes in less than in the count: not counted on.
    clock = lab.knowledge.propose(
        "ram", COUNT, kind=VariableKind.LIVES, name="Countdown", evidence=[Evidence("t", "", 3.0)]
    )
    lab.bus.publish(DiscoveryUpdated((clock,), (), (), ()))
    (lives,) = (v for v in lab.knowledge if v.name == "Lives")
    discovery = lab.discovery
    r = go(
        lab,
        None,
        control_worth_asking=discovery.control_worth_asking,
        control_answered=discovery.control_answered,
    )
    with caplog.at_level(logging.INFO, logger="retro_ai_lab"):
        for _ in range(DIED_AT):
            assert r.step()
    kinds = [e.kind for e in lab.knowledge.get(lives.id).evidence]
    assert kinds.count(LOST_CONTROL) == 1 and PLAYED_ON not in kinds
    clocked = [e.kind for e in lab.knowledge.get(clock.id).evidence]
    # Its one fall inside the lost life came as the controls were gone (T-1172: that
    # is asked at the fall). The falls in play are the more: it still counts against.
    assert clocked.count(PLAYED_ON) >= 2 and clocked.count(LOST_CONTROL) == 1
    assert control_rank(lab.knowledge.get(clock.id)) == 2
    assert control_rank(lab.knowledge.get(lives.id)) == 0
    # The count is still the life count.
    assert lives_of(lab).id == lives.id
    lines = [r.getMessage() for r in caplog.records if "asked the game" in r.getMessage()]
    assert any(
        line.startswith("Countdown fell; the AI asked the game: the player") for line in lines
    )
    assert any("the controls went just before it and came back 8 steps" in line for line in lines)
    r.finish()


def test_still_playing_counts_once_the_game_has_shown_a_lost_life(lab: Lab) -> None:
    """A game that does not take the controls away when a life goes answers "still
    playing" at every fall of its real count too: those answers are held back until
    some lives guess has fallen as the controls went, and then count."""
    discovery = lab.discovery
    k = lab.knowledge
    heard: list[DiscoveryUpdated] = []
    lab.bus.subscribe(DiscoveryUpdated, heard.append)
    count = k.propose("ram", 50, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 3.0)])
    other = k.propose("ram", 51, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 1.0)])
    gone = k.propose("ram", 52, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 1.0)])
    best = k.best(VariableKind.LIVES)
    told = len(heard)
    # Held back: no line, nothing announced, the order as it was; counted to the six.
    for _ in range(5):
        assert discovery.control_answered(count.id, True, None) == k.get(count.id)
    discovery.control_answered(gone.id, True, None)
    assert PLAYED_ON not in [e.kind for e in k.get(count.id).evidence]
    assert len(heard) == told and k.best(VariableKind.LIVES) == best
    assert discovery.control_worth_asking(count.id)
    discovery.control_answered(count.id, True, None)
    assert not discovery.control_worth_asking(count.id)
    k.reject(gone.id)
    # A life lost as the controls went: what was held back now counts, announced at once.
    changed = discovery.control_answered(other.id, False, 8)
    assert [e.kind for e in changed.evidence].count(LOST_CONTROL) == 1
    assert [e.kind for e in k.get(count.id).evidence].count(PLAYED_ON) == 6
    assert PLAYED_ON not in [e.kind for e in k.get(gone.id).evidence]  # set aside: not told
    assert {v.id for v in heard[-1].changed} == {other.id, count.id}
    assert k.best(VariableKind.LIVES).id == other.id
    # From then on "still playing" counts at once.
    discovery.control_answered(other.id, True, None)
    assert [e.kind for e in k.get(other.id).evidence].count(PLAYED_ON) == 1
    assert heard[-1].changed == (k.get(other.id),)


def test_what_was_held_back_goes_with_the_knowledge(lab: Lab, tmp_path: Path) -> None:
    """Answers held back about one knowledge are not told to another put in its place."""
    discovery = lab.discovery
    k = lab.knowledge
    count = k.propose("ram", 50, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 3.0)])
    other = k.propose("ram", 51, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 1.0)])
    discovery.control_answered(count.id, True, None)
    discovery.control_answered(count.id, True, None)
    export(k, tmp_path / "same.json")
    fresh = discovery.import_from(tmp_path / "same.json")
    assert fresh is discovery.knowledge and fresh is not k
    assert discovery.control_worth_asking(count.id)
    discovery.control_answered(other.id, False, 8)
    assert PLAYED_ON not in [e.kind for e in fresh.get(count.id).evidence]
