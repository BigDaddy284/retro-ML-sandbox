"""T-1112: a go asks the game which buttons want pressing again and again.

T-1110 presses a button again and again when told; T-1111 asks the game whether
holding it does more than one press, and counts. Here a go asks, early on, and the
whole of it is tried on the practice hopper (jump wants holding) and on a made-up
game with a gun that fires once a press.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from retro_ai_lab.core import Capabilities, EmulatorError
from retro_ai_lab.training import episode
from retro_ai_lab.training import service as module
from retro_ai_lab.training.episode import HELD_AT, NOW_SLOT, EpisodeRunner
from retro_ai_lab.training.held import ASK_UP_TO, Held, Holding
from retro_ai_lab.training.records import Mode
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back import FRAMES, Lab
from tests.unit.training.test_held import Shooter
from tests.unit.training.test_last_chance_in_a_go import LOG, said
from tests.unit.training.test_rises_asked import SECONDS

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
training_lab = in_training.lab  # the same, with the training service (pytest fixture)

LONG = HELD_AT + 10  # steps a go is played for here (it dies at the gap by 74 or so)
# A go asks before its step once HELD_AT steps are played: the 61st. The go stands
# till then (jump is asked about on the ground), then walks right to the gap.


class Asked:
    """Stands before ``held`` in the runner: notes each asking and the game as it
    was. It answers what the test says; told nothing, it lets the game answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, lab: Lab, answer: object = "game") -> None:
        self.real = episode.held
        self.lab = lab
        self.answer = answer
        self.calls: list[dict[str, object]] = []
        self.games: list[bytes] = []
        monkeypatch.setattr(episode, "held", self)

    def __call__(
        self, connection: object, slot: str, button: str, directions: object, **kw: object
    ) -> Held | None:
        assert connection is self.lab.connection
        self.calls.append({"slot": slot, "button": button, "directions": directions, **kw})
        self.games.append(self.lab.game.snapshot())
        answer = self.answer
        if answer == "game":
            return self.real(connection, slot, button, directions, **kw)  # type: ignore[arg-type]
        if callable(answer):
            answer = answer(button)
        if isinstance(answer, Exception):
            raise answer
        assert answer is None or isinstance(answer, Held)
        return answer


def go(lab: Lab, holding: Holding | None, **kw: object) -> EpisodeRunner:
    """A go about to start on the practice game that asks ``holding``: the player
    stands on the ground at the start, then walks right."""
    if lab.knowledge.best(going_back.VariableKind.LIVES) is None:
        lab.teach()
    lab.game.reset()
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * (HELD_AT + 5))
    kw.setdefault("way_seconds", SECONDS)
    kw.setdefault("unstick_after", None)  # standing is what it is told to do
    r = lab.runner(holding=holding, **kw)
    r.begin()
    return r


def play(r: EpisodeRunner, lab: Lab, count: int) -> list[bytes]:
    """The game's memory after each of ``count`` steps."""
    out = []
    for _ in range(count):
        assert r.step()
        out.append(lab.game.snapshot())
    return out


def test_a_go_asks_on_its_step_and_puts_the_game_back(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert HELD_AT == 60
    plain = play(go(lab, None), lab, LONG)
    holding = Holding()
    asked = Asked(monkeypatch, lab)
    r = go(lab, holding)
    lab.saved.clear()
    lab.loaded.clear()
    before = play(r, lab, HELD_AT)
    assert asked.calls == [] and lab.saved == []
    with caplog.at_level(logging.INFO, logger=LOG):
        after = play(r, lab, LONG - HELD_AT)
    # On its step, about each button and no direction, from where the game was.
    assert [c["button"] for c in asked.calls] == ["a", "b"]
    assert asked.games[0] == before[-1]
    for call in asked.calls:
        assert call["slot"] == NOW_SLOT
        assert call["directions"] == ["up", "down", "left", "right"]
        assert call["frames_per_step"] == FRAMES and call["seconds"] == SECONDS
        assert call["reads"] == lab.observation.snapshot_reads()
    assert lab.saved == [NOW_SLOT] and lab.loaded[-1] == NOW_SLOT
    # The game was put back: the go went on exactly as one that did not ask.
    assert before + after == plain
    # The answers counted, and said.
    assert holding.counts("a") == (1, 0, 0) and holding.counts("b") == (0, 0, 1)
    (line,) = [m for m in said(caplog) if "holding a button" in m]
    assert line == (
        "The AI asked the game whether holding a button does more than pressing it once: "
        "a, holding does more; b, it tells nothing here."
    )
    assert lab.space.tapped == frozenset()


def test_when_nothing_is_asked(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch, lab, Held.ONCE)
    play(go(lab, None), lab, LONG)  # no count: nothing asked
    assert asked.calls == []
    settled = Holding()
    for _ in range(2):
        settled.told("a", Held.MATTERS)
    for _ in range(ASK_UP_TO):
        settled.told("b", Held.NOTHING)
    lab.saved.clear()
    play(go(lab, settled), lab, LONG)  # nothing worth asking about: no save either
    assert asked.calls == [] and NOW_SLOT not in lab.saved
    # An answer of None stops the asking for that go, and tells nothing.
    asked.answer = None
    holding = Holding()
    play(go(lab, holding), lab, LONG)
    assert [c["button"] for c in asked.calls] == ["a"] and holding.counts("a") == (0, 0, 0)
    assert lab.loaded[-1] == NOW_SLOT


def test_a_lost_link_ends_the_go(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    Asked(monkeypatch, lab, EmulatorError("gone"))
    r = go(lab, Holding())
    play(r, lab, HELD_AT)
    assert not r.step()
    assert r.finish().ended_by == "disconnected"


def test_the_space_is_told_and_a_go_begins_told(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    Asked(monkeypatch, lab, lambda button: Held.ONCE if button == "b" else Held.MATTERS)
    holding = Holding()
    for n in range(3):
        with caplog.at_level(logging.INFO, logger=LOG):
            play(go(lab, holding), lab, HELD_AT + 1)
        assert lab.space.tapped == (frozenset({"b"}) if n == 2 else frozenset())
    (line,) = [m for m in said(caplog) if m.startswith("One press of")]
    assert line == (
        "One press of b did all that holding it did, time after time: from now on the AI "
        "presses it again and again while it holds it, as a game that fires once a press "
        "wants."
    )
    lab.space.tap(())
    go(lab, holding)
    assert lab.space.tapped == frozenset({"b"})  # a go begins with what the game said
    go(lab, None)
    assert lab.space.tapped == frozenset({"b"})  # without a count nothing is changed


def test_the_gun_is_found_and_the_jump_kept(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real question and the real count: nothing stands in."""
    holding = Holding()
    for _ in range(2):
        play(go(lab, holding), lab, HELD_AT + 1)
    assert not holding.worth_asking("a") and holding.counts("a")[0] == 2  # jump: held
    assert "a" not in holding.tapped
    gun = Shooter(0)
    lab.adapter._game = gun
    lab.game = gun
    holding = Holding()
    for _ in range(3):
        play(go(lab, holding), lab, HELD_AT + 1)
    assert lab.space.tapped == frozenset({"b"}) == holding.tapped
    # From then on the go presses the gun's button every other step.
    pad: list[frozenset[str]] = []
    real = lab.adapter._do_step

    def step(frames: int, pressed: object, *rest: object, **kw: object) -> object:
        if pressed is not None:
            pad.append(frozenset(b.name for b in pressed))  # type: ignore[attr-defined]
        return real(frames, pressed, *rest, **kw)  # type: ignore[arg-type]

    r = go(lab, holding)
    monkeypatch.setattr(lab.adapter, "_do_step", step)
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move("right", "b")] * 4)
    play(r, lab, 4)
    rb, r_ = frozenset({"right", "b"}), frozenset({"right"})
    assert pad == [rb, r_, rb, r_]


def test_the_service_hands_the_runner_a_count_per_game(
    training_lab: in_training.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[dict[str, object]] = []
    real = module.EpisodeRunner

    def building(*args: object, **kw: object) -> object:
        made.append(kw)
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "EpisodeRunner", building)
    t = training_lab.training()
    training_lab.connect()
    t.start(Mode.INDEPENDENT)
    assert t.step()
    first = made[-1]["holding"]
    assert isinstance(first, Holding)
    t.stop()
    training_lab.connection.disconnect()
    training_lab.connect()
    t.start(Mode.INDEPENDENT)
    assert t.step()
    second = made[-1]["holding"]
    assert isinstance(second, Holding) and second is not first  # a new game, a new count
    t.stop()
    training_lab.connection.disconnect()
    # Where a go cannot go back (switched off, or no save states) nothing is asked,
    # as for the other questions put to the game.
    other = training_lab.training(ways_per_go=0)
    training_lab.connect()
    other.start(Mode.INDEPENDENT)
    assert other.step()
    assert made[-1]["holding"] is None
    other.stop()
    training_lab.connection.disconnect()
    caps = dataclasses.replace(Capabilities.all(), save_states=False)
    training_lab.connect(capabilities=caps)
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert made[-1]["holding"] is None
    t.stop()
