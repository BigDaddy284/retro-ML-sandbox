"""T-1231: a go finds out which buttons do nothing in the game, and the AI's moves leave
them out (T-1230)."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence

import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.training import episode
from retro_ai_lab.training import service as module
from retro_ai_lab.training.episode import HELD_AT, NOW_SLOT, EpisodeRunner
from retro_ai_lab.training.idle import QUIET, Idle, Shown
from retro_ai_lab.training.records import Mode
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training import test_race_taps_buttons as taps
from tests.unit.training.test_going_back import FRAMES, Lab
from tests.unit.training.test_held_asked import play
from tests.unit.training.test_last_chance_in_a_go import LOG, said
from tests.unit.training.test_rises_asked import SECONDS

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
training_lab = in_training.lab  # the same, with the training service (pytest fixture)


def go(lab: Lab, idle: Idle | None, **kw: object) -> EpisodeRunner:
    """A go about to start on the practice game that asks ``idle``: the player stands."""
    if lab.knowledge.best(going_back.VariableKind.LIVES) is None:
        lab.teach()
    lab.game.reset()
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * 1000)
    kw.setdefault("way_seconds", SECONDS)
    kw.setdefault("max_steps", 1000)
    kw.setdefault("unstick_after", None)  # standing is what it is told to do
    r = lab.runner(idle=idle, **kw)
    r.begin()
    return r


class Asked:
    """Stands before ``shows`` in the runner and answers what the test says: of which
    buttons something shows. Every asking is a moment of its own."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *showing: str) -> None:
        self.showing = showing
        self.error: Exception | None = None
        self.asked = 0
        self.calls: list[tuple[int, Sequence[str]]] = []
        self.kw: list[dict[str, object]] = []
        self.runner: EpisodeRunner | None = None
        monkeypatch.setattr(episode, "shows", self)

    def __call__(
        self,
        connection: object,
        slot: str,
        buttons: Sequence[str],
        directions: object,
        **kw: object,
    ) -> Shown:
        assert self.runner is not None
        self.calls.append((self.runner.steps, tuple(buttons)))
        self.kw.append({"slot": slot, "directions": directions, **kw})
        if self.error is not None:
            raise self.error
        self.asked += 1
        return Shown(bytes([self.asked]), {b: b in self.showing for b in buttons})

    def at(self, lab: Lab, idle: Idle, steps: int) -> list[int]:
        """The steps a go of ``steps`` asks at."""
        self.calls.clear()
        self.runner = go(lab, idle)
        play(self.runner, lab, steps)
        return [step for step, _ in self.calls]


def quiet(*buttons: str, moments: int = QUIET) -> Idle:
    idle = Idle()
    for n in range(moments):
        idle.told(Shown(b"m%d" % n, dict.fromkeys(buttons, False)))
    return idle


# ------------------------------------------------------------ criterion 4


def test_a_go_asks_and_goes_on_as_one_that_did_not(lab: Lab) -> None:
    plain = play(go(lab, None), lab, HELD_AT + 10)
    idle = Idle()
    lab.saved.clear()
    r = go(lab, idle)
    before = play(r, lab, HELD_AT)
    assert idle.askings == 0
    after = play(r, lab, 10)
    assert idle.askings == 1 and lab.loaded[-1] == NOW_SLOT
    assert before + after == plain
    # The real question: jump shows, and nothing of b.
    assert idle.worth_asking(["a", "b"]) == ("b",) and not idle.settled(["b"])


def test_when_a_go_asks(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch, "a")
    idle = Idle()
    # While a button is undecided: at 60, and each time twice as far in.
    assert asked.at(lab, idle, 500) == [60, 120, 240, 480]
    assert asked.calls[0][1] == ("a", "b") and asked.calls[1][1] == ("b",)
    assert asked.kw[0] == {
        "slot": NOW_SLOT,
        "directions": ["up", "down", "left", "right"],
        "frames_per_step": FRAMES,
        "seconds": SECONDS,
    }
    # The sixth quiet moment settles it, and that go asks no more.
    assert asked.at(lab, idle, 500) == [60, 120]
    assert idle.idle == {"b"}
    # Then once a go, at a step that changes from go to go.
    assert [asked.at(lab, idle, 500) for _ in range(4)] == [[240], [480], [60], [120]]
    # Where each has shown something nothing is asked, nor without a count.
    idle.told(Shown(b"late", {"b": True}))
    lab.saved.clear()
    assert asked.at(lab, idle, 200) == [] and NOW_SLOT not in lab.saved
    asked.calls.clear()
    play(go(lab, None), lab, 200)
    assert asked.calls == []


def test_no_picture_no_question(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch)
    adapter = lab.connection.adapter
    can = adapter.capabilities()
    monkeypatch.setattr(
        adapter, "capabilities", lambda: dataclasses.replace(can, screen_capture=False)
    )
    assert asked.at(lab, Idle(), 130) == []


def test_the_moves_are_told_and_it_is_said(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked = Asked(monkeypatch, "a")
    idle = quiet("b", moments=QUIET - 1)
    lab.space.rest(())
    with caplog.at_level(logging.INFO, logger=LOG):
        asked.at(lab, idle, HELD_AT)
        assert lab.space.idle == frozenset()
        asked.at(lab, idle, HELD_AT + 1)
    assert lab.space.idle == {"b"}
    (line,) = [m for m in said(caplog) if "does nothing" in m]
    assert line == (
        "Pressing b shows nothing on the screen at 6 different moments: it does nothing in "
        "this game as far as the AI has seen, so its moves leave it out from now on. It "
        "still asks now and then."
    )
    # Told at a go's start; without a count nothing is changed.
    lab.space.rest(())
    go(lab, idle)
    assert lab.space.idle == {"b"}
    go(lab, None)
    assert lab.space.idle == {"b"}
    # One that shows something later is back.
    caplog.clear()
    asked.showing = ("a", "b")
    with caplog.at_level(logging.INFO, logger=LOG):
        asked.at(lab, idle, 500)
    assert lab.space.idle == frozenset()
    (line,) = [m for m in said(caplog) if "after all" in m]
    assert line == "Pressing b does something after all: the AI's moves hold it again."


def test_two_buttons_are_said_as_two(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked = Asked(monkeypatch)
    with caplog.at_level(logging.INFO, logger=LOG):
        asked.at(lab, quiet("a", "b", moments=QUIET - 1), HELD_AT + 1)
    assert lab.space.idle == {"a", "b"}
    (line,) = [m for m in said(caplog) if "nothing" in m and m.startswith("Pressing")]
    assert line == (
        "Pressing a or b shows nothing on the screen at 6 different moments: they do nothing "
        "in this game as far as the AI has seen, so its moves leave them out from now on. It "
        "still asks now and then."
    )


def test_a_lost_link_ends_the_go(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch)
    asked.error = EmulatorError("gone")
    asked.runner = r = go(lab, Idle())
    play(r, lab, HELD_AT)
    assert not r.step()
    assert r.finish().ended_by == "disconnected"


# ------------------------------------------------------------ criterion 5


def test_the_service_keeps_a_count_per_game(
    training_lab: in_training.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[dict[str, object]] = []
    real = module.EpisodeRunner

    def building(*args: object, **kw: object) -> object:
        made.append(kw)
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "EpisodeRunner", building)
    counts = []
    t = training_lab.training()
    for _ in range(2):
        training_lab.connect()
        t.start(Mode.INDEPENDENT)
        assert t.step()
        counts.append(made[-1]["idle"])
        t.stop()
        training_lab.connection.disconnect()
    assert all(isinstance(c, Idle) for c in counts) and counts[0] is not counts[1]
    other = training_lab.training(ways_per_go=0)  # no going back: nothing is asked
    training_lab.connect()
    other.start(Mode.INDEPENDENT)
    assert other.step()
    assert made[-1]["idle"] is None
    other.stop()


def test_a_race_leaves_them_out_too(
    training_lab: in_training.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = taps.race.trained(training_lab, monkeypatch)
    assert t._idle is not None
    for n in range(QUIET):
        t._idle.told(Shown(bytes([n]), {"a": False, "b": False}))
    ai = taps.Fires(("b", "left", "right"), ["b"])
    t.compete([("A", ai)], goes=1, max_steps=4)
    assert ai.space.idle == {"b"}
