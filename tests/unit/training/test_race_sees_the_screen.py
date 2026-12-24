"""T-1224: in a race each AI looks at the screen as it does when it learns.

A race plays each AI's best known move and learns nothing. Its goes had no watch of the
screen, so what the brain read off the screen stayed as the last look of the training had
left it, and the states it had learned with its eyes open never came up. Each go of a
race now has a watch of its own: a copy of the training's, which the race leaves as it
was.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pytest

from retro_ai_lab.core import Capabilities
from retro_ai_lab.learning import ActionSpace, QLearningAgent, Settings, State
from retro_ai_lab.learning.state import SCREEN_SEATS
from retro_ai_lab.training import TrainingService
from retro_ai_lab.training.shooting import Fired
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding, find_player_in_game
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import Lab, walking_right

lab = in_training.lab  # the practice game behind the real services (pytest fixture)

Parts = tuple[tuple[str, int], ...]


class Walker(QLearningAgent):
    """An AI that walks right whatever it sees, and notes what it was asked about."""

    def __init__(self, space: ActionSpace) -> None:
        super().__init__(space, Settings(), seed=1)
        self.walk = space.index_of(["right"])
        self.asked: list[Parts] = []

    def greedy(self, state: State) -> int:
        self.asked.append(seats(state))
        return self.walk


def seats(state: State) -> Parts:
    """What the state says of the screen."""
    return tuple((name, value) for name, value in state.parts if name.startswith("screen:"))


@dataclass
class Looks:
    """Every look any watch takes: which watch it was, and what it then made of the screen."""

    seen: list[tuple[ScreenWatch, Parts]] = field(default_factory=list)
    began: list[tuple[ScreenWatch, int]] = field(default_factory=list)  # and its looks so far

    def by(self, watch: ScreenWatch) -> int:
        return sum(w is watch for w, _ in self.seen)


@pytest.fixture
def looks(monkeypatch: pytest.MonkeyPatch) -> Looks:
    noted = Looks()
    look, begin = ScreenWatch.look, ScreenWatch.begin_go

    def looking(self: ScreenWatch, *args: object, **kw: object) -> None:
        look(self, *args, **kw)  # type: ignore[arg-type]
        noted.seen.append((self, self.parts()[:SCREEN_SEATS]))

    def beginning(self: ScreenWatch) -> None:
        noted.began.append((self, self.looks))
        begin(self)

    monkeypatch.setattr(ScreenWatch, "look", looking)
    monkeypatch.setattr(ScreenWatch, "begin_go", beginning)
    return noted


def trained(lab: Lab, monkeypatch: pytest.MonkeyPatch, steps: int = 30) -> TrainingService:
    """The practice game, learned for a while by an AI that found itself on the screen."""
    t = lab.training()
    lab.connect()
    walking_right(t, monkeypatch)
    for _ in range(steps):
        assert t.step()
    t.stop()
    assert t.watch is not None and t.watch.looks > 0
    return t


def racer(t: TrainingService) -> Walker:
    assert t.space is not None
    return Walker(t.space)


# ------------------------------------------------------------ criterion 1


def test_what_an_entrant_is_asked_about_is_what_its_own_go_sees(
    lab: Lab, looks: Looks, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = trained(lab, monkeypatch)
    looks.seen.clear()
    entrant = racer(t)
    states: list[tuple[int, Parts]] = []  # how many looks were taken when it was asked
    greedy = entrant.greedy

    def noting(state: State) -> int:
        states.append((len(looks.seen), seats(state)))
        return greedy(state)

    monkeypatch.setattr(entrant, "greedy", noting)
    result = t.compete([("A", entrant)], goes=1, max_steps=40)["A"][0]
    assert result.steps >= 30 and len(states) == result.steps
    # One watch did all the looking, as often as in training: every other step.
    watches = {id(watch) for watch, _ in looks.seen}
    assert len(watches) == 1 and len(looks.seen) >= result.steps // 2
    # Each state carries what that watch made of the screen at its last look; the first
    # is read before any look, as in training.
    for taken, asked in states:
        assert asked == (looks.seen[taken - 1][1] if taken else ())
    assert [taken for taken, _ in states[:3]] == [0, 1, 1]
    # It walks on, and what is around it changes. (Where it falls into the gap and is out
    # of sight, there is nothing to tell.)
    said = [asked for _, asked in states if asked]
    assert len(said) > len(states) // 2 and len(set(said)) >= 3


# ------------------------------------------------------------ criterion 2


def test_every_go_begins_with_the_training_s_eyes(
    lab: Lab, looks: Looks, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = trained(lab, monkeypatch)
    mine = t.watch
    assert mine is not None
    so_far = mine.looks
    looks.began.clear()
    first, second = racer(t), racer(t)
    t.compete([("A", first), ("B", second)], goes=2, max_steps=12)
    watches = [watch for watch, _ in looks.began]
    assert len({id(w) for w in watches}) == 4 and mine not in watches
    # Each knows all the training saw, and nothing of the goes before it.
    assert [had for _, had in looks.began] == [so_far] * 4
    assert first.asked == second.asked  # the same start, the same moves, the same eyes
    assert first.asked[:12] == first.asked[12:]


# ------------------------------------------------------------ criterion 3


def test_a_race_leaves_the_training_s_eyes_as_they_were(
    lab: Lab, looks: Looks, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = trained(lab, monkeypatch)
    mine, encoder = t.watch, t.encoder
    assert mine is not None and encoder is not None
    before = (mine.looks, mine.roles(), mine.parts(), mine.describe(), mine.ground.steps)
    seats_before = encoder.refresh()
    reads = encoder.screen
    assert reads == mine.parts
    t.compete([("A", racer(t))], goes=2, max_steps=20)
    assert t.watch is mine and looks.by(mine) == before[0]
    assert (
        mine.looks,
        mine.roles(),
        mine.parts(),
        mine.describe(),
        mine.ground.steps,
    ) == before
    assert encoder.screen == reads and encoder.variables == seats_before
    # And the training goes on with them.
    walking_right(t, monkeypatch)
    for _ in range(6):
        assert t.step()
    assert t.watch is mine and mine.looks > before[0]
    t.stop()


def test_so_does_a_race_that_ends_in_an_error(
    lab: Lab, looks: Looks, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = trained(lab, monkeypatch)
    mine, encoder, entrant = t.watch, t.encoder, racer(t)
    assert mine is not None and encoder is not None
    asked = 0

    def failing(_state: State) -> int:
        nonlocal asked
        asked += 1
        if asked > 5:
            raise ValueError("a brain that breaks")
        return entrant.walk

    monkeypatch.setattr(entrant, "greedy", failing)
    with pytest.raises(ValueError, match="a brain that breaks"):
        t.compete([("A", entrant)], goes=1, max_steps=20)
    assert encoder.screen == mine.parts and t.watch is mine


# ------------------------------------------------------------ criterion 4


def found(lab: Lab) -> PlayerFinding:
    finding = find_player_in_game(lab.connection, ["left", "right", "a"])
    assert finding is not None and finding.confidence >= Confidence.MEDIUM
    return finding


def test_a_race_before_any_training_looks_with_fresh_eyes(lab: Lab, looks: Looks) -> None:
    t = lab.training()
    lab.connect()
    knowledge, encoder = lab.discovery.knowledge, t.encoder
    assert knowledge is not None and encoder is not None
    knowledge.player = found(lab)
    for _ in range(2):  # what the game has said its buttons fire is known to the race
        t.shooting.told(["right"], {"a": [Fired(0, (4, 4), 5.0)]})
    entrant = racer(t)
    t.compete([("A", entrant)], goes=1, max_steps=20)
    (watch, had), *_ = looks.began
    assert had == 0 and watch.lines.lines == t.shooting.lines == {0}
    assert all(entrant.asked[1:]) and len(set(entrant.asked)) >= 2
    # No training looked yet: it has no eyes from the race, and the encoder goes back to
    # reading no screen.
    assert t.watch is None and not encoder.sees_screen


@pytest.mark.parametrize("why", ["unknown", "unsure", "no picture"])
def test_an_ai_that_cannot_see_itself_races_as_before(lab: Lab, looks: Looks, why: str) -> None:
    t = lab.training()
    lab.connect()
    knowledge, encoder = lab.discovery.knowledge, t.encoder
    assert knowledge is not None and encoder is not None
    if why != "unknown":
        knowledge.player = found(lab)
    if why == "unsure":
        sure = knowledge.player
        assert sure is not None
        knowledge.player = PlayerFinding(
            sure.kind, sure.start, frozenset({"left"}), sure.tried, Confidence.LOW, sure.colours
        )
    if why == "no picture":
        player = knowledge.player
        lab.connection.disconnect()
        lab.connect(
            capabilities=Capabilities(
                memory_read=True, input=True, frame_advance=True, save_states=True
            )
        )
        knowledge = lab.discovery.knowledge
        assert knowledge is not None
        knowledge.player = player
    entrant = racer(t)
    result = t.compete([("A", entrant)], goes=1, max_steps=10)["A"][0]
    assert result.steps == 10 and entrant.asked == [()] * 10
    assert not looks.seen and not looks.began
    assert t.encoder is not None and not t.encoder.sees_screen


# ------------------------------------------------------------ the copy itself


def test_a_twin_knows_what_the_watch_does_and_is_apart_from_it(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = trained(lab, monkeypatch)
    mine = t.watch
    assert mine is not None
    twin = mine.twin()
    assert twin is not mine and twin.player == mine.player
    assert (twin.looks, twin.roles(), twin.parts()) == (mine.looks, mine.roles(), mine.parts())
    assert twin.lines.lines == mine.lines.lines and twin.ground.steps == mine.ground.steps
    frame = lab.connection.call(lambda a: a.capture_frame())
    before = (mine.looks, mine.ground.steps, mine.parts())
    twin.begin_go()
    for _ in range(3):
        twin.look(frame)
    assert twin.looks == before[0] + 3
    assert (mine.looks, mine.ground.steps, mine.parts()) == before


def test_a_twin_says_nothing_in_the_log(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # What costs a life in a race is no news of the AI's learning.
    t = trained(lab, monkeypatch)
    assert t.watch is not None
    frame = lab.connection.call(lambda a: a.capture_frame())

    def loses_a_life(watch: ScreenWatch) -> list[str]:
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="retro_ai_lab.training.vision"):
            watch.begin_go()
            watch.look(frame)
            watch.look(frame, lost=1)
        return [rec.getMessage() for rec in caplog.records]

    assert loses_a_life(t.watch.twin()) == []
    assert any(line.startswith("A life was lost") for line in loses_a_life(t.watch))
