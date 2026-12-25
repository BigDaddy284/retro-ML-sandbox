"""T-1213: a go asks the game what its buttons fire, and the answers are counted and
kept with the game."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.training import episode
from retro_ai_lab.training import service as service_module
from retro_ai_lab.training.episode import FIRE_EVERY, HELD_AT, NOW_SLOT
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.shooting import ENOUGH, MOST, TOLD, FireAnswers, Fired
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding import Knowledge
from tests.unit.training import test_diagonal_moves as saving
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_diagonals_asked import seen
from tests.unit.training.test_held_asked import go, play
from tests.unit.training.test_last_chance_in_a_go import LOG, said

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
service_lab = saving.lab  # the training service with its stores (pytest fixture)

E, NE, N, NW, WEST = range(5)
SINGLES = [("right",), ("left",), ("up",), ("down",)]
PAIRS = [("up", "right"), ("up", "left"), ("down", "right"), ("down", "left")]
PAD = ActionSpace.from_buttons(["up", "down", "left", "right", "a", "b"])
Said = Mapping[str, tuple[Fired, ...]]


def shot(way: int, size: tuple[int, int] = (6, 4), speed: float = 4.0) -> Fired:
    return Fired(way, size, speed)


# ------------------------------------------------------------ the count


def test_a_way_is_one_to_fire_once_two_askings_saw_it() -> None:
    assert (TOLD, ENOUGH, MOST) == (2, 3, 60)
    told = FireAnswers()
    assert told.lines == frozenset() and not told.any
    told.told(("right",), {"a": (), "b": (shot(E), shot(E))})  # two in a row, one asking
    assert told.lines == frozenset() and told.any
    told.told(("right",), {"a": (), "b": (shot(E),)})
    assert told.lines == frozenset({E})
    # From one way held and another: the same way flown.
    told.told(("up",), {"b": (shot(WEST),)})
    told.told(("left",), {"b": (shot(WEST),)})
    assert told.lines == frozenset({E, WEST})


def test_what_a_button_sends_while_a_way_is_held() -> None:
    told = FireAnswers()
    for _ in range(2):
        told.told(("up", "right"), {"a": (), "b": (shot(NE),)})
    told.told(("up", "right"), {"a": (), "b": (shot(N),)})  # a stray one
    assert told.sends("b", ("up", "right")) == frozenset({NE})
    assert told.sends("b", ("right", "up")) == frozenset({NE})  # in any order
    assert told.sends("a", ("up", "right")) == frozenset()
    assert told.sends("b", ("down",)) == frozenset()
    # The biggest it was seen, and how fast it flew.
    told.told(("up", "right"), {"b": (shot(NE, (8, 3), 5.0),)})
    assert told.looks("b", NE) == ((8, 4), 5.0)
    assert told.looks("a", NE) is None


def test_each_way_is_asked_in_turn_until_read_enough() -> None:
    told = FireAnswers()
    asked = []
    while (way := told.next_way(PAD)) is not None:
        asked.append(way)
        told.told(way, {"b": ()})
    assert asked == SINGLES * ENOUGH
    assert not told.any
    # The diagonals join once the moves hold them, and only they are left to ask.
    wide = PAD.with_diagonals()
    more = []
    while (way := told.next_way(wide)) is not None:
        more.append(way)
        told.told(way, {"b": ()})
    assert more == PAIRS * ENOUGH


def test_an_asking_that_could_not_be_read_waits_its_turn_and_uses_up_the_askings() -> None:
    told = FireAnswers()
    first = told.next_way(PAD)
    assert first == ("right",)
    told.told(first, {})
    assert told.next_way(PAD) == ("left",)  # the others first
    told = FireAnswers()
    for _ in range(MOST):
        way = told.next_way(PAD)
        assert way is not None
        told.told(way, {})
    assert told.next_way(PAD) is None


def test_moves_with_no_button_or_no_direction_have_nothing_to_ask() -> None:
    told = FireAnswers()
    assert told.next_way(ActionSpace.from_buttons(["left", "right"])) is None
    assert told.next_way(ActionSpace.from_buttons(["a", "b"])) is None
    assert told.next_way(ActionSpace.from_buttons(["left", "a"])) == ("left",)


def test_the_count_is_written_and_read_back() -> None:
    told = FireAnswers()
    for _ in range(2):
        told.told(("up", "right"), {"a": (), "b": (shot(NE, (5, 1), 4.5),)})
    told.told(("left",), {})
    data = told.to_dict()
    again = FireAnswers.from_dict(data)
    assert again.to_dict() == data
    assert again.lines == {NE} and again.looks("b", NE) == ((5, 1), 4.5)
    assert again.sends("b", ("up", "right")) == {NE}
    assert again.next_way(PAD) == told.next_way(PAD) == ("right",)
    k = Knowledge("game")
    assert k.fires is None
    k.fires = data
    assert Knowledge.from_dict(k.to_dict()).fires == data
    old = k.to_dict()
    del old["fires"]
    assert Knowledge.from_dict(old).fires is None
    old["fires"] = [1]
    with pytest.raises(ConfigurationError, match="fires"):
        Knowledge.from_dict(old)


def test_shots_against_the_way_held_are_dropped_from_an_older_record() -> None:
    """T-1234: what went by with the background as the player ran was taken for a shot."""
    told = FireAnswers()
    for _ in range(2):
        told.told(("right",), {"a": (shot(WEST),), "b": (shot(E),)})
        told.told(("left",), {"a": (shot(E),)})
        told.told(("up", "right"), {"a": (shot(WEST),)})
        told.told(("up",), {"b": (shot(E),)})  # fires ahead, whatever is held
        told.told(("right",), {"c": (shot(7),)})  # one step from the way held, round the circle
    data = told.to_dict()
    assert FireAnswers.from_dict(data).lines == {E, 7, WEST}  # a record of today is as it was
    del data["back"]
    old = FireAnswers.from_dict(data)
    assert old.lines == {E, 7} and old.buttons == {"b", "c"}
    assert old.looks("a", WEST) is None and old.looks("b", E) is not None
    # The ways that showed nothing else are asked about as if they had shown nothing.
    shown = {tuple(w["held"]): w["shown"] for w in old.to_dict()["ways"]}
    assert shown == {("right",): 4, ("left",): 0, ("up", "right"): 0, ("up",): 2}
    # Read again, it stays as it is.
    assert FireAnswers.from_dict(old.to_dict()).to_dict() == old.to_dict()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"ways": 3, "shots": []},
        {"ways": [{"held": ["a"], "read": 1, "tried": 1}], "shots": []},
        {"ways": [{"held": ["up"], "read": 2, "tried": 1}], "shots": []},
        {"ways": [{"held": ["up"], "read": True, "tried": 1}], "shots": []},
        {"ways": [], "shots": [{"button": "b", "held": ["up"], "way": 8, "times": 1}]},
        {"ways": [], "shots": [{"button": "b", "held": ["up"], "way": 2, "times": 0}]},
    ],
)
def test_a_bad_record_is_refused(bad: object) -> None:
    with pytest.raises(ConfigurationError):
        FireAnswers.from_dict(bad)  # type: ignore[arg-type]


# ------------------------------------------------------------ the go


class Asked:
    """Stands before ``fired`` in the runner: notes each asking and the game as it was."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, lab: going_back.Lab, answer: Said | str | None
    ) -> None:
        self.real, self.lab, self.answer = episode.fired, lab, answer
        self.calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.games: list[bytes] = []
        monkeypatch.setattr(episode, "fired", self)

    def __call__(
        self, connection: object, slot: str, buttons: object, toward: object, **kw: object
    ) -> object:
        assert connection is self.lab.connection and slot == NOW_SLOT
        self.calls.append((tuple(buttons), tuple(toward)))  # type: ignore[arg-type]
        self.games.append(self.lab.game.snapshot())
        if self.answer == "game":
            return self.real(connection, slot, buttons, toward, **kw)  # type: ignore[arg-type]
        return self.answer


@pytest.fixture
def watched(lab: going_back.Lab) -> Iterator[going_back.Lab]:
    lab.teach()
    yield lab


def standing(lab: going_back.Lab, told: FireAnswers | None, steps: int) -> episode.EpisodeRunner:
    """A go whose player stands where it starts."""
    r = go(lab, None, watch=seen(lab), shooting=told)
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * steps)
    return r


def test_a_go_asks_every_sixty_steps_and_is_played_as_before(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab = watched
    assert (HELD_AT, FIRE_EVERY) == (60, 60)
    plain = play(standing(lab, None, 200), lab, 190)
    asked = Asked(monkeypatch, lab, "game")
    told = FireAnswers()
    r = standing(lab, told, 200)
    at: list[int] = []
    played: list[bytes] = []
    with caplog.at_level(logging.INFO, logger=LOG):
        for i in range(190):
            was = len(asked.calls)
            played += play(r, lab, 1)
            if len(asked.calls) != was:
                at.append(i)
    assert at == [60, 120, 180]
    assert played == plain  # the game was put back each time
    ways = [way for _, way in asked.calls]
    assert len(set(ways)) == 3 and set(ways) <= set(SINGLES)
    buttons = {b for b, _ in asked.calls}
    assert len(buttons) == 1 and not set(*buttons) & {"up", "down", "left", "right"}
    assert not told.any  # the practice game's player fires nothing
    lines = [m for m in said(caplog) if "fire" in m]
    assert len(lines) == 3
    assert lines[0].endswith("nothing.")


def test_a_shot_is_said_and_counted(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab = watched
    Asked(monkeypatch, lab, {"a": (), "b": (shot(E),)})
    told = FireAnswers()
    with caplog.at_level(logging.INFO, logger=LOG):
        play(standing(lab, told, 130), lab, 121)
    assert told.lines == {E}
    lines = [m for m in said(caplog) if "fire" in m]
    assert lines[0].endswith("b sends a shot right (6 by 4 pixels, 4.0 a frame).")
    assert lines[-1] == "The AI can fire right: the game showed it twice."


def test_nothing_is_asked_until_the_player_is_followed(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Asked(monkeypatch, lab, {"b": ()})
    like = {"it": False}
    monkeypatch.setattr(ScreenWatch, "like_itself", property(lambda self: like["it"]))
    r = standing(lab, FireAnswers(), 200)
    play(r, lab, 80)
    assert asked.calls == []
    like["it"] = True
    play(r, lab, 1)
    assert len(asked.calls) == 1
    play(r, lab, 59)
    assert len(asked.calls) == 1
    play(r, lab, 1)
    assert len(asked.calls) == 2
    # Nor without a watch, nor once every way was read enough.
    asked.calls.clear()
    play(go(lab, None, shooting=FireAnswers()), lab, HELD_AT + 1)
    done = FireAnswers()
    while (way := done.next_way(lab.space)) is not None:
        done.told(way, {"b": ()})
    play(standing(lab, done, 70), lab, HELD_AT + 1)
    assert asked.calls == []


def test_a_lost_link_while_asking_ends_the_go(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    Asked(monkeypatch, lab, None)
    r = standing(lab, FireAnswers(), 70)
    play(r, lab, HELD_AT)
    assert not r.step()


def test_the_runner_wants_a_count(lab: going_back.Lab) -> None:
    with pytest.raises(ConfigurationError, match="shooting"):
        lab.runner(shooting=3)


# ------------------------------------------------------------ the service


def a_known_player(k: Knowledge, monkeypatch: pytest.MonkeyPatch) -> None:
    from retro_ai_lab.understanding.knowledge import Confidence
    from retro_ai_lab.understanding.player import PlayerFinding

    k.player = PlayerFinding(None, (31, 45), frozenset({"left", "right"}), 2, Confidence.MEDIUM)
    monkeypatch.setattr(service_module, "find_player_in_game", lambda *a, **kw: None)


def a_go(t: service_module.TrainingService) -> None:
    finished = t.episodes
    for _ in range(5000):
        if t.episodes > finished:
            return
        assert t.step()
    raise AssertionError("the go did not end")


def test_the_service_keeps_the_answers_with_the_game(
    service_lab: saving.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = service_lab
    k = saving.first_connect(lab)
    a_known_player(k, monkeypatch)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t._runner is not None and t._runner._shooting is t.shooting  # its goes ask
    a_go(t)
    assert k.fires is None  # no shot seen: nothing kept
    t.shooting.told(("right",), {"b": (shot(E),)})
    a_go(t)
    kept = t.shooting.to_dict()
    assert k.fires == kept
    t.stop()
    # Read back with the game, and gone on from.
    lab.connection.disconnect()
    lab.connection.connect("fake", seed=3)
    k2 = lab.discovery.knowledge
    assert k2 is not None and k2.fires == kept and t.shooting.to_dict() == kept


def test_a_bad_record_is_set_aside(
    service_lab: saving.Lab, caplog: pytest.LogCaptureFixture
) -> None:
    lab = service_lab
    k = saving.first_connect(lab)
    k.fires = {"ways": 3}
    lab.discovery.save()
    lab.connection.disconnect()
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training.service"):
        lab.connection.connect("fake", seed=3)
    again = lab.discovery.knowledge
    assert again is not None and again.fires is None and not lab.training.shooting.any
    assert any("what the AI's buttons fire" in r.getMessage() for r in caplog.records)
