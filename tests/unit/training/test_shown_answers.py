"""T-1219: an asking that shows no shot at all settles nothing in a game that fires."""

from __future__ import annotations

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.training.shooting import ENOUGH, MOST, SURE, FireAnswers
from tests.unit.training.test_fire_answers import PAD, SINGLES, Said, shot

E, NE, N, NW, WEST = range(5)
ACROSS = ActionSpace.from_buttons(["left", "right", "b"])
UP_TOO = ActionSpace.from_buttons(["left", "right", "up", "a", "b"])
UP_ONLY = ActionSpace.from_buttons(["up", "a", "b"])
NOTHING: Said = {"a": (), "b": ()}


def fires_right() -> FireAnswers:
    """A game seen to fire right, read enough with right held."""
    told = FireAnswers()
    for _ in range(ENOUGH):
        told.told(("right",), {"a": (), "b": (shot(E),)})
    assert told.lines == {E}
    return told


def test_askings_that_show_no_shot_leave_the_way_open() -> None:
    told = fires_right()
    for _ in range(SURE + 5):
        assert told.next_way(ACROSS) == ("left",)
        told.told(("left",), NOTHING)
    assert told.next_way(ACROSS) == ("left",)
    # Seen at last, and twice: a line, and long since read enough.
    told.told(("left",), {"a": (), "b": (shot(WEST),)})
    assert told.next_way(ACROSS) == ("left",)
    told.told(("left",), {"a": (), "b": (shot(WEST),)})
    assert told.lines == {E, WEST}
    assert told.next_way(ACROSS) is None


def test_a_way_is_left_after_ten_askings_that_showed_a_shot_going_elsewhere() -> None:
    told = fires_right()
    for i in range(SURE - 1):
        told.told(("left",), {"a": (), "b": (shot(E),)})
        told.told(("left",), NOTHING if i % 2 else {})  # in between: nothing, or unread
        assert told.next_way(ACROSS) == ("left",)
    told.told(("left",), {"a": (shot(E),), "b": (shot(E), shot(E))})  # one asking, however many
    assert told.next_way(ACROSS) is None
    assert told.lines == {E}


def test_what_shows_is_counted_once_an_asking() -> None:
    told = fires_right()
    for _ in range(SURE // 2):
        told.told(("left",), {"a": (shot(E), shot(N)), "b": (shot(E), shot(E))})
    assert told.next_way(ACROSS) == ("left",)  # five askings, not ten or twenty shots


def test_a_known_line_and_a_game_without_shots_are_left_as_before() -> None:
    # Up is known from another way held: three readings, whatever they showed.
    told = fires_right()
    for _ in range(2):
        told.told(("left",), {"b": (shot(N),)})
    assert N in told.lines
    asked = []
    while (way := told.next_way(UP_TOO)) is not None:
        asked.append(way)
        told.told(way, NOTHING)
    assert asked.count(("up",)) == ENOUGH
    assert asked.count(("left",)) > SURE  # its own shot unseen: asked to the end
    # No shot at all: three readings a way.
    quiet = FireAnswers()
    asked = []
    while (way := quiet.next_way(PAD)) is not None:
        asked.append(way)
        quiet.told(way, NOTHING)
    assert asked == SINGLES * ENOUGH


def test_the_askings_still_have_an_end() -> None:
    told = fires_right()
    count = ENOUGH
    while (way := told.next_way(PAD)) is not None:
        told.told(way, NOTHING)
        count += 1
    assert count == MOST


def test_what_showed_is_written_and_read_back() -> None:
    told = fires_right()
    for _ in range(4):
        told.told(("left",), {"b": (shot(E),)})
    told.told(("left",), {"b": (shot(N),)})  # once another way: a shot all the same
    told.told(("left",), NOTHING)
    told.told(("up",), NOTHING)
    data = told.to_dict()
    ways = {tuple(item["held"]): item for item in data["ways"]}
    assert ways[("right",)] == {"held": ["right"], "read": 3, "tried": 3, "shown": 3}
    assert ways[("left",)] == {"held": ["left"], "read": 6, "tried": 6, "shown": 5}
    assert ways[("up",)] == {"held": ["up"], "read": 1, "tried": 1, "shown": 0}
    again = FireAnswers.from_dict(data)
    assert again.to_dict() == data
    for _ in range(SURE - 5):
        assert again.next_way(ACROSS) == ("left",)
        again.told(("left",), {"b": (shot(E),)})
    assert again.next_way(ACROSS) is None


def test_a_record_from_before_reopens_a_way_given_up_on_nothing() -> None:
    told = fires_right()
    for _ in range(SURE):
        told.told(("left",), NOTHING)  # ten readings, no shot: given up before this
    for _ in range(SURE):
        told.told(("up",), {"a": (shot(E),), "b": (shot(E), shot(N))})
    for i in range(SURE):
        told.told(("down",), {"a": (shot(E),), "b": (shot(N),)} if i < 4 else NOTHING)
    old = told.to_dict()
    for item in old["ways"]:
        del item["shown"]
    again = FireAnswers.from_dict(old)
    # Left showed nothing: open again. Up showed a shot ten times: still settled.
    assert again.next_way(ACROSS) == ("left",)
    assert again.next_way(UP_ONLY) is None
    again.told(("left",), {"b": (shot(WEST),)})
    again.told(("left",), {"b": (shot(WEST),)})
    assert again.next_way(ACROSS) is None
    # The least the shots allow: the most often one button's shot went one way.
    ways = {
        tuple(item["held"]): item["shown"] for item in FireAnswers.from_dict(old).to_dict()["ways"]
    }
    assert ways == {("right",): 3, ("left",): 0, ("up",): SURE, ("down",): 4}


def test_a_record_from_before_shows_no_more_than_was_read() -> None:
    old = {
        "ways": [{"held": ["right"], "read": 1, "tried": 2}],
        "shots": [
            {"button": "b", "held": ["right"], "way": E, "times": 3, "size": [6, 4], "speed": 4.0}
        ],
    }
    data = FireAnswers.from_dict(old).to_dict()
    assert data["ways"] == [{"held": ["right"], "read": 1, "tried": 2, "shown": 1}]
    assert FireAnswers.from_dict(data).to_dict() == data


@pytest.mark.parametrize("shown", [-1, 4, True, "2", 1.0])
def test_a_bad_count_of_what_showed_is_refused(shown: object) -> None:
    data = fires_right().to_dict()
    data["ways"][0]["shown"] = shown
    with pytest.raises(ConfigurationError):
        FireAnswers.from_dict(data)
