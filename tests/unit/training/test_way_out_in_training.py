"""T-1251: training's goes look for the way out of a room, and races do not."""

from __future__ import annotations

import pytest

from retro_ai_lab.learning import QLearningAgent, Settings
from retro_ai_lab.training import TrainingService, episode
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.training.way_out import CAMERA_QUIET, WAIT, Search
from tests.unit.training import test_lessons_in_training as in_training
from tests.unit.training.test_lessons_in_training import Lab, a_go, standing, the_score_pays

lab = in_training.lab  # the practice game behind the real services (pytest fixture)


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Every search asked, answered without playing: it finds nothing."""
    out: list[dict[str, object]] = []

    def find(connection: object, slot: str, space: object, **kw: object) -> Search:
        out.append(kw)
        return Search(tries=56)

    monkeypatch.setattr(episode, "find_way_out", find)
    monkeypatch.setattr(ScreenWatch, "quiet_looks", property(lambda self: CAMERA_QUIET))
    return out


def training(lab: Lab, monkeypatch: pytest.MonkeyPatch, **kw: int) -> TrainingService:
    t = lab.training(max_steps=WAIT + 30, unstick_after=None, **kw)
    lab.connect()
    standing(t, monkeypatch)
    monkeypatch.setattr(t, "_taught", lambda: None)  # nothing but the brain, which stands
    return t


def test_goes_look_for_the_way_out_while_the_score_row_pays(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, searches: list[dict[str, object]]
) -> None:
    t = training(lab, monkeypatch)
    a_go(t)
    assert searches == []  # no row that pays for the score
    the_score_pays(lab)
    a_go(t)
    (asked,) = searches
    assert asked["score"].name == "Points"  # type: ignore[attr-defined]
    # The wait is twice as long now, in the goes after it too.
    a_go(t)
    assert len(searches) == 1
    t.stop()


def test_another_game_begins_afresh(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, searches: list[dict[str, object]]
) -> None:
    t = training(lab, monkeypatch)
    the_score_pays(lab)
    a_go(t)
    a_go(t)
    assert t._way_out is not None and t._way_out.wait > WAIT
    t.stop()
    lab.connection.disconnect()
    lab.connect()
    assert t._way_out is not None and t._way_out.wait == WAIT


def test_none_where_going_back_is_off(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, searches: list[dict[str, object]]
) -> None:
    t = training(lab, monkeypatch, ways_per_go=0)
    the_score_pays(lab)
    a_go(t)
    a_go(t)
    assert searches == []
    t.stop()


def test_a_race_has_none(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, searches: list[dict[str, object]]
) -> None:
    t = training(lab, monkeypatch)
    the_score_pays(lab)
    a_go(t)
    t.stop()
    searches.clear()
    assert t.space is not None
    t.compete([("A", QLearningAgent(t.space, Settings(), seed=1))], goes=1, max_steps=WAIT + 30)
    assert searches == []
