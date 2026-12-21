"""T-1199: the score rises that follow a lined-up, aimed step are counted.

The brain sees an enemy on one of its firing lines and whether it is aiming along it
(T-1197). Whether that teaches it to shoot what it can hit shows in when its score
goes up: a go counts its own steps that were aimed along a line with an enemy on it,
its score rises, and the rises that came within ``KILL_SOON`` steps after such a step.
Steps played from the way it remembers count for none of them.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.learning import State
from retro_ai_lab.training import EpisodeResult, EpisodeRunner
from retro_ai_lab.training.episode import KILL_SOON
from tests.unit.training import test_episode as episode
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_own_go import with_a_way

lab = episode.lab  # the toy racer behind the real services (pytest fixture)
practice = going_back.lab  # the practice game, for a way remembered


def seated(n: int, line: int, aim: int) -> State:
    """A state with the two firing seats; ``n`` keeps each state its own, so the go
    never stands still."""
    return State((("n", n), ("screen:line", line), ("screen:aim", aim)))


def scripted(
    r: EpisodeRunner,
    monkeypatch: pytest.MonkeyPatch,
    seats: dict[int, tuple[int, int]],
    scored_at: dict[int, int],
) -> list[int]:
    """Step n (1-based) acts on the state seated ``seats[n]`` (no enemy on a line when
    absent) and its score rises ``scored_at[n]`` times. Returns the count of states
    read, for the test to check the script ran as written."""
    read = [0]

    def encode(_snapshot: object) -> State:
        read[0] += 1  # the go's start reads the state of step 1, each step the next
        line, aim = seats.get(read[0], (0, 0))
        return seated(read[0], line, aim)

    monkeypatch.setattr(r._encoder, "encode", encode)
    monkeypatch.setattr(r.signals, "take_scores", lambda: scored_at.get(r.steps + 1, 0))
    return read


def test_a_go_counts_rises_soon_after_an_aimed_step(
    lab: episode.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connection.connect("fake", seed=3)
    episode.teach(lab)
    r = episode.runner(lab, frames_per_step=4, max_steps=40)
    assert KILL_SOON == 12
    seats = {
        3: (2, 2),  # an enemy on line 1 (east), the last shot went along it: aimed
        5: (1, 1),  # an enemy on a line, the shot went another way: not aimed
        6: (0, 0),
        20: (3, 2),  # aimed again
        30: (4, 1),
    }
    scored_at = {
        2: 1,  # before the aimed step
        3: 1,  # in the aimed step itself: the shot had not flown yet
        4: 2,  # one step after
        15: 1,  # 12 steps after step 3
        16: 1,  # 13 after: too late
        21: 1,  # 1 after step 20
        32: 1,  # 12 after step 20
        33: 1,  # 13 after step 20
    }
    read = scripted(r, monkeypatch, seats, scored_at)
    r.begin()
    for _ in range(35):
        assert r.step()
    assert read[0] == r.steps + 1  # every step acted on the state scripted for it
    result = r.finish()
    assert result.own_steps == 35
    assert result.aimed_steps == 2
    assert result.scored == 9
    assert result.scored_after_aimed == 5  # steps 4 (two), 15, 21 and 32


def test_a_go_with_nothing_aimed_counts_no_rise_after(
    lab: episode.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connection.connect("fake", seed=3)
    episode.teach(lab)
    r = episode.runner(lab, frames_per_step=4, max_steps=40)
    scripted(r, monkeypatch, {n: (2, 1) for n in range(1, 11)}, {n: 1 for n in range(1, 11)})
    r.begin()
    for _ in range(10):
        assert r.step()
    result = r.finish()
    assert (result.own_steps, result.aimed_steps, result.scored) == (10, 0, 10)
    assert result.scored_after_aimed == 0


def test_the_counts_start_afresh_each_go(lab: episode.Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.connection.connect("fake", seed=3)
    episode.teach(lab)
    r = episode.runner(lab, frames_per_step=4, max_steps=40)
    read = scripted(r, monkeypatch, {1: (1, 2)}, {2: 1})
    r.begin()
    for _ in range(3):
        assert r.step()
    first = r.finish()
    assert (first.own_steps, first.aimed_steps, first.scored, first.scored_after_aimed) == (
        3,
        1,
        1,
        1,
    )
    read[0] = 100  # the next go is seated with nothing on a line
    r.begin()
    for _ in range(3):
        assert r.step()
    second = r.finish()
    assert (second.own_steps, second.aimed_steps, second.scored) == (3, 0, 1)
    assert second.scored_after_aimed == 0  # step 2's rise is no longer soon after anything


def test_the_way_s_steps_count_for_nothing(
    practice: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, route, _ = with_a_way(practice)
    r.begin(own=True, handover=5)  # the way's first 5 steps, then the brain's
    read = [0]

    def encode(_snapshot: object) -> State:
        read[0] += 1
        return seated(read[0], 2, 2)  # every state aimed along a line with an enemy on it

    monkeypatch.setattr(r._encoder, "encode", encode)
    monkeypatch.setattr(r.signals, "take_scores", lambda: 1)  # and every step scores
    for _ in range(8):
        assert r.step()
    assert r.own_steps == 3
    result = r.finish()
    assert result.handover == 5 and result.own_steps == 3
    assert (result.aimed_steps, result.scored, result.scored_after_aimed) == (3, 3, 2)
    assert route.moves  # the way is still there, played and told nothing


def test_the_counts_are_kept_with_the_go_s_record() -> None:
    result = EpisodeResult(
        30, 120, 0.0, "max_steps", 9, own_steps=30, aimed_steps=4, scored=6, scored_after_aimed=3
    )
    d = result.to_dict()
    assert (d["own_steps"], d["aimed_steps"], d["scored"], d["scored_after_aimed"]) == (30, 4, 6, 3)
    assert EpisodeResult.from_dict(d) == result
    old = {"steps": 1, "frames": 4, "reward": 0.0, "ended_by": "stopped", "states_seen": 1}
    back = EpisodeResult.from_dict(old)  # a go saved before this task
    assert (back.own_steps, back.aimed_steps, back.scored, back.scored_after_aimed) == (0, 0, 0, 0)
