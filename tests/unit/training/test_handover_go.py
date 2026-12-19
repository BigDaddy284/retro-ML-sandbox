"""T-1183: a go of the AI's own can be handed over part of the way along.

Where the way the AI remembers has stopped getting better, a go of its own from the
level's start practises only the first part of the game. Handed over at a step of the
way, the brain practises where the way goes: the way's first steps are played as a
way is, then the brain plays on alone, with no going back, and the way is left as it
was.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.training.episode import EpisodeResult
from retro_ai_lab.training.route import WAKE
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, Lab, steps
from tests.unit.training.test_own_go import WAY, as_it_is, with_a_way
from tests.unit.training.test_remembered_way import planted, remembering

lab = going_back.lab  # the practice game behind the real services (pytest fixture)


def test_a_handover_plays_the_way_up_to_the_step(lab: Lab) -> None:
    r, route, _ = with_a_way(lab)
    jump = lab.move("a", "right")
    lab.agent.script.extend([jump] * 3)
    asked = lab.agent.asked
    r.begin(own=True, handover=12)
    assert r.own and r.remembered == 0
    played = []
    for _ in range(12):
        assert r.step()
        played.append(r.last_action)
    assert played == list(route.moves[:12]) and lab.agent.asked == asked
    assert r.step() and lab.agent.asked == asked + 1 and r.last_action == jump
    assert r.own_steps == 1  # the steps handed over count as the way's
    result = r.finish()
    assert (result.handover, result.remembered, result.own) == (12, 0, True)


def test_a_handover_goes_back_for_nothing_and_leaves_the_way(lab: Lab) -> None:
    r, route, harness = with_a_way(lab)
    before = as_it_is(route)
    r.begin(own=True, handover=20)
    lab.loaded.clear()
    played = 0
    while played < 300 and r.step():
        played += 1
    assert lab.game.state.x > 0 and lab.loaded == [] and r.times_back == 0
    result = r.finish()
    assert result.setbacks >= 1  # it walked on into the gap and nothing went back
    assert (result.ways_sought, result.ways_ahead, result.pressed_on) == (0, 0, 0)
    assert as_it_is(route) == before and harness.taken == 1


def test_a_handover_past_the_way_s_end_plays_the_whole_way(lab: Lab) -> None:
    r, _, _ = with_a_way(lab)
    asked = lab.agent.asked
    r.begin(own=True, handover=WAY + 20)
    steps(r, WAY)
    assert lab.agent.asked == asked
    assert r.step() and lab.agent.asked == asked + 1
    assert r.finish().handover == WAY


def test_no_way_or_a_way_from_another_start_hands_over_nothing(lab: Lab) -> None:
    r, route, harness = remembering(lab)
    asked = lab.agent.asked
    r.begin(own=True, handover=10)  # nothing remembered yet
    assert r.step() and lab.agent.asked == asked + 1
    assert r.finish().handover == 0
    planted(route, harness, [lab.move("right")] * WAY)
    harness.checkpoint()  # the goes now start somewhere else
    asked = lab.agent.asked
    r.begin(own=True, handover=10)
    assert r.step() and lab.agent.asked == asked + 1
    assert r.finish().handover == 0
    assert route.moves == (lab.move("right"),) * WAY  # an own go forgets nothing either


def test_a_handover_leaves_no_wake_press_half_done(lab: Lab) -> None:
    r, route, harness = remembering(lab)
    walk = lab.move("right")
    # A way paid up to step 8, then a wake press at step 10 and more after it.
    route.begin((harness.slot, harness.taken))
    for count, move in enumerate([walk] * 8, start=1):
        route.did(move, count)
    route.did(walk, 8)
    route.woke(8)
    for _ in range(5):
        route.did(walk, 8)
    route.did(walk, 20)
    assert route.end() and route.moves[9] == WAKE
    assert route.whole_up_to(12) == 9 and route.whole_up_to(8) == 8
    r.begin(own=True, handover=12)
    asked = lab.agent.asked
    steps(r, 9)
    assert lab.agent.asked == asked and r.unsticks == 0  # the press was not made
    assert r.step() and lab.agent.asked == asked + 1
    assert r.finish().handover == 9


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        ({"handover": 5}, "handover needs own"),
        ({"own": True, "handover": -1}, "handover must be"),
        ({"own": True, "handover": 2.5}, "handover must be"),
        ({"own": True, "handover": True}, "handover must be"),
    ],
)
def test_handover_needs_own_and_a_whole_number(lab: Lab, kw: dict[str, object], words: str) -> None:
    r, _, _ = with_a_way(lab)
    with pytest.raises(ConfigurationError, match=words):
        r.begin(**kw)  # type: ignore[arg-type]
    assert not r.running


def test_the_record_says_where_it_handed_over(lab: Lab) -> None:
    r, _, _ = with_a_way(lab)
    r.begin(own=True, handover=7)
    steps(r, 8)
    result = r.finish()
    assert result.describe_own() == ", played on its own from step 7 of the way it remembers"
    assert EpisodeResult.from_dict(result.to_dict()).handover == 7
    older = result.to_dict()
    del older["handover"]
    assert EpisodeResult.from_dict(older).handover == 0
    r.begin(own=True)
    steps(r, 3)
    alone = r.finish()
    assert alone.handover == 0 and alone.describe_own() == ", played on its own"
