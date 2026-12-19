"""T-1187: a go handed over part of the way along plays the way past a life it loses.

On Boss's PC (19 Dec) Balloon Fight's goes handed over at steps 870 to 3,835 all
lost the way at the life that went at step 801, and the brain took over there in
every one: they ended alike, and the record named steps the brain never reached.
"""

from __future__ import annotations

from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, Lab, steps
from tests.unit.training.test_own_go import with_a_way
from tests.unit.training.test_remembered_way import planted

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LONG = 60  # steps of a planted way that walks right on past the first gap's life


def into_the_gap(lab: Lab):  # type: ignore[no-untyped-def]
    r, route, harness = with_a_way(lab)
    planted(route, harness, [lab.move("right")] * LONG)
    return r, route


def test_the_way_is_played_on_past_a_life_up_to_the_step_drawn(lab: Lab) -> None:
    r, route = into_the_gap(lab)
    handover = 50
    assert DIED_AT < handover < LONG
    r.begin(own=True, handover=handover)
    asked = lab.agent.asked
    played = 0
    while lab.agent.asked == asked and played < 3 * LONG:
        assert r.step()
        played += 1
    assert lab.agent.asked == asked + 1  # the brain chose this step: the first of its own
    assert r.steps - r.own_steps == handover  # every step before it was the way's
    result = r.finish()
    assert result.setbacks >= 1  # the life on the way went
    assert result.handover == handover and r.times_back == 0
    assert route.moves == (lab.move("right"),) * LONG  # the way is as it was


def test_the_record_says_how_much_of_the_way_was_played(lab: Lab) -> None:
    r, _, _ = with_a_way(lab)
    r.begin(own=True, handover=20)
    steps(r, 5)
    assert r.finish().handover == 5
