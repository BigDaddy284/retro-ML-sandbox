"""T-1101: the review keeps a life count that is gained one at a time.

The rule is tested where it lives (``tests/unit/understanding``); this is the
discovery service acting on it, with the statistics handed to it as the review
hands them (``stats_of``).
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation.diff import ByteStats
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.services.discovery import BOUNCES
from retro_ai_lab.understanding import Variable, VariableKind

REAL, LANE, JUMPY, SIGN = 40, 41, 42, 43
# The real-game log's own life count when the AI dropped it (3 Dec, seed 2).
GAINED = ByteStats(
    samples=31456,
    changes=76,
    ups=30,
    downs=46,
    unit_hops=76,
    top_rises=16,
    minimum=0,
    maximum=5,
    distinct={0, 1, 2, 3, 4, 5},
)
# The same sums on a byte that moves every twenty steps: a lane, a cursor, a gauge.
WEAVES = ByteStats(
    samples=1520,
    changes=76,
    ups=30,
    downs=46,
    unit_hops=76,
    top_rises=16,
    minimum=0,
    maximum=3,
    distinct={0, 1, 2, 3},
)
# As seldom and by one each time, on 0, 1 and 255: a small number with a sign.
SIGNED = ByteStats(
    samples=31456,
    changes=76,
    ups=30,
    downs=46,
    unit_hops=76,
    top_rises=16,
    minimum=0,
    maximum=255,
    distinct={0, 1, 255},
)
# And on one that is as seldom as the real one and has moved by more than one.
JUMPS = ByteStats(
    samples=31456,
    changes=76,
    ups=30,
    downs=46,
    unit_hops=70,
    top_rises=16,
    minimum=0,
    maximum=5,
    distinct={0, 1, 2, 3, 4, 5},
)


@pytest.fixture
def discovery() -> DiscoveryService:
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    service = DiscoveryService(
        connection, observation, bus, review_every=10**9, experiment_every=None
    )
    connection.connect("fake", seed=2)
    return service


def _lives(discovery: DiscoveryService, offset: int, name: str) -> Variable:
    k = discovery.knowledge
    assert k is not None
    return k.propose("ram", offset, kind=VariableKind.LIVES, name=name)


def test_the_review_keeps_a_life_count_gained_one_at_a_time(discovery: DiscoveryService) -> None:
    k = discovery.knowledge
    assert k is not None
    real = _lives(discovery, REAL, "Lives")
    lane = _lives(discovery, LANE, "Lane as lives")
    jumpy = _lives(discovery, JUMPY, "Jumps as lives")
    sign = _lives(discovery, SIGN, "A sign as lives")
    stats = {
        ("ram", REAL): GAINED,
        ("ram", LANE): WEAVES,
        ("ram", JUMPY): JUMPS,
        ("ram", SIGN): SIGNED,
    }

    changed, questioned = discovery._doubt_bouncing(frame=5, stats_of=stats)
    assert {v.id for v in changed} == {lane.id, jumpy.id, sign.id} and questioned == ()
    assert k.get(lane.id).evidence[-1].kind == BOUNCES
    assert k.get(jumpy.id).evidence[-1].kind == BOUNCES
    assert k.get(sign.id).evidence[-1].kind == BOUNCES
    # The real one has no mark against it: before T-1101 this was "went up 30 times and
    # down 46", a doubt at one review and gone at the next.
    assert not k.get(real.id).evidence

    changed, questioned = discovery._doubt_bouncing(stats_of=stats)
    assert {v.id for v in changed} == {lane.id, jumpy.id, sign.id}
    assert k.get(lane.id).rejected and k.get(jumpy.id).rejected and k.get(sign.id).rejected
    assert not k.get(real.id).rejected and not k.get(real.id).evidence
    assert discovery._doubt_bouncing(stats_of=stats) == ((), ())  # however often it looks
