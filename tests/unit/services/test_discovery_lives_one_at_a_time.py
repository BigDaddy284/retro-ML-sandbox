"""T-1097: the review keeps a life count the sums speak against, and drops one
that falls by more than one. A person's word is kept and asked about.

The rules are tested where they live (``tests/unit/understanding``); this is the
discovery service acting on them, with the statistics handed to it as the review
hands them (``stats_of``), so each case is exactly the one meant.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation.diff import ByteStats
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.services.discovery import BOUNCES
from retro_ai_lab.understanding import Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.variables import FALLS_BY_MORE

REAL, CROSSING, SWORN, MIDDLE = 40, 41, 42, 43
# The real-game log's own life count: up 6, down 10, every rise to its top, none by more.
KEPT = ByteStats(samples=4911, changes=16, ups=6, downs=10, top_rises=6, distinct={0, 1, 2, 3})
# Something crossing the screen: mostly down, by two and three at a time.
FALLS = ByteStats(
    samples=4911, changes=48, ups=8, downs=40, top_rises=8, big_falls=22, distinct=set(range(10))
)
# Up and down about a middle.
BOUNCER = ByteStats(samples=4911, changes=16, ups=6, downs=10, top_rises=2, distinct={4, 5, 6, 7})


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


def _knowledge(discovery: DiscoveryService) -> Knowledge:
    k = discovery.knowledge
    assert k is not None
    return k


def _lives(discovery: DiscoveryService, offset: int, name: str) -> Variable:
    return _knowledge(discovery).propose("ram", offset, kind=VariableKind.LIVES, name=name)


def test_the_real_life_count_is_kept_and_what_falls_by_more_is_dropped(
    discovery: DiscoveryService, caplog: pytest.LogCaptureFixture
) -> None:
    k = _knowledge(discovery)
    real = _lives(discovery, REAL, "Lives")
    crossing = _lives(discovery, CROSSING, "Crossing as lives")
    middle = _lives(discovery, MIDDLE, "Middle as lives")
    sworn = _lives(discovery, SWORN, "Sworn lives")
    k.confirm(sworn.id)
    stats = {("ram", REAL): KEPT, ("ram", CROSSING): FALLS, ("ram", SWORN): FALLS}
    stats[("ram", MIDDLE)] = BOUNCER
    caplog.set_level(logging.INFO, logger="retro_ai_lab.services.discovery")

    changed, questioned = discovery._doubt_bouncing(frame=5, stats_of=stats)
    assert {v.id for v in changed} == {crossing.id, middle.id}
    doubt = k.get(crossing.id).evidence[-1]
    assert doubt.kind == FALLS_BY_MORE and doubt.frame == 5 and not k.get(crossing.id).rejected
    assert doubt.detail == (
        "Fell by more than one 22 times; a life count is lost one at a time. "
        "Once is a doubt; twice and the AI drops it."
    )
    assert k.get(middle.id).evidence[-1].kind == BOUNCES  # T-864, as it was
    # A person's word is kept and asked about, never overridden.
    assert [v.id for v in questioned] == [sworn.id]
    (question,) = discovery.questions
    assert question.var_id == sworn.id and question.reason == FALLS_BY_MORE
    assert question.text == (
        'You confirmed "Sworn lives", but it fell by more than one 22 times; a life count is '
        "lost one at a time. The AI keeps your word; if it is not a life count, pick it under "
        '"What the AI is doing" and press "No, that\'s wrong".'
    )
    # The real one has no mark against it: on main this was "went up 6 times and down 10".
    assert not any(e.kind in (BOUNCES, FALLS_BY_MORE) for e in k.get(real.id).evidence)

    # The next look drops the two. The real one and the sworn one stay.
    changed, questioned = discovery._doubt_bouncing(stats_of=stats)
    assert {v.id for v in changed} == {crossing.id, middle.id} and questioned == ()
    assert k.get(crossing.id).rejected and k.get(middle.id).rejected
    assert "Rejected by the AI." in k.get(crossing.id).evidence[-1].detail
    assert not k.get(real.id).rejected and not k.get(real.id).evidence
    assert k.get(sworn.id).confirmed and not k.get(sworn.id).rejected
    assert discovery._doubt_bouncing(stats_of=stats) == ((), ())  # and nothing more to say


def test_the_practice_game_still_finds_its_lives() -> None:
    """The racer's own life count, found by the review as before."""
    from retro_ai_lab.emulator.fake.toy_racer import LAYOUT
    from tests.unit.services.test_discovery import play

    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    discovery = DiscoveryService(
        connection, observation, bus, review_every=10**9, experiment_every=None
    )
    connection.connect("fake", seed=2)
    play(connection, observation, 900)
    discovery.review()
    k = _knowledge(discovery)
    lives = [v.offset for v in k if v.kind is VariableKind.LIVES and not v.rejected]
    assert lives == [LAYOUT.lives]
