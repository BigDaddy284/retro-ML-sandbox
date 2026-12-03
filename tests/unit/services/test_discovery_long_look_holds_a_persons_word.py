"""T-1102: a review leaves a person's confirmed guess the kind the person gave it.

The rule is tested where it lives (``tests/unit/understanding``); this is the
discovery service's own review, with the long look fed the frames by hand.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation import MemorySnapshot
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    ObservationService,
)
from retro_ai_lab.understanding import VariableKind
from retro_ai_lab.understanding.longlook import THIRD_VALUE
from tests.unit.understanding.test_longlook import FLAG, RAM, SURE, TOGGLER, frames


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


def test_a_review_leaves_a_confirmed_flag_a_flag(discovery: DiscoveryService) -> None:
    k = discovery.knowledge
    assert k is not None and discovery._look is not None
    mine = k.propose(RAM, FLAG, kind=VariableKind.FLAG, evidence=SURE)
    theirs = k.propose(RAM, TOGGLER, kind=VariableKind.FLAG, evidence=SURE)
    discovery.confirm(mine.id)
    rows = frames(200)
    for i, row in enumerate(rows):
        # The toggler's byte plays the flag's part too: the same values, nobody's word.
        both = bytearray(row)
        both[TOGGLER] = row[FLAG]
        discovery._look.observe(MemorySnapshot(i, {RAM: bytes(both)}))
    update = discovery.review()
    assert isinstance(update, DiscoveryUpdated)
    held, set_right = k.get(mine.id), k.get(theirs.id)
    assert held.kind is VariableKind.FLAG and held.confirmed
    assert THIRD_VALUE in {e.kind for e in held.evidence}
    assert set_right.kind is VariableKind.PROGRESS  # the AI's own guess, as before
    assert {v.id for v in update.changed} >= {mine.id, theirs.id}
