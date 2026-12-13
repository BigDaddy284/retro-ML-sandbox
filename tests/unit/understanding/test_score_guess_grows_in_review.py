"""T-1163: through a review of the real discovery service, a one-byte score guess
grows into the two-byte number it is the low byte of, and the log says so. A guess on
the byte above that a reward watches holds both as they were."""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.understanding import Encoding, Evidence, VariableKind
from tests.unit.services import test_discovery as discovery_tests

bus = discovery_tests.bus  # pytest fixtures: the practice console behind real services
connection = discovery_tests.connection
observation = discovery_tests.observation
discovery = discovery_tests.discovery

RAM = "ram"
SIZE = 1024
SCORE_AT = 400  # two bytes, low byte first, in memory nothing else moves in


def fed(tracker: ChangeTracker, first: int, last: int, *, start: int) -> int:
    """Looks at a score going from ``first`` to ``last``, 20 more every fifth look.
    Returns the next step."""
    step, score = start, first
    while score <= last:
        for _ in range(5):
            ram = bytearray(SIZE)
            ram[SCORE_AT : SCORE_AT + 2] = score.to_bytes(2, "little")
            tracker.observe(MemorySnapshot(step, {RAM: bytes(ram)}))
            step += 1
        score += 20
    return step


@pytest.mark.parametrize("watched", [False, True])
def test_through_the_review_the_score_byte_becomes_the_whole_number(
    watched: bool,
    connection: ConnectionService,
    observation: ObservationService,
    discovery: DiscoveryService,
    bus: EventBus,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection.connect("fake", seed=3)
    t = observation.tracker
    t.reset()  # only the made-up memory from here
    step = fed(t, 0, 240, start=0)
    discovery.review()
    k = discovery.knowledge
    assert k is not None
    byte = k.at(RAM, SCORE_AT)
    assert byte is not None and byte.encoding is Encoding.U8 and byte.kind is VariableKind.SCORE
    if watched:
        # A guess on the byte above that a reward watches: it stands, and nothing grows.
        above = k.propose(
            RAM, SCORE_AT + 1, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 2.0)]
        )
        discovery.ask_for([above.id])
    fed(t, 260, 600, start=step)
    with caplog.at_level("INFO", logger="retro_ai_lab.services.discovery"):
        discovery.review()
    now = k.get(byte.id)
    said = [r.getMessage() for r in caplog.records]
    line = (
        f"The AI now reads {now.display_name} as one number of two bytes: the byte above "
        "takes what it carries."
    )
    if watched:
        assert now.encoding is Encoding.U8 and k.at(RAM, SCORE_AT + 1) is not None
        assert line not in said
    else:
        assert now.encoding is Encoding.U16LE and now.kind is VariableKind.SCORE
        assert k.at(RAM, SCORE_AT + 1) is None
        assert line in said
