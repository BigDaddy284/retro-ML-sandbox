"""T-1258: the life count found in one session is the one of the next, from its first
life lost on, through the services and a real save."""

from __future__ import annotations

from pathlib import Path

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.emulator.fake.toy_racer import BUTTONS, LAYOUT
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.storage import KnowledgeStore
from retro_ai_lab.understanding import VariableKind

BY_NAME = {b.name: b for b in BUTTONS}


def _play_until_lost(
    connection: ConnectionService, observation: ObservationService, lives: int
) -> None:
    """Drive flat out, weaving a bit, until ``lives`` lives are gone."""
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    lost, had = 0, adapter.game.state.lives
    for i in range(20_000):
        over = adapter.game.state.game_over
        held = [BY_NAME["start" if over else "up"]]
        if not over and i % 90 in range(20, 24):
            held.append(BY_NAME["left"])
        if not over and i % 130 in range(40, 44):
            held.append(BY_NAME["right"])
        connection.call(lambda a, held=held: a.set_input(held))
        connection.call(lambda a: a.advance_frames(1))
        observation.advance(1)
        now = adapter.game.state.lives
        lost += now < had
        had = now
        if lost == lives:
            return
    raise AssertionError("the racer never lost that many lives")


def test_the_life_count_outlives_the_first_life_lost_of_a_session(tmp_path: Path) -> None:
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    discovery = DiscoveryService(
        connection,
        observation,
        bus,
        review_every=10**6,
        experiment_every=None,
        store=KnowledgeStore(tmp_path / "knowledge"),
    )
    connection.connect("fake", seed=2)
    _play_until_lost(connection, observation, 3)
    discovery.review()
    assert discovery.knowledge is not None
    found = discovery.knowledge.at("ram", LAYOUT.lives)
    assert found is not None and found.kind is VariableKind.LIVES
    discovery.knowledge.count_on(found.id)
    discovery.save()
    connection.disconnect()

    connection.connect("fake", seed=2)
    _play_until_lost(connection, observation, 1)
    discovery.review()
    again = discovery.knowledge
    assert again is not None
    assert len(observation.tracker.stats("ram", LAYOUT.lives).distinct) == 2
    assert again.get(found.id).kind is VariableKind.LIVES
    best = again.best(VariableKind.LIVES)
    assert best is not None and best.id == found.id
