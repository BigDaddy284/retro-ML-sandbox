"""T-1196: the training service keeps the firing lines with what the AI knows of the
game: a new watch starts with the saved ones, and a go's end saves them when they
changed."""

from __future__ import annotations

import pytest

from retro_ai_lab.training import service as service_module
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.shots import LINE_SEEN, FiringLines, Shot
from tests.unit.training import test_service as service_tests


def test_the_service_keeps_the_lines_with_the_game(
    lab: service_tests.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    from retro_ai_lab.understanding.knowledge import Confidence
    from retro_ai_lab.understanding.player import PlayerFinding

    k = lab.connect()
    k.player = PlayerFinding(None, (31, 45), frozenset({"left", "right"}), 2, Confidence.MEDIUM)
    saved = FiringLines()
    for _ in range(LINE_SEEN):
        saved.saw(Shot(4, (0, 0), 0))
    k.firing_lines = saved.to_dict()
    monkeypatch.setattr(service_module, "find_player_in_game", lambda *a, **kw: None)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t.watch is not None and t.watch.lines.lines == frozenset({4})
    t.watch.lines.saw(Shot(0, (0, 0), 0))
    finished = t.episodes
    for _ in range(5000):
        if t.episodes > finished:
            break
        assert t.step()
    assert t.episodes > finished
    assert k.firing_lines == {"seen": [1, 0, 0, 0, 3, 0, 0, 0]}
    t.stop()
    # A bad record is set aside, and the watch starts with none.
    k.firing_lines = {"seen": [1]}
    t._watch = None
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t.watch is not None and t.watch.lines.seen == (0,) * 8
    t.stop()
