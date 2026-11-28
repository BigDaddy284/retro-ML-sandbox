"""T-1075: no moment is saved between a life lost and the watch's next look.

The watch looks every few steps, and a life can go on any step: what happened since
its last look is told with the next one (T-988). A moment saved in between kept the
watch's mark from before the loss: where the life went and the life before, while
the game it saved had already put the player back. On the practice game (the bench's
twelve goes, seed 3) the search after the next loss went back to such a moment, the
watch was put back to where the earlier life had gone, and the walk from the restart
counted as new ground beyond it: "found a way past on try 3", a way past nothing, and
the go's ground counted 404 pixels beyond the game's own. A moment is now saved once
the watch has looked.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.emulator.fake.toy_hopper import START_LIVES
from retro_ai_lab.training import episode
from retro_ai_lab.training.moments import Moments
from retro_ai_lab.training.search import Search
from retro_ai_lab.training.vision import Mark
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, SLOTS, Lab, steps
from tests.unit.training.test_remembered_way import remembering

lab = going_back.lab  # the practice game behind the real services (pytest fixture)


def walking(lab: Lab, monkeypatch: pytest.MonkeyPatch, look_every: int) -> episode.EpisodeRunner:
    """A runner that saves a moment before every step it may, looks every
    ``look_every`` steps, and whose searches find nothing: the loss stands, the game
    puts the player back, and the go walks on."""
    monkeypatch.setattr(episode, "find_way", lambda *a, **k: Search(None, 0))
    r, _, _ = remembering(lab, moments=Moments(SLOTS, every=1), look_every=look_every)
    lab.agent.script.extend([lab.move("right")] * 200)
    return r


@pytest.mark.parametrize("look_every", [2, 3, 4, 5, 7])
def test_a_moment_after_a_life_lost_is_of_the_life_after_it(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, look_every: int
) -> None:
    r = walking(lab, monkeypatch, look_every)
    r.begin()
    steps(r, DIED_AT)
    assert lab.game.state.lives == START_LIVES - 1
    moments = r.moments
    assert moments is not None
    assert r.watch is not None
    looks, reach = r.watch.looks, r.watch.ground.reach[0]
    assert reach > 0
    for _ in range(look_every + 1):
        steps(r, 1)
        for moment in moments.kept:
            assert isinstance(moment.mark, Mark)
            if moment.step >= DIED_AT:
                # The watch had looked since the life went: the life after it, at the
                # door the game put the player back at.
                assert moment.mark.ground.life == 1, (look_every, moment.step)
                assert moment.mark.ground.camera[0] <= reach // 2
    assert r.watch.looks > looks
    # And moments are saved again once it has: none is missing for long.
    assert moments.kept[-1].step >= DIED_AT
    r.finish()


@pytest.mark.parametrize("look_every", [3, 5])
def test_going_back_to_a_moment_after_the_loss_counts_no_new_ground(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, look_every: int
) -> None:
    r = walking(lab, monkeypatch, look_every)
    r.begin()
    steps(r, DIED_AT)
    watch = r.watch
    assert watch is not None
    reach = watch.ground.reach[0]
    steps(r, look_every + 1)
    moments = r.moments
    assert moments is not None
    after = [m for m in moments.kept if m.step >= DIED_AT]
    assert after
    # Put back there and walked on short of where the life before went, the ground
    # walked again is no new ground: the go had been there.
    r.go_back(after[0])
    lives = lab.game.state.lives
    steps(r, DIED_AT - 12)
    assert lab.game.state.lives == lives  # short of the gap
    assert watch.ground.reach[0] == reach
    r.finish()
