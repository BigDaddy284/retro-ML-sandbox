"""T-1153: a go that starts off play looks for play all through the go.

On Boss's PC (12 Dec) a game's goes started on its menu; its intro ran on to about
step 250 and play began there. The go looked for the AI on the screen only up to step
480 (T-1124), where the player stood between waves, and found nothing: no go was ever
counted in play, and the row that pays the score's rises was never added. Past step
480 the go now looks every 160 steps until it finds the AI or ends.
"""

from __future__ import annotations

from retro_ai_lab.training.episode import (
    LOOK_FOR_PLAY_AT,
    LOOK_FOR_PLAY_EVERY,
    EpisodeRunner,
    looks_for_play_at,
)
from tests.unit.training import test_episode as episodes
from tests.unit.training.test_episode import Lab

lab = episodes.lab  # the practice racer behind the real services (pytest fixture)

LAST = 480
LATER = [640, 800, 960]


def test_the_steps_it_looks_at() -> None:
    assert max(LOOK_FOR_PLAY_AT) == LAST and LOOK_FOR_PLAY_EVERY == 160
    looked = [n for n in range(1, 1001) if looks_for_play_at(n)]
    assert looked == [*sorted(LOOK_FOR_PLAY_AT), *LATER]
    assert looks_for_play_at(LAST + 100 * LOOK_FOR_PLAY_EVERY)
    assert not looks_for_play_at(0)


class Seeker:
    """Stands in for the service's look for play: notes the go's step at each look, and
    finds the AI at ``found_at``."""

    def __init__(self, found_at: int | None = None) -> None:
        self.found_at = found_at
        self.steps: list[int] = []
        self.runner: EpisodeRunner | None = None

    def __call__(self) -> bool:
        assert self.runner is not None
        self.steps.append(self.runner.steps)
        return self.runner.steps == self.found_at


def _go(lab: Lab, seeker: Seeker, steps: int) -> int:
    lab.connection.connect("fake", seed=3)
    episodes.teach(lab)
    r = episodes.runner(lab, max_steps=steps, unstick_after=None)  # a go that runs on
    seeker.runner = r
    r.set_play_seeker(seeker)
    r.begin()
    while r.step():
        pass
    r.finish()
    return r.steps


def test_a_go_that_finds_nothing_looks_until_it_ends(lab: Lab) -> None:
    seeker = Seeker()
    ended = _go(lab, seeker, 1000)
    assert ended > LATER[-1]  # the go ran past the last look
    assert seeker.steps == [*sorted(LOOK_FOR_PLAY_AT), *LATER]


def test_found_late_it_looks_no_more(lab: Lab) -> None:
    seeker = Seeker(found_at=LATER[0])
    ended = _go(lab, seeker, 1000)
    assert ended > LATER[-1]
    assert seeker.steps == [*sorted(LOOK_FOR_PLAY_AT), LATER[0]]
