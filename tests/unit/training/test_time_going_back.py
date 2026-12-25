"""T-1233: going back takes no more of the game's time than playing does.

On the free console game the searches for a way past a life lost took 77 to 85% of an hour
of the game's time, and the AI got one or two goes in. Only where the AI's buttons fire or
the screen stands still: where there is ground to get along, the ways found get it along.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training import service as module
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.search import Search
from retro_ai_lab.training.service import SEARCH_SHARE
from retro_ai_lab.training.shooting import FireAnswers
from retro_ai_lab.training.vision import ScreenWatch
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_fire_answers import N, shot
from tests.unit.training.test_going_back import DIED_AT, FRAMES, Lab, steps
from tests.unit.training.test_last_chance_in_a_go import LOG, going, said
from tests.unit.training.test_looking_ahead import OWN, THING, Near, Played
from tests.unit.training.test_standing_still import FAR, NEAR, Asked, hop_about, standing

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
training_lab = in_training.lab  # the same, with the training service (pytest fixture)

SAID = (
    "Going back has taken as much of the game's time as it may ({back} frames, against {played} "
    "played), so the AI leaves it alone until it has played more."
)


def firing(askings: int = 2) -> FireAnswers:
    """A game that has shown, in so many askings, that b fires a shot up."""
    told = FireAnswers()
    for _ in range(askings):
        told.told(("up",), {"b": (shot(N),)})
    return told


class Spends:
    """Stands in for ``find_way``: each search takes so many frames of the game and finds
    nothing."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, lab: Lab, *frames: int) -> None:
        self.lab = lab
        self.frames = list(frames)
        self.at: list[int] = []
        self.runner: EpisodeRunner | None = None
        monkeypatch.setattr(episode, "find_way", self)

    def __call__(self, *a: object, **kw: object) -> Search:
        assert self.runner is not None
        self.at.append(self.runner.steps)
        frames = self.frames.pop(0) if self.frames else 0
        if frames:
            self.lab.connection.call(lambda adapter: adapter.step(frames, pressed=()))
        return Search(None, 1)


def losses(lab: Lab, spends: Spends, most: int = 400, **kw: object) -> EpisodeRunner:
    """A go that walks right into the first gap, life after life, to its end."""
    kw.setdefault("ways_per_go", 9)
    kw.setdefault("shooting", firing())
    r, _ = going(lab, OWN, **kw)
    spends.runner = r
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move("right")] * most)
    r.begin()
    while r.step():
        pass
    return r


# ------------------------------------------------------------ criterion 1


def test_the_adapter_counts_the_frames_it_ran(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = lab.adapter
    began = adapter.frames_run
    adapter.step(4)
    adapter.step(2, pressed=(), screenshot=True)
    adapter.advance_frames(3)
    assert adapter.frames_run == began + 9
    adapter.save_state("x")
    adapter.load_state("x")
    adapter.set_input(())
    adapter.capture_frame()
    assert adapter.frames_run == began + 9
    for refused in (lambda: adapter.step(0), lambda: adapter.advance_frames(0)):
        with pytest.raises(ConfigurationError):
            refused()
    assert adapter.frames_run == began + 9
    assert FakeEmulatorAdapter().frames_run == 0


# ------------------------------------------------------------ criteria 2 and 3


def test_a_life_lost_is_searched_while_there_is_time(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    free = Spends(monkeypatch, lab, *[10_000] * 9)
    r = losses(lab, free)
    lost = list(free.at)
    assert len(lost) == 3 and lost[0] == DIED_AT and r.ways_sought == 3  # no share: each
    first, second, third = (at * FRAMES for at in lost)
    # The first search takes more than was played by the second loss, and less than by
    # the third.
    spent = (second + third) // 2
    with caplog.at_level(logging.INFO, logger=LOG):
        some = Spends(monkeypatch, lab, spent)
        r = losses(lab, some, search_share=1.0)
    assert some.at == [lost[0], lost[2]] and r.ways_sought == 2
    assert [m for m in said(caplog) if "Going back has taken" in m] == [
        SAID.format(back=f"{spent:,}", played=f"{second:,}")
    ]
    assert first < second < spent < third
    # Twice the share, twice the time; half, half.
    more = Spends(monkeypatch, lab, spent)
    losses(lab, more, search_share=2.0)
    assert more.at == lost
    less = Spends(monkeypatch, lab, spent)
    losses(lab, less, search_share=0.5)
    assert less.at == lost[:1]
    # Exactly as much as it may is not more: the next loss is searched.
    even = Spends(monkeypatch, lab, second)
    losses(lab, even, search_share=1.0)
    assert even.at == lost


def test_where_there_is_ground_to_get_along_every_life_is_searched(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for shooting in (None, FireAnswers(), firing(askings=1)):  # one shot seen is not enough
        spends = Spends(monkeypatch, lab, *[10_000] * 9)
        with caplog.at_level(logging.INFO, logger=LOG):
            r = losses(lab, spends, search_share=1.0, shooting=shooting)
        assert len(spends.at) == r.ways_sought == 3
        assert not [m for m in said(caplog) if "Going back has taken" in m]
    # A screen that has stood still for a good while has none.
    monkeypatch.setattr(ScreenWatch, "still", property(lambda self: True))
    spends = Spends(monkeypatch, lab, *[10_000] * 9)
    losses(lab, spends, search_share=1.0, shooting=None)
    assert len(spends.at) == 1


def test_the_count_goes_on_from_go_to_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    spends = Spends(monkeypatch, lab, 100_000)
    with caplog.at_level(logging.INFO, logger=LOG):
        r = losses(lab, spends, search_share=1.0)
        r.finish()
        lab.game.reset()
        lab.agent.script.extend([lab.move("right")] * 400)
        r.begin()
        while r.step():
            pass
    assert len(spends.at) == 1  # one search, and none in the next go
    # Said once a go.
    assert len([m for m in said(caplog) if "Going back has taken" in m]) == 2


def test_a_life_gone_without_a_search_forgets_its_moments(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    spends = Spends(monkeypatch, lab)
    r, moments = going(lab, OWN, ways_per_go=9, search_share=0.0, shooting=firing())
    spends.runner = r
    lab.agent.script.extend([lab.move("right")] * 100)
    r.begin()
    steps(r, DIED_AT - 1)
    assert len(moments) > 0
    monkeypatch.setattr(r, "_back_frames", 1)
    assert r.step()
    assert spends.at == [] and len(moments) == 0  # every try from them would lose it again


def test_no_looking_ahead_and_what_it_takes_counts(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _ = going(lab, OWN, look_ahead=True, search_share=1.0, shooting=firing())
    near = Near(monkeypatch, r.watch)
    r.begin()
    steps(r, 5)
    near.now = THING
    real = episode.play
    took = []

    def play(*a: object, **kw: object) -> object:
        before = lab.adapter.frames_run
        out = real(*a, **kw)  # type: ignore[arg-type]
        took.append(lab.adapter.frames_run - before)
        return out

    monkeypatch.setattr(episode, "play", play)
    lab.agent.script.extend([lab.move()] * 200)
    monkeypatch.setattr(r, "_plain_move", lambda: lab.move())  # standing costs no life
    assert r.step()
    assert r.looked_ahead == 1 and r._back_frames == sum(took) > 0
    # That took more than was played: a new thing near is not looked ahead for until as
    # much has been played.
    near.now = ((2, "thing-9"),)
    while r.steps * FRAMES < sum(took):
        assert r.step() and r.looked_ahead == 1
    assert r.step() and r.looked_ahead == 2


def test_without_a_share_it_looks_as_before(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, _ = going(lab, OWN, look_ahead=True, shooting=firing())
    near = Near(monkeypatch, r.watch)
    Played(monkeypatch)
    r.begin()
    steps(r, 5)
    monkeypatch.setattr(r, "_back_frames", 10**9)
    near.now = THING
    assert r.step() and r.looked_ahead == 1


def test_a_standstill_is_not_searched_either(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Asked(monkeypatch)
    kw = {"unstick_after": None, "search_share": 1.0, "shooting": firing()}
    r, _ = standing(lab, ways_per_go=9, max_steps=5000, **kw)
    r.begin()
    hop_about(lab, r, FAR)
    assert len(asked.calls) == 1
    monkeypatch.setattr(r, "_back_frames", 10**9)
    hop_about(lab, r, NEAR)
    hop_about(lab, r, FAR)
    assert len(asked.calls) == 1


@pytest.mark.parametrize("bad", [-0.1, True, "1", float("nan")])
def test_nonsense_is_refused(lab: Lab, training_lab: in_training.Lab, bad: object) -> None:
    with pytest.raises(ConfigurationError):
        lab.runner(search_share=bad)
    with pytest.raises(ConfigurationError):
        training_lab.training(search_share=bad)


def test_the_app_sets_a_share(
    training_lab: in_training.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[object] = []
    real = module.EpisodeRunner

    def building(*args: object, **kw: object) -> object:
        made.append(kw["search_share"])
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "EpisodeRunner", building)
    for kw in ({}, {"search_share": None}, {"search_share": 0.5}):
        t = training_lab.training(**kw)
        training_lab.connect()
        t.start(Mode.INDEPENDENT)
        assert t.step()
        t.stop()
        training_lab.connection.disconnect()
    assert made == [SEARCH_SHARE, None, 0.5] and SEARCH_SHARE == 1.0
