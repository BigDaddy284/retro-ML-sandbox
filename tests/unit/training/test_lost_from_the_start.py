"""T-1120: a life no move from the go's start keeps does not cut the way remembered.

On Boss's PC (5 Dec) Batman lost a life early in every go, at step 65 to 91. The
search for a way past went back to the go's very first step each time, made 48 to 72
tries and kept nothing; the loss stood, and what the go remembered of itself was cut
120 to 240 steps before the place: before the start. Every go began with no way
remembered, whatever it had done after. Here the first such loss at a place stands as
ever; at a place where one stood before, the go keeps its story and its way, and a way
played through the place goes on past it.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.keep import TRIES, Kept
from retro_ai_lab.training.moments import LEAD, Moments
from retro_ai_lab.training.route import Route
from retro_ai_lab.training.search import Search
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, SLOTS, Lab, steps
from tests.unit.training.test_remembered_way import planted, remembering
from tests.unit.training.test_remembered_way_without_a_watch import unseeing

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
START_LIVES = toy_hopper.START_LIVES
KEPT = (
    "No move tried from the start of the go kept the life lost at step %d, and one went "
    "for good about here before: there is nowhere further back to come at it from, so "
    "the AI keeps the way it remembers and goes on remembering this go."
)
STOOD = "with no way past"  # the lines of a loss let stand (T-1014, T-1029)
CUT = "no longer trusts"  # a way cut where a life went while it was played (T-1014)
AFTER = 10  # steps a go plays on after the loss


def never_kept(monkeypatch: pytest.MonkeyPatch, lab: Lab) -> list[int]:
    """The life count's search finds nothing: each try loses the life. Returns the
    steps of the story each search began from, the oldest last."""
    began: list[int] = []

    def nothing(connection: object, slot: str, trace: object, space: object, **kw: object) -> Kept:
        began.append(len(trace))  # type: ignore[arg-type]
        lab.adapter.step(40)  # a search leaves the game wherever its last try ended
        return Kept(None, TRIES, 0.5, furthest=30)

    monkeypatch.setattr(episode, "keep_life", nothing)
    return began


def to_the_gap(
    lab: Lab, r: EpisodeRunner, caplog: pytest.LogCaptureFixture, *, after: int = AFTER
) -> list[str]:
    """A go that walks into the first gap (the life goes on step ``DIED_AT``) and
    plays ``after`` steps more. Returns what it said."""
    lab.agent.script.clear()
    r.begin()
    with caplog.at_level(logging.INFO, logger=LOG):
        caplog.clear()
        steps(r, DIED_AT)
        assert lab.game.state.lives == START_LIVES - 1
        steps(r, after)
        said = [rec.getMessage() for rec in caplog.records if rec.name == LOG]
    r.finish()
    return said


def test_the_first_loss_at_a_place_stands_as_ever(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    never_kept(monkeypatch, lab)
    r, route, _ = unseeing(lab, keeps_per_go=1)
    walk = lab.move("right")
    said = to_the_gap(lab, r, caplog)
    assert r.ways_sought == 1 and r.ways_found == 0
    assert not any(line == KEPT % DIED_AT for line in said)
    # The story ended thirty steps before the life went (T-1014).
    assert route.story == (walk,) * (DIED_AT - LEAD)


def test_a_second_loss_there_keeps_the_story(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    began = never_kept(monkeypatch, lab)
    r, route, _ = unseeing(lab, keeps_per_go=1)
    walk = lab.move("right")
    to_the_gap(lab, r, caplog)
    assert began == [DIED_AT]  # from the go's first step: the 36 steps since
    began.clear()
    said = to_the_gap(lab, r, caplog)
    # Searched for again from the go's start, and nothing kept it: no cut, the line.
    assert began == [DIED_AT]
    assert r.ways_sought == 1 and r.ways_found == 0
    assert said.count(KEPT % DIED_AT) == 1
    assert not any(STOOD in line or CUT in line for line in said)
    # The story is every step of the go, the life lost on the way included, and the
    # steps after it.
    story = route.story
    assert len(story) == DIED_AT + AFTER and story[:DIED_AT] == (walk,) * DIED_AT


def test_not_where_the_search_did_not_reach_the_start(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Moments kept close together: the oldest is long after the go's first step. A
    search from there for nothing leaves further back to come from, twice as well."""
    began = never_kept(monkeypatch, lab)
    r, route, _ = unseeing(lab, keeps_per_go=1, moments=Moments(SLOTS, every=4, lead=4))
    for _ in range(2):
        began.clear()
        said = to_the_gap(lab, r, caplog)
        assert began and max(began) < DIED_AT  # it went back, not to the start
        assert not any(line == KEPT % DIED_AT for line in said)
        assert len(route.story) <= DIED_AT - LEAD


def test_not_where_no_try_was_made(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def no_time(connection: object, slot: str, trace: object, space: object, **kw: object) -> Kept:
        return Kept(None, 0, 0.0, furthest=0, out_of_time=True)

    monkeypatch.setattr(episode, "keep_life", no_time)
    r, route, _ = unseeing(lab, keeps_per_go=1)
    for _ in range(2):
        said = to_the_gap(lab, r, caplog)
        assert not any(line == KEPT % DIED_AT for line in said)
        assert len(route.story) <= DIED_AT - LEAD


def test_a_way_played_through_the_place_goes_on_past_it(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    never_kept(monkeypatch, lab)
    r, route, harness = unseeing(lab, keeps_per_go=1)
    walk, jump = lab.move("right"), lab.move("right", "a")
    to_the_gap(lab, r, caplog)  # the loss stands: the place is noted
    to_the_gap(lab, r, caplog)  # the loss is passed over: the step is noted
    # A way remembered through the place, and on past it (walking into the gap pays
    # nothing in the practice game, so the way is planted, paid a point a step).
    way = (walk,) * DIED_AT + (jump,) * AFTER
    planted(route, harness, way)
    # The next go plays it through the place and on past it, asking the learner
    # nothing, and it is not cut.
    lab.agent.script.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        caplog.clear()
        r.begin()
        assert r.remembered == len(way)
        asked = lab.agent.asked
        steps(r, DIED_AT)
        assert lab.game.state.lives == START_LIVES - 1
        steps(r, AFTER)
        said = [rec.getMessage() for rec in caplog.records if rec.name == LOG]
    assert lab.agent.asked == asked  # every step was the way's
    assert route.story == way and route.moves == way
    assert said.count(KEPT % DIED_AT) == 1
    assert not any(STOOD in line or CUT in line for line in said)
    r.finish()
    # Played again, the planted way earned nothing here, and a way that pays no longer is
    # forgotten. (T-1133, with Boss's word, 9 Dec: it was kept only while the player's
    # height was taken for progress and its jumps past the gap were paid.)
    assert route.moves == ()


def test_a_way_played_into_a_place_not_passed_is_cut_as_ever(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The same way, where no go passed over the loss before: cut at once (T-1014)."""
    never_kept(monkeypatch, lab)
    r, route, harness = unseeing(lab, keeps_per_go=1)
    walk, jump = lab.move("right"), lab.move("right", "a")
    to_the_gap(lab, r, caplog)  # the loss stands: the place is noted, no more
    planted(route, harness, (walk,) * DIED_AT + (jump,) * AFTER)
    said = to_the_gap(lab, r, caplog)
    assert any(CUT in line for line in said)
    assert route.moves == (walk,) * (DIED_AT - LEAD)


def failing_search(monkeypatch: pytest.MonkeyPatch, tries: int) -> list[int]:
    """The screen's search finds nothing, not even a part of a way, in ``tries``
    tries. Returns the steps of the story each search began from."""
    began: list[int] = []

    def nothing(
        connection: object, slot: str, trace: object, space: object, **kw: object
    ) -> Search:
        began.append(len(trace))  # type: ignore[arg-type]
        return Search(None, tries, 0.5)

    monkeypatch.setattr(episode, "find_way", nothing)
    return began


@pytest.mark.parametrize(("tries", "kept"), [(12, True), (0, False)])
def test_the_screens_search_too(
    lab: Lab,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tries: int,
    kept: bool,
) -> None:
    began = failing_search(monkeypatch, tries)
    r, route, _ = remembering(lab, ways_per_go=1)
    walk = lab.move("right")
    lab.agent.script.extend([walk] * 100)
    first = to_the_gap(lab, r, caplog)
    assert began and not any(line == KEPT % DIED_AT for line in first)
    lab.agent.script.extend([walk] * 100)
    said = to_the_gap(lab, r, caplog)
    assert (said.count(KEPT % DIED_AT) == 1) is kept
    assert any(STOOD in line for line in said) is not kept
    assert (len(route.story) == DIED_AT + AFTER) is kept


def test_the_note_of_a_place_passed_goes_with_the_way() -> None:
    route = Route()
    route.begin("spot")
    for paid, move in enumerate([1, 1, 1], start=1):
        route.did(move, float(paid))
    route.passed()
    assert route.passed_here()
    route.did(2, 4.0)
    assert not route.passed_here()
    route.end()
    route.begin("spot")
    for paid, move in enumerate([1, 1, 1], start=1):
        route.did(move, float(paid))
    assert route.passed_here()  # the same step from the same start
    route.forget()
    route.begin("spot")
    for paid, move in enumerate([1, 1, 1], start=1):
        route.did(move, float(paid))
    assert not route.passed_here()  # forgotten with the way
    route.begin(None)
    route.passed()
    assert not route.passed_here()  # nothing while there is no story


def test_from_the_oldest_moment_tried_not_the_newest(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Moments every 12 steps: the life count's search tries from step 24, then 12,
    then the go's first step. It is that last one that says the search reached the
    start."""
    began = never_kept(monkeypatch, lab)
    r, route, _ = unseeing(lab, keeps_per_go=1, moments=Moments(SLOTS, every=12, lead=10))
    to_the_gap(lab, r, caplog)
    assert began == [DIED_AT - 24, DIED_AT - 12, DIED_AT]
    said = to_the_gap(lab, r, caplog)
    assert said.count(KEPT % DIED_AT) == 1
    assert len(route.story) == DIED_AT + AFTER


def test_a_later_loss_with_no_search_stands(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """After a loss passed over, the next life lost in the go, with no search left
    for it, is not taken for one no move from the start keeps."""
    never_kept(monkeypatch, lab)
    r, route, _ = unseeing(lab, keeps_per_go=1)
    to_the_gap(lab, r, caplog)
    lab.agent.script.clear()
    r.begin()
    with caplog.at_level(logging.INFO, logger=LOG):
        caplog.clear()
        steps(r, DIED_AT)
        assert lab.game.state.lives == START_LIVES - 1
        while lab.game.state.lives == START_LIVES - 1:
            assert r.step()  # walking right, it falls into a gap again
        said = [rec.getMessage() for rec in caplog.records if rec.name == LOG]
    r.finish()
    assert r.ways_sought == 1  # the one search of the go was the first loss's
    assert said.count(KEPT % DIED_AT) == 1
    assert not any(line.startswith("No move tried") and line != KEPT % DIED_AT for line in said)
    assert len(route.story) < r.steps  # the second loss stood, and ended the story
