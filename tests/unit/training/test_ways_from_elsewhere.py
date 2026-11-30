"""T-1085: a search tries first the ways that got past other places.

From the moments where searches on the practice hopper's hard levels found nothing,
no single change got past, while the ways the same run had found elsewhere, played
as they were and told from the loss they were made before, got past about one time
in six. A search is now handed those ways and tries them before its lists; the
runner keeps the ways its searches found and hands them on, newest first.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.tools import practice_bench
from retro_ai_lab.training import episode, search
from retro_ai_lab.training.episode import ELSEWHERE
from retro_ai_lab.training.search import CARRY_ON, Known, Search, Way
from retro_ai_lab.training.trial import Outcome
from retro_ai_lab.training.ways import Change, changes
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab
from tests.unit.training.test_search import look_for
from tests.unit.training.test_trial import Hopper, a_go_that_fell_in

lab = going_back.lab  # the practice game behind the real services (pytest fixture)


class Plays:
    """Counts the plays a search makes, blind (False) and under the watch (True)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.made: list[bool] = []
        self.real = search.play
        monkeypatch.setattr(search, "play", self)

    def __call__(self, *args: object, **kw: object) -> Outcome:
        self.made.append(kw.get("watch") is not None)
        return self.real(*args, **kw)  # type: ignore[arg-type]


def _setup(hopper: Hopper) -> tuple[list[int], Any, Search]:
    """A go that fell in the first gap, walking right; and the search without help."""
    watch, mark, died = a_go_that_fell_in(hopper)
    trace = [hopper.move("right")] * died

    def trial() -> object:
        return watch.trial(mark)

    plain = look_for(hopper, trace, trial)
    assert plain.way is not None and plain.tries > 4
    return trace, trial, plain


def _told(way: Way, trace: Sequence[int]) -> Known:
    change = way.change
    return Known(change.move, change.hold, len(trace) - change.at)


# ------------------------------------------------------------------- the search


def test_a_way_from_elsewhere_that_gets_past_is_found_first(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, trial, plain = _setup(hopper)
    assert plain.way is not None
    plays = Plays(monkeypatch)
    found = look_for(hopper, trace, trial, elsewhere=[(_told(plain.way, trace),)])
    assert found.way is not None and found.borrowed and not found.again
    assert found.way.change == plain.way.change
    assert found.way.moves == plain.way.moves
    assert found.way.first is None
    assert found.tries == found.way.tries == 2 and plays.made == [False, True]


def test_a_way_of_two_changes_is_placed_whole(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, trial, plain = _setup(hopper)
    assert plain.way is not None
    right = hopper.move("right")
    # The jump that gets past, then right held for two steps at the end: the moves
    # it plays are the jump's own, and both changes are the way's.
    two = (_told(plain.way, trace), Known(right, 2, 2))
    Plays(monkeypatch)
    found = look_for(hopper, trace, trial, elsewhere=[two])
    assert found.way is not None and found.borrowed
    assert found.way.first == plain.way.change
    assert found.way.change == Change(len(trace) - 2, right, 2)
    assert found.way.moves == plain.way.moves and found.tries == 2
    # The second of two can begin after the loss (the first put it off): three steps
    # into the carry-on. Past the carry-on's end it does not fit, and costs no play.
    after = (_told(plain.way, trace), Known(right, 2, -3))
    later = look_for(hopper, trace, trial, elsewhere=[after])
    assert later.borrowed and later.way is not None
    assert later.way.change == Change(len(trace) + 3, right, 2)
    assert later.way.moves == plain.way.moves and later.tries == 2
    beyond = (_told(plain.way, trace), Known(right, 2, -CARRY_ON))
    passed_over = look_for(hopper, trace, trial, elsewhere=[beyond])
    assert not passed_over.borrowed and passed_over.tries == plain.tries


def test_a_way_from_elsewhere_that_loses_leaves_the_search_as_it_was(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, trial, plain = _setup(hopper)
    assert plain.way is not None
    still = hopper.move()
    # Standing four steps a little before the edge, then walking on: in the gap.
    losing = (Known(still, 4, 6),)
    plays = Plays(monkeypatch)
    found = look_for(hopper, trace, trial, elsewhere=[losing])
    assert plays.made[0] is False
    assert found.way is not None and not found.borrowed
    assert found.way.change == plain.way.change and found.way.moves == plain.way.moves
    assert found.tries == plain.tries + 1 == len(plays.made)
    # A losing way that is also a change on the lists is played again there: what it
    # lost is not held against the lists, which may search on from it (T-1059).
    # (One whose hold ends within the trace: the lists cut a hold at its end.)
    first = next(c for c in changes(trace, hopper.space) if c.at + c.hold <= len(trace))
    assert first != plain.way.change
    listed = (Known(first.move, first.hold, len(trace) - first.at),)
    plays.made.clear()
    again = look_for(hopper, trace, trial, elsewhere=[listed])
    assert again.way == found.way and again.tries == plain.tries + 1 == len(plays.made)
    # The same losing way twice is played once.
    plays.made.clear()
    twice = look_for(hopper, trace, trial, elsewhere=[losing, losing])
    assert twice.tries == plain.tries + 1 == len(plays.made)


def test_a_way_that_does_not_fit_costs_no_play(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, trial, plain = _setup(hopper)
    assert plain.way is not None
    jump = _told(plain.way, trace)
    plays = Plays(monkeypatch)
    # Begins before the trace does.
    early = (Known(jump.move, jump.hold, len(trace) + 3),)
    found = look_for(hopper, trace, trial, elsewhere=[early])
    assert found.tries == plain.tries == len(plays.made) and not found.borrowed
    # Begins where the loss is settled and nothing pressed changes it.
    live = len(trace) - jump.before
    plays.made.clear()
    settled = look_for(hopper, trace, trial, live=live, elsewhere=[(jump,)])
    without = look_for(hopper, trace, trial, live=live)
    assert not settled.borrowed and settled.tries == without.tries
    # One step earlier it is before the settled step, and played.
    plays.made.clear()
    fits = look_for(hopper, trace, trial, live=live + 1, elsewhere=[(jump,)])
    assert fits.borrowed and fits.tries == 2 and plays.made == [False, True]


def test_the_tries_hold(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    trace, trial, plain = _setup(hopper)
    assert plain.way is not None
    plays = Plays(monkeypatch)
    # One try: the way is played blind, kept the life, and cannot be looked at.
    once = look_for(hopper, trace, trial, budget=1, elsewhere=[(_told(plain.way, trace),)])
    assert once == Search(None, 1) and plays.made == [False]


def test_it_is_only_for_a_life_lost_and_refuses_nonsense(hopper: Hopper) -> None:
    trace, trial, plain = _setup(hopper)
    assert plain.way is not None
    good = _told(plain.way, trace)
    bad: list[object] = [
        "ways",
        [()],
        [good],  # a change, not a way
        [(good, good, good)],
        [(Known(good.move, good.hold, good.before, plain=good.move),)],
        [(Known(good.move, 0, good.before),)],
        [(Known(good.move, good.hold, 0),)],
        [(Known(999, good.hold, good.before),)],
        [(good, Known(good.move, good.hold, True))],  # type: ignore[arg-type]
        [(good, Known(good.move, good.hold, "3"))],  # type: ignore[arg-type]
    ]
    for elsewhere in bad:
        with pytest.raises(ConfigurationError):
            look_for(hopper, trace, trial, elsewhere=elsewhere)
    with pytest.raises(ConfigurationError, match="standstill"):
        look_for(hopper, trace, trial, stood=True, elsewhere=[(good,)])


# ------------------------------------------------------------------- the runner


def _pattern(way: Way, trace: Sequence[int]) -> tuple[Known, ...]:
    return tuple(
        Known(c.move, c.hold, len(trace) - c.at) for c in (way.first, way.change) if c is not None
    )


@pytest.fixture(scope="module")
def handed() -> dict[str, Any]:
    """Every search of a short practice run: what it was handed, and what it found."""
    calls: list[tuple[tuple[tuple[Known, ...], ...], bool, Sequence[int], Search]] = []
    lines: list[str] = []
    real = episode.find_way

    def spy(*args: Any, **kw: Any) -> Search:
        got = real(*args, **kw)
        calls.append((kw.get("elsewhere", ()), bool(kw.get("stood")), args[2], got))
        return got

    class Lines(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    handler = Lines()
    logger = logging.getLogger("retro_ai_lab.training.episode")
    logger.addHandler(handler)
    old = logger.level
    logger.setLevel(logging.INFO)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(episode, "find_way", spy)
        practice_bench.run(GOES, seed=0, look_ahead=True)
    logger.removeHandler(handler)
    logger.setLevel(old)
    return {"calls": calls, "lines": lines}


GOES = 4


def test_each_search_is_handed_the_ways_found_before_it(handed: dict[str, Any]) -> None:
    calls = handed["calls"]
    kept: list[tuple[Known, ...]] = []
    for elsewhere, stood, trace, found in calls:
        assert elsewhere == (() if stood else tuple(reversed(kept)))  # newest first
        way = found.way
        if way is not None and way.plain is None and not stood:
            whole = _pattern(way, trace)
            if whole in kept:
                kept.remove(whole)
            kept.append(whole)
            del kept[:-ELSEWHERE]
    handed_on = [e for e, *_ in calls]
    assert max(len(e) for e in handed_on) >= 2
    assert all(len(set(e)) == len(e) for e in handed_on)  # none twice
    assert any(found.borrowed for *_, found in calls)


def test_the_run_had_a_plain_way_to_leave_out(handed: dict[str, Any]) -> None:
    # The model above leaves out the plain way's ways: the run had some, so a runner
    # that kept them would have failed it.
    assert any(f.way is not None and f.way.plain is not None for *_, f in handed["calls"])


def _way(
    move: int, hold: int, at: int, first: Change | None = None, plain: int | None = None
) -> Way:
    return Way((), Change(at, move, hold), 2, 5, plain=plain, lost_at=None, first=first)


def test_the_runner_keeps_the_newest_eight_none_twice(lab: Lab) -> None:
    r = lab.runner()
    assert ELSEWHERE == 8
    for n in range(10):
        r._keep_elsewhere(_way(1, 4, 40 - n), 50, stood=False)
    assert r._elsewhere == [(Known(1, 4, 10 + n),) for n in range(2, 10)]
    # The same way again goes to the newest end, once.
    r._keep_elsewhere(_way(1, 4, 37), 50, stood=False)
    assert r._elsewhere[-1] == (Known(1, 4, 13),) and len(r._elsewhere) == 8
    assert r._elsewhere.count((Known(1, 4, 13),)) == 1


def test_the_runner_keeps_two_changes_whole_and_leaves_out_the_rest(lab: Lab) -> None:
    r = lab.runner()
    r._keep_elsewhere(_way(2, 8, 45, first=Change(30, 3, 12)), 50, stood=False)
    assert r._elsewhere == [(Known(3, 12, 20), Known(2, 8, 5))]
    # A second change after the loss the way was made before is kept as it was.
    r._keep_elsewhere(_way(2, 8, 53, first=Change(30, 3, 12)), 50, stood=False)
    assert r._elsewhere[-1] == (Known(3, 12, 20), Known(2, 8, -3))
    r._elsewhere.pop()
    r._keep_elsewhere(_way(2, 8, 45), 50, stood=True)  # at a standstill
    r._keep_elsewhere(_way(2, 8, 45, plain=2), 50, stood=False)  # the plain way's
    assert r._elsewhere == [(Known(3, 12, 20), Known(2, 8, 5))]


def test_the_log_says_when_a_way_came_from_elsewhere(handed: dict[str, Any]) -> None:
    borrowed = sum(1 for *_, found in handed["calls"] if found.borrowed)
    said = [line for line in handed["lines"] if "got past another place, tried first" in line]
    assert len(said) == borrowed > 0
    assert all("found a way past on try" in line for line in said)
