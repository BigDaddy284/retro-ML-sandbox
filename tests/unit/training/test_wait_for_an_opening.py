"""T-1086: a search that found nothing about here before waits for an opening.

On the practice hopper's hard levels a walker paces the ground just past a wall or
just before a gap. No single change gets past one there: the AI has to let the
walker by, timed to a step or two, and then jump. Measured from the moments where
searches found nothing, letting go of everything for a few steps and then holding
a move near the plain one long got past in 19 of 23. A search about a place where
one found nothing before now tries that list first, with up to half its tries and
half its time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.observation.tracking import Track
from retro_ai_lab.services import ConnectionService
from retro_ai_lab.tools import practice_bench
from retro_ai_lab.training import episode, search
from retro_ai_lab.training.episode import EpisodeRunner
from retro_ai_lab.training.search import (
    BUDGET,
    CARRY_ON,
    WAIT_HOLD,
    WAIT_SHARE,
    WAITS,
    Known,
    Search,
)
from retro_ai_lab.training.trial import Outcome
from retro_ai_lab.training.vision import DEFAULT_LOOK_EVERY, MOVING_LOOKS, ScreenWatch, _moving
from retro_ai_lab.training.ways import carry
from retro_ai_lab.understanding.player import find_player_in_game
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab
from tests.unit.training.test_search import look_for
from tests.unit.training.test_trial import FRAMES, LIVES, SPOT, Hopper, a_go_that_fell_in

lab = going_back.lab  # the practice game behind the real services (pytest fixture)


class Plays:
    """The moves of every play a search makes, and whether it was under the watch."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.made: list[tuple[tuple[int, ...], bool]] = []
        self.real = search.play
        monkeypatch.setattr(search, "play", self)

    def __call__(self, *args: Any, **kw: Any) -> Outcome:
        self.made.append((tuple(args[2]), kw.get("watch") is not None))
        return self.real(*args, **kw)

    @property
    def blind(self) -> list[tuple[int, ...]]:
        return [moves for moves, watched in self.made if not watched]


def _setup(hopper: Hopper) -> tuple[list[int], Callable[[], object]]:
    """A go that walked right into the first gap, and its watch for a try."""
    watch, mark, died = a_go_that_fell_in(hopper)
    trace = [hopper.move("right")] * died

    def trial() -> object:
        return watch.trial(mark)

    return trace, trial


def _listed(
    space: ActionSpace, trace: Sequence[int], plain: int, live: int | None = None
) -> list[tuple[int, ...]]:
    """The list of waits, as the task sets it out, before anything is skipped."""
    idle = space.index_of(())
    total = len(trace) + CARRY_ON
    tail = carry(trace)
    out = []
    for at in range((len(trace) if live is None else live) - 1, -1, -1):
        for wait in WAITS:
            for press in space.near(plain):
                stretch = [*trace[:at], *([idle] * wait), *([press] * WAIT_HOLD)]
                out.append((*stretch, *([tail] * (total - len(stretch)))))
    return out


def _in_order(blind: list[tuple[int, ...]], listed: list[tuple[int, ...]]) -> int:
    """How many of the first blind plays are the list's, in its order, none twice."""
    seen: set[tuple[int, ...]] = set()
    expected = [m for m in listed if not (m in seen or seen.add(m))]  # type: ignore[func-returns-value]
    n = 0
    while n < len(blind) and n < len(expected) and blind[n] == expected[n]:
        n += 1
    return n


# ------------------------------------------------------------------- the search


def test_the_list_is_in_its_order_and_none_is_played_twice(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, trial = _setup(hopper)
    right = hopper.move("right")
    live = len(trace) - 3
    plays = Plays(monkeypatch)
    found = look_for(hopper, trace, trial, plain=right, live=live, wait=True, budget=40)
    listed = _listed(hopper.space, trace, right, live)
    waits = _in_order(plays.blind, listed)
    assert waits >= 6  # the list began the search, in its order
    played = [m for m, _ in plays.made]
    # Played blind once each; a watched play only of one that kept the life.
    assert len(set(plays.blind)) == len(plays.blind)
    for n, (moves, watched) in enumerate(plays.made):
        if watched:
            assert played[n - 1] == moves
    if found.waited:
        assert found.way is not None and found.way.moves in listed
        assert found.way.moves == plays.made[-1][0] and plays.made[-1][1]


def test_waits_shortest_first_from_the_settled_step_back(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, trial = _setup(hopper)
    right, idle = hopper.move("right"), hopper.move()
    live = len(trace) - 3
    plays = Plays(monkeypatch)
    look_for(hopper, trace, trial, plain=right, live=live, wait=True, budget=12)
    first = plays.blind[0]
    near = hopper.space.near(right)
    # The last step before the loss was settled, the shortest wait, the first near move.
    assert first[: live - 1] == tuple(trace[: live - 1])
    assert first[live - 1 : live - 1 + WAITS[0]] == (idle,) * WAITS[0]
    assert first[live - 1 + WAITS[0]] == near[0]
    assert plays.blind[1][live - 1 + WAITS[0]] == near[1]  # then the next near move
    assert plays.blind[2][live - 1 : live - 1 + WAITS[1]] == (idle,) * WAITS[1]


def test_it_takes_at_most_half_the_tries(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    trace, trial = _setup(hopper)
    right = hopper.move("right")
    plays = Plays(monkeypatch)
    budget = 10
    found = look_for(hopper, trace, trial, plain=right, wait=True, budget=budget)
    listed = set(_listed(hopper.space, trace, right))
    of_the_list = [m for m, _ in plays.made if m in listed]
    assert len(of_the_list) <= int(budget * WAIT_SHARE)
    if not found.waited:
        # Then the rest of the search goes on: the plain way held is played next.
        after = plays.made[len(of_the_list)][0]
        assert after == (right,) * (len(trace) + CARRY_ON)
        assert found.tries == len(plays.made) <= budget


def test_it_takes_at_most_half_the_time(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    trace, trial = _setup(hopper)
    right = hopper.move("right")
    plays = Plays(monkeypatch)

    def clock() -> float:
        return float(len(plays.made))  # a second a play

    seconds = 8.0
    look_for(hopper, trace, trial, plain=right, wait=True, seconds=seconds, clock=clock)
    listed = set(_listed(hopper.space, trace, right))
    of_the_list = [m for m, _ in plays.made if m in listed]
    assert len(of_the_list) == int(seconds * WAIT_SHARE)
    assert len(plays.made) == seconds  # the rest of the time went to the rest


def test_nothing_to_wait_with_is_the_search_without_it(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, trial = _setup(hopper)
    right, idle = hopper.move("right"), hopper.move()
    plays = Plays(monkeypatch)
    without = look_for(hopper, trace, trial, plain=right, budget=30)
    made = list(plays.made)
    # A plain move with no move near it (holding nothing has none).
    plays.made.clear()
    none_near = look_for(hopper, trace, trial, plain=idle, wait=True, budget=30)
    plays.made.clear()
    no_wait = look_for(hopper, trace, trial, plain=idle, budget=30)
    assert none_near == no_wait and none_near.tries == no_wait.tries
    # A budget of one leaves the list no try.
    plays.made.clear()
    once = look_for(hopper, trace, trial, plain=right, wait=True, budget=1)
    assert once == look_for(hopper, trace, trial, plain=right, budget=1)
    assert not once.waited
    # Controls with no move that holds nothing: the same moves, by name.
    names = [hopper.space.buttons_for(m) for m in range(len(hopper.space)) if m != idle]
    space = ActionSpace(names)
    moved = [space.index_of(hopper.space.buttons_for(m)) for m in trace]
    plays.made.clear()
    found = search.find_way(
        hopper.connection,
        SPOT,
        moved,
        space,
        frames_per_step=FRAMES,
        lives=[LIVES],
        watch=trial,  # type: ignore[arg-type]
        plain=space.index_of({"right"}),
        budget=30,
        wait=True,
    )
    assert found.tries == without.tries and len(plays.made) == len(made)
    assert not found.waited


def test_it_refuses_nonsense(hopper: Hopper) -> None:
    trace, trial = _setup(hopper)
    for bad in ("yes", 1, None):
        with pytest.raises(ConfigurationError, match="wait"):
            look_for(hopper, trace, trial, wait=bad)
    with pytest.raises(ConfigurationError, match="standstill"):
        look_for(hopper, trace, trial, wait=True, stood=True)
    with pytest.raises(ConfigurationError, match="still"):
        look_for(hopper, trace, trial, wait=True, still=True)


# ------------------------------------------------------- a hard level, the runner

_REAL_LEVEL = toy_hopper._level


def _hard(number: int) -> Any:
    """The practice hopper's level with a walker pacing before every gap that has
    room for one: the bench's hard levels, where searches found nothing."""
    gaps, walls, walkers, coins = _REAL_LEVEL(number)
    tile, size = toy_hopper.TILE, toy_hopper.WALKER_SIZE
    extra = []
    for first, _wide in gaps:
        low, high = (first - 4) * tile, first * tile - size
        clash = any(not (high + 14 < a or b + 14 < low) for a, b in walkers)
        wall = any(first - 5 <= w <= first for w in walls)
        if not clash and not wall and first - 4 > 8:
            extra.append((low, high))
    return gaps, walls, tuple(sorted((*walkers, *extra))), coins


GOES = 4


@pytest.fixture(scope="module")
def hard_run() -> dict[str, Any]:
    """Every search of a short run on a hard level (PC time): what it was asked, what
    it found, whether a search about the place had found nothing before, and for a
    way found by waiting, what the same search found without the list."""
    calls: list[dict[str, Any]] = []
    lines: list[str] = []
    sought: list[object] = []
    real_find = episode.find_way
    real_sought = EpisodeRunner._sought_about
    real_seek = EpisodeRunner._seek
    real_moved = EpisodeRunner._moved_since
    near: list[str] = []
    coming: list[int] = []
    moved: list[tuple[bool, int, int]] = []

    def spy_seek(self: EpisodeRunner, **kw: Any) -> bool:
        near.append(kw.get("near", ""))
        coming.append(len(kw.get("coming", ())))
        moved.clear()
        try:
            return real_seek(self, **kw)
        finally:
            near.pop()
            coming.pop()

    def spy_moved(self: EpisodeRunner, step: int) -> bool:
        got = real_moved(self, step)
        assert self._moments is not None
        moved.append((got, step, self._moments.steps))
        return got

    def spy_sought(self: EpisodeRunner, where: Any) -> Any:
        got = real_sought(self, where)
        sought.append(got)
        return got

    def spy(*args: Any, **kw: Any) -> Search:
        before = sought[-1] if sought else None
        sought.clear()
        mover = moved[-1] if moved else None
        ahead = coming[-1] if coming else 0
        got = real_find(*args, **kw)
        without = None
        if got.waited:
            without = real_find(*args, **{**kw, "wait": False})
        calls.append(
            {
                "kw": kw,
                "space": args[3],
                "trace": list(args[2]),
                "sought": before,
                "near": near[-1] if near else "",
                "mover": mover,
                "coming": ahead,
                "found": got,
                "without": without,
            }
        )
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
        monkeypatch.setattr(toy_hopper, "_level", _hard)
        monkeypatch.setattr(episode, "find_way", spy)
        monkeypatch.setattr(EpisodeRunner, "_sought_about", spy_sought)
        monkeypatch.setattr(EpisodeRunner, "_seek", spy_seek)
        monkeypatch.setattr(EpisodeRunner, "_moved_since", spy_moved)
        practice_bench.run(GOES, seed=0, look_ahead=True, dying_frames=48, pc_time=True)
    logger.removeHandler(handler)
    logger.setLevel(old)
    return {"calls": calls, "lines": lines}


def test_a_walker_is_let_by_where_no_single_change_gets_past(hard_run: dict[str, Any]) -> None:
    waited = [c for c in hard_run["calls"] if c["found"].waited]
    assert waited
    # In at least one, the same search without the list found nothing.
    assert any(c["without"].way is None for c in waited)
    for c in waited:
        way, space, kw = c["found"].way, c["space"], c["kw"]
        idle = space.index_of(())
        plain = kw.get("plain")
        near = space.near(plain if plain is not None else carry(c["trace"]))
        assert way.first is not None and way.first.move == idle and way.first.hold in WAITS
        assert way.change.move in near and way.change.hold == WAIT_HOLD
        assert way.change.at == way.first.at + way.first.hold
        live = kw.get("live")
        assert way.first.at < (len(c["trace"]) if live is None else live)
        # Within its half of the tries, after those before it (the change that got
        # past here before, the ways from elsewhere: two plays each at most).
        before = 2 * (len(kw.get("elsewhere", ())) + (kw.get("known") is not None))
        assert way.tries <= before + int(BUDGET * WAIT_SHARE)


def test_the_runner_asks_for_it_where_a_search_found_nothing_before(
    hard_run: dict[str, Any],
) -> None:
    calls = hard_run["calls"]
    for c in calls:
        kw = c["kw"]
        # Where something that moves was near: a thing of a kind that has cost a life
        # seen coming, or a thing that moves in reach at a look in what it goes back
        # over.
        harm = bool(c["near"]) or bool(c["mover"] and c["mover"][0])
        if c["mover"] is not None:
            # Asked from the moment it went back to: the story's step that many steps
            # before the loss.
            _, step, story = c["mover"]
            assert story + c["coming"] - step == len(c["trace"])
        expected = c["sought"] is not None and not kw.get("stood") and not kw.get("still") and harm
        assert kw.get("wait", False) is expected
    assert any(c["kw"].get("wait") for c in calls)
    assert any(not c["kw"].get("wait") and not c["kw"].get("stood") for c in calls)
    # At a standstill the search refuses the list (test_it_refuses_nonsense), so a
    # runner that asked for it there would not have got through the run.


def test_a_way_found_by_waiting_is_handed_on(hard_run: dict[str, Any]) -> None:
    calls = hard_run["calls"]
    handed = 0
    for n, c in enumerate(calls):
        if not c["found"].waited:
            continue
        way, trace = c["found"].way, c["trace"]
        whole = (
            Known(way.first.move, way.first.hold, len(trace) - way.first.at),
            Known(way.change.move, way.change.hold, len(trace) - way.change.at),
        )
        later = next((d for d in calls[n + 1 :] if not d["kw"].get("stood")), None)
        if later is not None:
            assert later["kw"]["elsewhere"][0] == whole
            handed += 1
    assert handed


def test_the_log_says_it_waited(hard_run: dict[str, Any]) -> None:
    waited = sum(1 for c in hard_run["calls"] if c["found"].waited)
    said = [line for line in hard_run["lines"] if "letting go of everything for" in line]
    assert len(said) == waited > 0
    assert all("something had to be let by first" in line for line in said)


# ------------------------------------------------------------- what moves near


def _track(places: list[tuple[int, int]], **kw: Any) -> Track:
    history = [(8 * n, x, y) for n, (x, y) in enumerate(places)]
    return Track(1, "thing-9", 100, 100, 8, 8, 0, 8 * len(places), history=history, **kw)


def test_a_thing_moves_when_it_moved_at_each_of_its_last_looks() -> None:
    assert MOVING_LOOKS == 3
    assert _moving(_track([(10, 50), (18, 50), (26, 50)]))
    assert _moving(_track([(0, 0), (0, 0), (10, 50), (18, 50), (10, 50)]))  # back again
    assert _moving(_track([(10, 50), (10, 58), (10, 66)]))  # up or down too
    assert not _moving(_track([(10, 50), (18, 50), (18, 50)]))  # moved once: came in
    assert not _moving(_track([(10, 50), (10, 50), (18, 50)]))
    assert not _moving(_track([(10, 50), (11, 50), (12, 50)]))  # a pixel: the camera
    assert not _moving(_track([(10, 50), (18, 50)]))  # too few looks


def _standing(level: Any, monkeypatch: pytest.MonkeyPatch, looks: int = 30) -> ScreenWatch:
    """A watch of the player standing at the start of a level of the practice game's
    rules, ``looks`` looks."""
    monkeypatch.setattr(toy_hopper, "_level", lambda number: level)
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    connection.connect("fake", game="hopper", seed=0)
    adapter = connection.adapter
    names = [b.name for b in adapter.buttons() if b.name not in ("start", "select")]
    player = find_player_in_game(connection, names)
    assert player is not None
    watch = ScreenWatch(player)
    watch.begin_go()
    for step in range(looks * DEFAULT_LOOK_EVERY):
        result = adapter.step(FRAMES, pressed=[], screenshot=step % DEFAULT_LOOK_EVERY == 0)
        if result.frame is not None:
            watch.look(result.frame)
    connection.disconnect()
    return watch


def test_a_walker_pacing_in_reach_moves_and_still_things_do_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    walker = _standing(((), (), ((96, 146),), ()), monkeypatch)
    movers = walker.movers()
    assert len(movers) == 1
    moving = next(t for t in walker._tracker.tracks() if t.id == movers[0])
    assert 96 <= moving.history[-1][1] <= 146 + 1
    # Out of reach (128 pixels across), it is not counted.
    far = _standing(((), (), ((400, 450),), ()), monkeypatch)
    assert far.movers() == ()
    # A wall, coins and a gap in reach stay put.
    still = _standing((((9, 2),), (6,), (), ((4, toy_hopper.COIN_ROW),)), monkeypatch)
    assert still.movers() == ()


def test_a_thing_cut_by_the_screens_edge_or_on_the_glass_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watch = _standing(((), (), ((96, 146),), ()), monkeypatch)
    real = watch._tracker.tracks()
    moving = next(t for t in real if t.id == watch.movers()[0])
    width = 256
    for change in ({"x": 0}, {"x": width - moving.width}, {"glass": True}, {"missing": 1}):
        changed = replace(moving, **change)
        monkeypatch.setattr(watch._tracker, "tracks", lambda c=changed: (c,))
        assert watch.movers() == (), change
    one_in = replace(moving, x=1)
    monkeypatch.setattr(watch._tracker, "tracks", lambda: (one_in,))
    assert watch.movers() == (one_in.id,)


class _Seen:
    def __init__(self) -> None:
        self.now: tuple[int, ...] = ()

    def movers(self) -> tuple[int, ...]:
        return self.now


def test_the_runner_notes_where_something_moved_and_forgets_a_story_gone_back_over(
    lab: Lab,
) -> None:
    r = lab.runner()
    seen = _Seen()
    own = r._watch
    r._watch = seen  # type: ignore[assignment]
    for step in range(0, 40, 2):
        seen.now = (7,) if 10 <= step <= 14 else ()
        r._note_movers(step)
    assert list(r._movers_at) == [10, 12, 14]
    assert r._moved_since(0) and r._moved_since(14)
    assert not r._moved_since(15)
    # Gone back to step 12: what was noted from there on is of a story undone.
    seen.now = ()
    r._note_movers(12)
    assert list(r._movers_at) == [10]
    assert not r._moved_since(11)
    # A new go begins with nothing noted.
    seen.now = (7,)
    r._note_movers(30)
    assert list(r._movers_at) == [10, 30]
    r._watch = own
    r.begin()
    assert list(r._movers_at) == []
