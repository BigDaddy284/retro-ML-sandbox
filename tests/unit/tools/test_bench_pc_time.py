"""T-1084: the practice bench can give searches the time Boss's PC gives them.

On his PC almost every search after a lost life ran out of its 15 seconds; on the
bench every search could make all its tries. The runner now times going back on a
clock it is handed (real time unless one is), and the bench, asked for ``pc_time``,
hands it one that the practice game moves on by what each emulator call costs on
his PC. Without ``pc_time`` nothing changes.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter, toy_hopper
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.services import ConnectionService
from retro_ai_lab.tools import practice_bench
from retro_ai_lab.tools.practice_bench import (
    PC_LOAD,
    PC_SAVE,
    PC_SHOT,
    PC_STEP,
    PcClock,
    Report,
    build_parser,
    main,
    run,
)
from retro_ai_lab.training import episode
from retro_ai_lab.training.chance import Chance
from retro_ai_lab.training.earned import Rise
from retro_ai_lab.training.search import BUDGET, Search
from retro_ai_lab.training.service import WAY_SECONDS
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, Lab, steps
from tests.unit.training.test_last_chance_in_a_go import LOG, LONG, LONG_DIED, going, said
from tests.unit.training.test_rises_asked import Keeper, go, learn, rise
from tests.unit.training.test_search_at_a_loss import searching

lab = going_back.lab  # the practice game behind the real services (pytest fixture)


class Clock:
    """A clock that moves on by ``by`` seconds each time it is read."""

    def __init__(self, by: float) -> None:
        self.by = by
        self.now = 0.0
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        self.now += self.by
        return self.now


class Spy:
    """Stands before one of the runner's timed parts: notes the clock it is handed and
    what it answers."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        self.real = getattr(episode, name)
        self.clocks: list[object] = []
        self.answers: list[Any] = []
        monkeypatch.setattr(episode, name, self)

    def __call__(self, *args: object, **kw: object) -> Any:
        self.clocks.append(kw.get("clock"))
        got = self.real(*args, **kw)
        self.answers.append(got)
        return got


# ----------------------------------------------------------- the runner's clock


def test_a_search_on_a_clock_past_its_time_makes_no_try(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    spy = Spy(monkeypatch, "find_way")
    clock = Clock(1000.0)  # every reading is long past any limit
    r, _ = searching(lab, way_seconds=4.5, way_clock=clock)
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
        steps(r, DIED_AT)
    assert spy.clocks == [clock]
    (search,) = spy.answers
    assert isinstance(search, Search)
    assert (search.tries, search.out_of_time, search.way) == (0, True, None)
    assert (r.ways_sought, r.ways_found) == (1, 0)
    lines = [line for line in said(caplog) if line.startswith("Lost a life")]
    # The search read the clock when it began, before what would have been its first
    # play, and at the end: 2,000 seconds between the first and last reading.
    assert clock.reads == 3
    assert lines == [
        f"Lost a life at step {DIED_AT}. Went back {DIED_AT} steps and made 0 tries in "
        "2000.0 s, all the time a search may take: none got past."
    ]
    r.finish()


def test_a_search_on_real_time_is_handed_no_clock(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The default is real time, as before: the search keeps its own default clock.
    spy = Spy(monkeypatch, "find_way")
    r, _ = searching(lab, way_seconds=1000.0)
    r.begin()
    steps(r, DIED_AT)
    assert spy.clocks == [None]
    assert spy.answers[0].tries > 0 and r.ways_found == 1
    r.finish()


def test_settling_on_a_clock_past_its_time_plays_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settling = Spy(monkeypatch, "last_chance")
    searching_spy = Spy(monkeypatch, "find_way")
    clock = Clock(1000.0)
    r, _ = going(lab, LONG, last_chance=True, way_seconds=1.5, way_clock=clock)
    r.begin()
    steps(r, LONG_DIED - 1)
    with caplog.at_level(logging.INFO, logger=LOG):
        assert r.step()
    # The runner's own count of the time: up before the first asking.
    assert settling.clocks == []
    assert said(caplog)[0] == (
        f"Lost a life at step {LONG_DIED}. Finding from when on that was settled took "
        "longer than the time a search may take, so the AI looks for a way past as it "
        "did before."
    )
    assert searching_spy.clocks == [clock] and searching_spy.answers[0].tries == 0
    r.finish()


def test_settling_hands_its_clock_on(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settling = Spy(monkeypatch, "last_chance")
    clock = Clock(0.001)  # time enough
    r, _ = going(lab, LONG, last_chance=True, way_seconds=1000.0, way_clock=clock)
    r.begin()
    steps(r, LONG_DIED - 1)
    with caplog.at_level(logging.INFO, logger=LOG):
        assert r.step()
    assert settling.clocks and all(c is clock for c in settling.clocks)
    assert all(isinstance(a, Chance) for a in settling.answers)
    # The time it says it took is the clock's: a thousandth of a second a reading.
    line = said(caplog)[0]
    assert "s to find out" in line and "(0.0 s" not in line.replace(", 0.0 s", "")
    r.finish()


def _asks_about_a_rise(
    lab: Lab, asked: Spy, ticking: str, clock: Clock | None
) -> tuple[list[object], list[Any], list[tuple[str, bool]]]:
    """Stands still for 64 steps, and is paid at the 64th for the game's clock going up
    (its top byte goes up every 256 frames): did it go up whatever was held? The game
    is asked, on ``clock``. The clocks handed on, the answers, and what was told."""
    asked.clocks.clear()
    asked.answers.clear()
    keeper = Keeper(lambda var_id: var_id == ticking)  # only that value is asked about
    lab.agent.script.extend([lab.move()] * 66)
    r = go(lab, keeper) if clock is None else go(lab, keeper, way_clock=clock)
    for _ in range(63):
        assert r.step()
    lab.bus.publish(rise(ticking))
    assert r.step()
    r.finish()
    lab.agent.script.clear()
    return list(asked.clocks), list(asked.answers), keeper.told


def test_a_rise_asked_on_a_clock_past_its_time_is_not_answered(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticking = learn(lab, "Clock", LAYOUT.clock + 1).id
    asked = Spy(monkeypatch, "rose_anyway")
    clock = Clock(1000.0)
    clocks, answers, told = _asks_about_a_rise(lab, asked, ticking, clock)
    assert clocks == [clock]
    assert answers == [None]  # no play was started: no answer, nothing told
    assert told == []
    # With time enough it is answered, as on real time: it went up just the same.
    timed = Clock(0.001)
    assert _asks_about_a_rise(lab, asked, ticking, timed) == (
        [timed],
        [Rise(True, 15)],
        [(ticking, True)],
    )
    assert _asks_about_a_rise(lab, asked, ticking, None) == (
        [None],
        [Rise(True, 15)],
        [(ticking, True)],
    )


@pytest.mark.parametrize("clock", [5, "now", 1.5])
def test_a_clock_that_cannot_be_read_is_refused(lab: Lab, clock: object) -> None:
    with pytest.raises(ConfigurationError, match="way_clock"):
        lab.runner(way_clock=clock)


# ----------------------------------------------------------------- the PC's clock


def _connected() -> tuple[ConnectionService, FakeEmulatorAdapter]:
    connection = ConnectionService(default_registry(), EventBus())
    connection.connect("fake", game="hopper", seed=3)
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    return connection, adapter


def test_the_costs_are_those_measured_on_the_pc() -> None:
    assert (PC_STEP, PC_SHOT, PC_LOAD, PC_SAVE) == (0.0035, 0.055, 0.010, 0.010)
    # A play of a search as his log has it: 44.5 steps, 1.77 screenshots, one load.
    assert round(44.5 * PC_STEP + 1.77 * PC_SHOT + PC_LOAD, 3) == 0.263
    # A play that settles a loss: 44.0 steps, no screenshot, one load.
    assert round(44.0 * PC_STEP + PC_LOAD, 3) == 0.164


def test_the_clock_moves_by_the_cost_of_each_call() -> None:
    connection, adapter = _connected()
    try:
        clock = PcClock()
        assert clock() == 0.0
        clock.attach(adapter)
        right = [b for b in adapter.buttons() if b.name == "right"]
        readings = [clock()]
        adapter.step(1, pressed=right)
        readings.append(clock())
        adapter.step(4, pressed=right, screenshot=True, reads=[("ram", 0, 4)])
        readings.append(clock())
        adapter.save_state("a")
        readings.append(clock())
        adapter.step(2, watch=False)
        readings.append(clock())
        adapter.load_state("a")
        readings.append(clock())
        # Calls going back does not make cost nothing.
        adapter.capture_frame()
        adapter.read_memory("ram", 0, 8)
        adapter.set_input(right)
        adapter.advance_frames(3)
        readings.append(clock())
        assert (clock.steps, clock.shots, clock.saves, clock.loads) == (3, 1, 1, 1)
        gaps = [round(b - a, 9) for a, b in itertools.pairwise(readings)]
        assert gaps == [PC_STEP, PC_STEP + PC_SHOT, PC_SAVE, PC_STEP, PC_LOAD, 0.0]
        assert clock() == clock()  # reading it moves nothing
    finally:
        connection.disconnect()


def test_the_game_plays_as_it_would_without_the_clock() -> None:
    def play(attach: bool) -> tuple[bytes, list[bytes]]:
        connection, adapter = _connected()
        try:
            if attach:
                PcClock().attach(adapter)
            names = {b.name: b for b in adapter.buttons()}
            shots = []
            adapter.save_state("s")
            for i in range(30):
                held = [names["right"]] + ([names["a"]] if i % 7 == 0 else [])
                got = adapter.step(2, pressed=held, screenshot=i % 5 == 0, reads=[("ram", 0, 16)])
                if got.frame is not None:
                    shots.append(got.frame.pixels)
                shots.append(got.reads[0])
            adapter.load_state("s")
            adapter.step(3, pressed=[names["right"]])
            return adapter.read_memory("ram", 0, 64), shots
        finally:
            connection.disconnect()

    assert play(True) == play(False)


def test_each_clock_counts_its_own_game() -> None:
    first, a = _connected()
    second, b = _connected()
    try:
        one, two = PcClock(), PcClock()
        one.attach(a)
        two.attach(b)
        a.step(1)
        a.step(1)
        b.save_state("x")
        assert (one.steps, one.saves, two.steps, two.saves) == (2, 0, 0, 1)
    finally:
        first.disconnect()
        second.disconnect()


# ------------------------------------------------------------------- the bench


def _hard(number: int) -> tuple:
    """The practice hopper's hard levels: a walker before every gap there is room for."""
    gaps, walls, walkers, coins = REAL_LEVEL(number)
    extra = []
    for first, _wide in gaps:
        low = (first - 4) * toy_hopper.TILE
        high = first * toy_hopper.TILE - toy_hopper.WALKER_SIZE
        clash = any(not (high + 14 < a or b + 14 < low) for a, b in walkers)
        wall = any(first - 5 <= w <= first for w in walls)
        if not clash and not wall and first - 4 > 8:
            extra.append((low, high))
    return gaps, walls, tuple(sorted((*walkers, *extra))), coins


REAL_LEVEL = toy_hopper._level


def _hard_run(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> tuple[Report, list[Search]]:
    monkeypatch.setattr(toy_hopper, "_level", _hard)
    found: list[Search] = []
    real = episode.find_way

    def spy(*args: object, **options: object) -> Search:
        got = real(*args, **options)  # type: ignore[arg-type]
        found.append(got)
        return got

    monkeypatch.setattr(episode, "find_way", spy)
    report = run(HARD_GOES, seed=0, look_ahead=True, dying_frames=48, **kw)
    return report, found


# Longer than any one play of a search on the PC: a play is started before the time is
# up and finished after it. (The longest seen: some 100 steps, a screenshot in five.)
ONE_PLAY = 2.0
HARD_GOES = 2  # enough for searches to run out of time on this level


@pytest.fixture(scope="module")
def pc_runs() -> tuple[tuple[Report, list[Search]], tuple[Report, list[Search]]]:
    """The same short run on a hard level twice, with the PC's time."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        first = _hard_run(monkeypatch, pc_time=True)
    with pytest.MonkeyPatch.context() as monkeypatch:
        second = _hard_run(monkeypatch, pc_time=True)
    return first, second


def test_with_the_pc_s_time_the_bench_is_repeatable(pc_runs: Any) -> None:
    (one, searches_one), (two, searches_two) = pc_runs
    assert one.lines() == two.lines()
    assert [(s.tries, s.seconds, s.out_of_time) for s in searches_one] == [
        (s.tries, s.seconds, s.out_of_time) for s in searches_two
    ]


def test_with_the_pc_s_time_searches_end_at_the_limit(pc_runs: Any) -> None:
    (report, searches), _ = pc_runs
    assert report.pc_time and report.ways_sought + report.ways_ahead >= len(searches) > 0
    cut = [s for s in searches if s.out_of_time]
    assert cut, "no search ran out of time"
    for search in cut:
        # It stopped at the limit, before its tries ran out, and started no play after.
        assert WAY_SECONDS <= search.seconds < WAY_SECONDS + ONE_PLAY
        assert search.tries < BUDGET
    for search in searches:
        assert search.seconds < WAY_SECONDS + ONE_PLAY  # none started a play after its time
        # What 15 seconds on the PC allows: every try costs a load and some steps.
        assert search.tries <= WAY_SECONDS / (PC_LOAD + PC_STEP) + 1


def test_without_the_pc_s_time_the_bench_is_built_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[dict[str, object]] = []

    class StopError(Exception):
        pass

    def service(*args: object, **options: object) -> None:
        built.append(options)
        raise StopError

    monkeypatch.setattr(practice_bench, "TrainingService", service)
    for pc_time in (False, True):
        with pytest.raises(StopError):
            run(1, pc_time=pc_time)
    off, on = built
    assert (off["way_seconds"], off["way_clock"]) == (None, None)
    assert on["way_seconds"] == WAY_SECONDS == 15.0
    assert isinstance(on["way_clock"], PcClock)

    # Everything else as before (the services it is handed are new ones each run).
    def plain(options: dict[str, object]) -> dict[str, object]:
        return {
            k: v if v is None or isinstance(v, (bool, int, float, str)) else type(v)
            for k, v in options.items()
            if k not in ("way_seconds", "way_clock")
        }

    assert plain(off) == plain(on)


# --------------------------------------------------------- refusals and the report


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_a_wrong_pc_time_is_refused(value: object) -> None:
    with pytest.raises(ConfigurationError, match="pc_time"):
        run(1, pc_time=value)  # type: ignore[arg-type]


def test_the_report_says_when_the_pc_s_time_was_used() -> None:
    plain = Report(seed=0, goes=1, max_steps=10, algorithm="dqn")
    timed = Report(seed=0, goes=1, max_steps=10, algorithm="dqn", pc_time=True)
    assert "PC" not in plain.lines()[0] and plain.lines()[0].endswith(".")
    assert timed.lines()[0] == (
        plain.lines()[0][:-1] + ", each search given 15 seconds at the pace of the PC of 27 Nov."
    )
    assert timed.lines()[1:] == plain.lines()[1:]


def test_the_command_line_asks_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_parser().parse_args([]).pc_time is False
    assert build_parser().parse_args(["--pc-time"]).pc_time is True
    asked: list[bool] = []

    def fake(goes: int, **kw: Any) -> Report:
        asked.append(kw["pc_time"])
        return Report(seed=0, goes=goes, max_steps=10, algorithm="dqn", pc_time=kw["pc_time"])

    monkeypatch.setattr(practice_bench, "run", fake)
    assert main(["--goes", "1", "--pc-time"]) == 0
    assert main(["--goes", "1"]) == 0
    assert asked == [True, False]
