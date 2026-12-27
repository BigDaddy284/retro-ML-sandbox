"""T-1096: the real-game bench counts by the game, along the timeline played.

These run everywhere, with a stub in place of the console (no ROM, no
stable-retro). The stub is not a game and not a practice game: it is a counter
the tests can drive, here only so the bench's own sums can be checked.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.types import Button, Frame
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.policy import Policy
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.training.episode import EpisodeResult
from retro_ai_lab.training.records import EpisodeRecord, Mode
from retro_ai_lab.understanding import Encoding, VariableKind
from tests.real_games import bench
from tests.real_games.bench import (
    CoreAdapter,
    Noisy,
    NoisyPupil,
    Played,
    Report,
    Told,
    TruthCount,
    goes_from,
    total,
)

WIDTH, HEIGHT = 32, 24


class StubCore:
    """Holding ``a`` scores 10 every 8th frame; a frame with ``b`` held costs a life,
    and the third one starts the count again (score 0, lives 3)."""

    system = "Stub"
    buttons = ("a", "b", "left", "right", "start")

    def __init__(self) -> None:
        self.frame = 0
        self.score = 0
        self.lives = 3
        self.x = WIDTH // 2
        self.closed = False

    def step(self, held: frozenset[str]) -> None:
        self.frame += 1
        if "a" in held and self.frame % 8 == 0:
            self.score += 10
        if "b" in held:
            self.lives -= 1
            if self.lives == 0:
                self.score, self.lives = 0, 3
        self.x = max(0, min(WIDTH - 1, self.x + ("right" in held) - ("left" in held)))

    def ram(self) -> bytes:
        out = bytearray(64)
        out[0] = self.frame & 0xFF
        out[2] = self.score & 0xFF
        out[3] = (self.score >> 8) & 0xFF
        out[4] = self.lives
        out[5] = self.x
        return bytes(out)

    def screen(self) -> tuple[int, int, int, bytes]:
        pixels = bytearray(WIDTH * HEIGHT * 3)
        at = (HEIGHT // 2 * WIDTH + self.x) * 3
        pixels[at : at + 3] = b"\xff\xff\xff"
        return WIDTH, HEIGHT, 3, bytes(pixels)

    def save(self) -> bytes:
        return bytes((self.frame & 0xFF, self.frame >> 8 & 0xFF, self.lives, self.x)) + (
            self.score.to_bytes(4, "little")
        )

    def load(self, state: bytes) -> None:
        self.frame = state[0] | state[1] << 8
        self.lives, self.x = state[2], state[3]
        self.score = int.from_bytes(state[4:8], "little")

    def truth(self, name: str) -> int | None:
        return {"score": self.score, "lives": self.lives}.get(name)

    def close(self) -> None:
        self.closed = True


def _adapter() -> tuple[CoreAdapter, StubCore]:
    made: list[StubCore] = []

    def make() -> StubCore:
        made.append(StubCore())
        return made[-1]

    adapter = CoreAdapter(core=make, game="stub")
    adapter.connect()
    return adapter, made[0]


def _hold(adapter: CoreAdapter, name: str | None, frames: int) -> None:
    adapter.set_input([Button(name, name.capitalize())] if name else [])
    adapter.advance_frames(frames)


def test_points_lives_and_games_are_counted_by_the_game() -> None:
    count = TruthCount()
    count.look(0, 3, 4)  # the first look only notes where the game is
    count.look(20, 3, 4)
    count.look(20, 2, 4)
    count.look(50, 2, 4)
    count.look(0, 3, 4)  # the score started again: a game, not minus fifty points
    count.look(10, 3, 4)
    assert count.played == Played(points=60, lost=1, frames=24, games=1)
    # Lives going up are not lives lost, and a jump of two is not one life.
    count.look(10, 1, 4)
    assert count.played.lost == 1
    # A title screen's rubbish above 16 bits is not points; lives out of range are not read.
    fresh = TruthCount()
    fresh.look(0x20000, 3, 1)
    fresh.look(0x20014, 200, 1)
    fresh.look(0x20014, 2, 1)
    assert fresh.played == Played(points=20, lost=0, frames=3, games=0)
    # No score to read: only the clock runs.
    blind = TruthCount()
    blind.look(None, None, 7)
    assert blind.played == Played(frames=7)


def test_a_load_puts_the_count_back_with_the_game() -> None:
    adapter, core = _adapter()
    _hold(adapter, "a", 16)
    assert adapter.count.played == Played(points=20, frames=16)
    adapter.save_state("spot")
    _hold(adapter, "a", 80)  # a look ahead: 100 more points
    _hold(adapter, "b", 1)  # and a life
    assert adapter.count.played == Played(points=120, lost=1, frames=97)
    adapter.load_state("spot")
    assert adapter.count.played == Played(points=20, frames=16)  # none of it happened
    assert (core.score, core.lives) == (20, 3)
    _hold(adapter, "a", 8)
    assert adapter.count.played == Played(points=30, frames=24)  # and it goes on from there
    assert adapter.frames == 16 + 81 + 8 and adapter.loads == 1  # the console's clock ran on
    with pytest.raises(ConfigurationError, match="No save state"):
        adapter.load_state("nowhere")
    adapter.disconnect()
    assert core.closed


def test_the_app_gets_memory_screen_and_buttons_and_no_truth() -> None:
    adapter, _core = _adapter()
    assert [b.name for b in adapter.buttons()] == ["a", "b", "left", "right", "start"]
    regions = adapter.memory_regions()
    assert [(r.name, r.size) for r in regions] == [("ram", 64)]
    _hold(adapter, "a", 8)
    assert adapter.read_memory("ram", 2, 2) == b"\x0a\x00"
    frame = adapter.capture_frame()
    assert (frame.width, frame.height, len(frame.pixels)) == (WIDTH, HEIGHT, WIDTH * HEIGHT * 3)
    # The app's side of an adapter has no count and no truth: those are the bench's.
    assert not hasattr(bench.EmulatorAdapter, "count")
    assert not hasattr(bench.EmulatorAdapter, "truth")
    adapter.disconnect()


def test_goes_are_told_apart_by_loads_of_the_start_spot() -> None:
    def p(points: int, frames: int) -> Played:
        return Played(points=points, frames=frames)

    capture = [
        ("training", p(999, 9999), p(0, 100)),  # a go begins at the start spot
        ("back0", p(40, 500), p(20, 300)),  # a look ahead put back: not a go's end
        ("training", p(60, 700), p(0, 100)),  # the go came to 60 points in 600 frames
        ("training", p(0, 100), p(0, 100)),  # a load with no play after it: no go
        ("training", p(10, 350), p(0, 100)),
    ]
    assert goes_from(capture, "training") == (p(60, 600), p(10, 250))
    assert goes_from(capture, "elsewhere") == ()
    assert total(goes_from(capture, "training")) == p(70, 850)


class _Space:
    def __len__(self) -> int:
        return 5


class _Learner:
    space = _Space()
    known = 7

    def greedy(self, state: object) -> int:
        return 3


def test_noisy_is_the_learner_with_a_share_of_random_moves() -> None:
    learner = _Learner()
    assert [Noisy(learner, 0.0, 1).greedy(None) for _ in range(20)] == [3] * 20  # type: ignore[arg-type]
    one = Noisy(learner, 1.0, 1)  # type: ignore[arg-type]
    moves = [one.greedy(None) for _ in range(200)]
    assert set(moves) == {0, 1, 2, 3, 4}
    some = Noisy(learner, 0.05, 2)  # type: ignore[arg-type]
    others = sum(some.greedy(None) != 3 for _ in range(2000))
    assert 40 <= others <= 140  # one in twenty, less the one in five that is 3 by chance
    assert some.known == 7  # everything else is the learner's own
    with pytest.raises(ConfigurationError):
        Noisy(learner, 1.5, 0)  # type: ignore[arg-type]


def test_a_noisy_learner_of_lessons_is_a_copy_with_a_share_of_random_choices() -> None:
    space = ActionSpace.from_buttons([Button(n, n) for n in ("left", "right", "a")])
    space.rest(["a"])
    pupil = Pupil(space, inputs=4, seed=1)
    pupil._trusted = True
    row = np.ones(4)
    own = pupil.choose(row)
    same = NoisyPupil.of(pupil, 0.0, 1)
    assert [same.choose(row) for _ in range(20)] == [own] * 20
    assert same.trusted and same.space is space
    assert same.values(row) == pytest.approx(pupil.values(row), abs=1e-4)
    assert {NoisyPupil.of(pupil, 1.0, 1).choose(row)} <= set(space.live)
    always = NoisyPupil.of(pupil, 1.0, 1)
    assert {always.choose(row) for _ in range(200)} == set(space.live)
    some = NoisyPupil.of(pupil, 0.05, 2)
    others = sum(some.choose(row) != own for _ in range(2000))
    assert 35 <= others <= 110  # one in twenty, less the one in three that is it by chance
    with pytest.raises(ConfigurationError):
        NoisyPupil.of(pupil, 1.5, 0)


def test_the_ai_is_judged_with_its_lessons_and_random_buttons_without(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: list[dict[str, Pupil] | None] = []

    class Races(bench.TrainingService):
        def compete(self, *args: Any, **kw: Any) -> Any:
            given.append(kw.get("pupils"))
            results = super().compete(*args, **kw)
            return {
                name: tuple(replace(r, steps=50, taught_steps=20 * len(given)) for r in goes)
                for name, goes in results.items()
            }

    monkeypatch.setattr(bench, "TrainingService", Races)
    report = bench.run(StubCore, game="stub", minutes=0.2, seed=1, eval_goes=2, eval_steps=20)
    assert len(given) == 2
    assert given[0] is not None and isinstance(given[0]["entrant"], NoisyPupil)
    assert given[1] is None
    assert report.by_lessons == (40, 100)
    assert "the AI chose by its lessons on 40 of 100 steps" in report.text()
    assert "chose by its lessons" not in Report("stub", 1.0, 4, ai=report.ai).text()


def test_the_ai_is_judged_with_what_it_practised_and_random_buttons_without(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: list[dict[str, Policy] | None] = []
    asked: list[bool] = []

    class Races(bench.TrainingService):
        def __init__(self, *args: Any, **kw: Any) -> None:
            asked.append(kw["practise"])
            super().__init__(*args, **kw)

        def stop(self) -> None:
            super().stop()
            if self._practise:
                network = Policy((40, 40), len(self.agent.space), seed=1)
                network._steps = 2048
                self._practice = self._practice_of(network)

        def compete(self, *args: Any, **kw: Any) -> Any:
            given.append(kw.get("networks"))
            return super().compete(*args, **{**kw, "networks": None})

    monkeypatch.setattr(bench, "TrainingService", Races)
    report = bench.run(StubCore, game="stub", minutes=0.1, seed=1, eval_goes=1, eval_steps=20)
    assert given[0] is not None and given[0]["entrant"].steps == 2048 and given[1] is None
    report.practised = 2048
    assert "the AI had studied 2,048 steps of practice" in report.text()
    given.clear()
    report = bench.run(
        StubCore, game="stub", minutes=0.1, seed=1, eval_goes=1, eval_steps=20, practise=False
    )
    assert given == [None, None] and asked == [True, False]
    assert report.practised == 0 and "steps of practice" not in report.text()


def test_the_report_puts_goes_in_thirds_and_says_both_measures() -> None:
    report = Report("stub", 1.0, 4)
    assert report.limit == 3600
    report.goes = [
        (1000, Played(points=20, lost=1, frames=900)),
        (1300, Played(points=40, lost=2, frames=300)),
        (3599, Played(points=100, lost=1, frames=1000)),
        (3700, Played(points=10, lost=0, frames=100)),  # ended past the limit: the last third
    ]
    first, second, third = report.thirds()
    assert (len(first), len(second), len(third)) == (1, 1, 2)
    assert total(third) == Played(points=110, lost=1, frames=1100)
    report.ai = (Played(points=60, lost=3, frames=3000), Played(points=0, lost=1, frames=1000))
    report.random = (Played(points=20, lost=4, frames=2000),)
    text = report.text()
    assert "third 3: 2 goes, 110 points, 1 lives lost, 1100 frames" in text
    assert "the AI: 2 goes, 60 points, 4 lives lost, 4000 frames: 15.0 points a life" in text
    assert "random: 1 goes, 20 points, 4 lives lost, 2000 frames: 5.0 points a life" in text
    assert "points a go: median 60, best 60" in text
    assert Played(points=3, frames=1000).describe().endswith("3.00 points per 1000 frames")


def test_tell_reads_a_place_and_says_what_it_wants() -> None:
    assert Told.parse("score=ram:592:u16le") == Told(VariableKind.SCORE, "ram", 592, Encoding.U16LE)
    assert Told.parse("lives=ram:602:u8") == Told(VariableKind.LIVES, "ram", 602, Encoding.U8)
    for wrong in ("score", "coins=ram:1:u8", "score=ram:x:u8", "score=ram:1:u64"):
        with pytest.raises(ConfigurationError, match="--tell wants"):
            Told.parse(wrong)


def test_the_whole_bench_runs_the_app_on_a_core() -> None:
    report = bench.run(StubCore, game="stub", minutes=0.5, seed=1, eval_goes=3, eval_steps=60)
    assert report.steps > 0 and report.summary.startswith("Watching")
    assert sum(len(part) for part in report.thirds()) == len(report.goes)
    assert len(report.ai) == 3 and len(report.random) == 3
    assert all(0 < p.frames <= 60 * 4 for p in (*report.ai, *report.random))
    assert total(report.random).points > 0  # random buttons hold "a" some of the time
    assert report.text().count("\n") >= 6
    with pytest.raises(ConfigurationError, match="minutes"):
        bench.run(StubCore, game="stub", minutes=0)


def test_without_stable_retro_it_says_how_to_get_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import builtins

    real_import = builtins.__import__

    def no_retro(name: str, *args: object, **kwargs: object) -> object:
        if name == "stable_retro":
            raise ImportError("No module named 'stable_retro'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_retro)
    assert bench.main(["Airstriker-Genesis-v0", "--minutes", "1"]) == 2
    assert 'pip install -e ".[realgames]"' in capsys.readouterr().err


# ------------------------------------------------- where the console starts (T-1098)


class _FakeRetro:
    """stable-retro as far as ``RetroCore`` asks of it: which start it was made with."""

    class State:
        DEFAULT = "default"
        NONE = "none"

    class Actions:
        ALL = "all"

    def __init__(self, with_start: set[str]) -> None:
        self.with_start = with_start
        self.made: list[tuple[str, str]] = []
        self.closed = 0

    def make(self, game: str, *, state: str, use_restricted_actions: str, render_mode: None):
        self.made.append((game, state))
        outer = self
        inside = state == self.State.DEFAULT and game in self.with_start

        class _Raw:
            buttons = ("B", None, "LEFT", "RIGHT", "START")
            system = "Fake"
            initial_state = b"a save inside the game" if inside else None

        class _Env:
            unwrapped = _Raw()

            def reset(self) -> None:
                pass

            def close(self) -> None:
                outer.closed += 1

        return _Env()


def test_the_console_starts_inside_the_game_unless_told_power_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    fake = _FakeRetro(with_start={"Shooter"})
    monkeypatch.setitem(sys.modules, "stable_retro", fake)
    core = bench.RetroCore("Shooter")  # as a person has it: the game going
    assert core.start == "game" and fake.made == [("Shooter", "default")]
    assert core.buttons == ("b", "left", "right", "start") and core.system == "Fake"
    cold = bench.RetroCore("Shooter", "power-on")
    assert cold.start == "power-on" and fake.made[-1] == ("Shooter", "none")
    # A game stable-retro keeps no in-game save for is not quietly started from power on.
    with pytest.raises(ConfigurationError, match="--start power-on"):
        bench.RetroCore("Homebrew")
    assert fake.closed == 1 and fake.made[-1] == ("Homebrew", "default")
    assert bench.RetroCore("Homebrew", "power-on").start == "power-on"
    with pytest.raises(ConfigurationError, match="start is one of game, power-on"):
        bench.RetroCore("Shooter", "level 2")
    assert fake.made[-1] == ("Homebrew", "none")  # refused before anything was made


def test_the_command_takes_the_start_and_the_report_says_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = bench.build_parser()
    assert parser.parse_args(["G"]).start == "game" == bench.DEFAULT_START
    assert parser.parse_args(["G", "--start", "power-on"]).start == "power-on"
    with pytest.raises(SystemExit):
        parser.parse_args(["G", "--start", "level-2"])
    capsys.readouterr()
    assert (
        Report("stub", 1.0, 4, start="game")
        .text()
        .startswith(
            "stub, 1 minutes of the console's clock, seed 4, started inside the game: 0 goes"
        )
    )
    assert ", seed 4, started from power on: " in Report("stub", 1.0, 4, start="power-on").text()
    assert ", seed 4: 0 goes" in Report("stub", 1.0, 4).text()  # a core that does not say
    # The whole command: the core is made with the start asked for, and the run told of it.
    made: list[tuple[str, str]] = []
    told: list[str] = []
    practised: list[object] = []

    class _Core(StubCore):
        def __init__(self, game: str, start: str = bench.DEFAULT_START) -> None:
            super().__init__()
            made.append((game, start))

    def run(core: object, **kwargs: object) -> Report:
        told.append(str(kwargs["start"]))
        practised.append(kwargs["practise"])
        core()  # type: ignore[operator]
        return Report("stub", 1.0, 0, start=str(kwargs["start"]))

    monkeypatch.setattr(bench, "RetroCore", _Core)
    monkeypatch.setattr(bench, "run", run)
    assert bench.main(["stub", "--minutes", "1", "--start", "power-on"]) == 0
    assert told == ["power-on"] and set(made) == {("stub", "power-on")}
    assert "started from power on" in capsys.readouterr().out
    assert bench.main(["stub", "--minutes", "1"]) == 0
    assert told[-1] == "game" and made[-1] == ("stub", "game")
    assert bench.main(["stub", "--minutes", "1", "--old-way"]) == 0
    assert practised == [True, True, False]


# ------------------------------------------------- the AI's own goes, apart (T-1181)


def test_the_report_puts_the_ai_s_own_goes_in_thirds_apart() -> None:
    report = Report("stub", 1.0, 4)
    report.goes = [
        (1000, Played(points=20, lost=1, frames=900)),
        (1300, Played(points=40, lost=2, frames=300)),
        (3599, Played(points=100, lost=1, frames=1000)),
    ]
    report.own = [report.goes[1], report.goes[2]]
    first, second, third = report.own_thirds()
    assert first == ()
    assert second == (Played(points=40, lost=2, frames=300),)
    assert third == (Played(points=100, lost=1, frames=1000),)
    text = report.text()
    heading = "On its own (nothing remembered, no going back):"
    assert heading in text
    after = text.split(heading)[1].splitlines()[1:4]
    assert after == [
        f"  third 1: 0 goes, {Played().describe()}",
        f"  third 2: 1 goes, {Played(points=40, lost=2, frames=300).describe()}",
        f"  third 3: 1 goes, {Played(points=100, lost=1, frames=1000).describe()}",
    ]
    d = report.to_dict()
    assert d["own_thirds"] == [
        {"goes": 0, "points": 0, "lost": 0, "frames": 0, "games": 0},
        {"goes": 1, "points": 40, "lost": 2, "frames": 300, "games": 0},
        {"goes": 1, "points": 100, "lost": 1, "frames": 1000, "games": 0},
    ]
    assert (
        Report("stub", 1.0, 4).to_dict()["own_thirds"]
        == [{"goes": 0, "points": 0, "lost": 0, "frames": 0, "games": 0}] * 3
    )


class _MadeUpGoes(bench.TrainingService):
    """Training that ends a made-up go every four steps, every fifth of them the AI's
    own, moving the console on 40 frames a step: what the bench's loop reads."""

    def step(self) -> bool:
        adapter = self._connection.adapter
        assert isinstance(adapter, CoreAdapter)
        adapter.advance_frames(40)
        self._made = getattr(self, "_made", 0) + 1
        if self._made % 4 == 0:
            self._episodes += 1
            own = self._episodes % 5 == 0
            result = EpisodeResult(10, 400, 0.0, "max_steps", 10, own=own)
            self._history.append(EpisodeRecord(self._episodes, Mode.INDEPENDENT, result, 0))
        return True


def test_a_run_reports_the_goes_whose_record_says_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "TrainingService", _MadeUpGoes)
    report = bench.run(StubCore, game="stub", minutes=0.5, seed=1, eval_goes=0)
    assert len(report.goes) >= 10
    assert report.own == [report.goes[i] for i in range(4, len(report.goes), 5)]
    assert "On its own (nothing remembered, no going back):" in report.text()


# ------------------------------------------- goes handed over part way, apart (T-1185)


def test_the_report_puts_goes_handed_over_in_thirds_of_their_own() -> None:
    report = Report("stub", 1.0, 4)
    report.goes = [
        (1000, Played(points=20, lost=1, frames=900)),
        (1300, Played(points=40, lost=2, frames=300)),
        (3599, Played(points=100, lost=1, frames=1000)),
    ]
    report.handover = [report.goes[0], report.goes[2]]
    first, second, third = report.handover_thirds()
    assert first == (Played(points=20, lost=1, frames=900),)
    assert second == ()
    assert third == (Played(points=100, lost=1, frames=1000),)
    assert report.own_thirds() == ((), (), ())  # a go handed over is not one of these
    text = report.text()
    heading = "Handed over part of the way along:"
    assert heading in text
    after = text.split(heading)[1].splitlines()[1:4]
    assert after == [
        f"  third 1: 1 goes, {Played(points=20, lost=1, frames=900).describe()}",
        f"  third 2: 0 goes, {Played().describe()}",
        f"  third 3: 1 goes, {Played(points=100, lost=1, frames=1000).describe()}",
    ]
    d = report.to_dict()
    assert d["handover_thirds"] == [
        {"goes": 1, "points": 20, "lost": 1, "frames": 900, "games": 0},
        {"goes": 0, "points": 0, "lost": 0, "frames": 0, "games": 0},
        {"goes": 1, "points": 100, "lost": 1, "frames": 1000, "games": 0},
    ]
    assert d["own_thirds"] == [{"goes": 0, "points": 0, "lost": 0, "frames": 0, "games": 0}] * 3


class _MadeUpHandovers(bench.TrainingService):
    """As :class:`_MadeUpGoes`, but of every five goes the fifth is the AI's own from
    the start and the third and fourth are handed over at step 3."""

    def step(self) -> bool:
        adapter = self._connection.adapter
        assert isinstance(adapter, CoreAdapter)
        adapter.advance_frames(40)
        self._made = getattr(self, "_made", 0) + 1
        if self._made % 4 == 0:
            self._episodes += 1
            place = self._episodes % 5
            own, handover = place in (0, 3, 4), 3 if place in (3, 4) else 0
            result = EpisodeResult(10, 400, 0.0, "max_steps", 10, own=own, handover=handover)
            self._history.append(EpisodeRecord(self._episodes, Mode.INDEPENDENT, result, 0))
        return True


def test_a_run_keeps_goes_handed_over_apart_from_the_ai_s_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bench, "TrainingService", _MadeUpHandovers)
    report = bench.run(StubCore, game="stub", minutes=0.5, seed=1, eval_goes=0)
    assert len(report.goes) >= 10
    assert report.own == [report.goes[i] for i in range(4, len(report.goes), 5)]
    assert report.handover == [
        report.goes[i] for i in range(len(report.goes)) if (i + 1) % 5 in (3, 4)
    ]
    assert "Handed over part of the way along:" in report.text()


# ------------------------------------------- kills after a lined-up, aimed step (T-1199)


def test_the_report_says_how_many_rises_came_soon_after_an_aimed_step() -> None:
    report = Report("stub", 1.0, 4)
    # (frame it ended at, own steps, aimed steps, score rises, rises soon after an aimed step)
    report.aimed = [
        (1000, 200, 5, 10, 4),
        (1100, 200, 15, 10, 2),
        (3599, 300, 0, 6, 0),
        (3700, 100, 30, 4, 4),  # past the limit: the last third
    ]
    heading = "Kills after a lined-up, aimed step:"
    text = report.text()
    assert heading in text
    after = text.split(heading)[1].splitlines()[1:4]
    assert after == [
        # 20 aimed steps of 400, each followed by 12: 60% of the own steps by chance
        "  third 1: 6 of 20 score rises came within 12 steps after an aimed step "
        "(20 aimed steps of 400), against 60% by chance",
        "  third 2: no score rises in the AI's own steps",
        # 30 aimed of 400 own: 90%
        "  third 3: 4 of 10 score rises came within 12 steps after an aimed step "
        "(30 aimed steps of 400), against 90% by chance",
    ]
    d = report.to_dict()
    assert d["aimed_thirds"] == [
        {"own_steps": 400, "aimed_steps": 20, "scored": 20, "scored_after_aimed": 6},
        {"own_steps": 0, "aimed_steps": 0, "scored": 0, "scored_after_aimed": 0},
        {"own_steps": 400, "aimed_steps": 30, "scored": 10, "scored_after_aimed": 4},
    ]


def test_chance_is_never_more_than_all_of_them() -> None:
    report = Report("stub", 1.0, 4)
    report.aimed = [(10, 20, 10, 3, 3)]  # 10 aimed steps each followed by 12 cover 20 own steps
    assert (
        "  third 1: 3 of 3 score rises came within 12 steps after an aimed step "
        "(10 aimed steps of 20), against 100% by chance"
    ) in report.text()


class _MadeUpAims(bench.TrainingService):
    """As :class:`_MadeUpGoes`, every go 10 own steps, 2 of them aimed, 3 rises, 1 of
    them soon after an aimed step."""

    def step(self) -> bool:
        adapter = self._connection.adapter
        assert isinstance(adapter, CoreAdapter)
        adapter.advance_frames(40)
        self._made = getattr(self, "_made", 0) + 1
        if self._made % 4 == 0:
            self._episodes += 1
            result = EpisodeResult(
                10,
                400,
                0.0,
                "max_steps",
                10,
                own_steps=10,
                aimed_steps=2,
                scored=3,
                scored_after_aimed=1,
            )
            self._history.append(EpisodeRecord(self._episodes, Mode.INDEPENDENT, result, 0))
        return True


def test_a_run_keeps_each_go_s_aimed_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "TrainingService", _MadeUpAims)
    report = bench.run(StubCore, game="stub", minutes=0.5, seed=1, eval_goes=0)
    assert len(report.goes) >= 10
    assert report.aimed == [(frame, 10, 2, 3, 1) for frame, _ in report.goes]


# ------------------------------------------------ aiming at what it could hit (T-1222)


def test_the_report_says_how_often_it_aimed_at_what_it_could_hit() -> None:
    report = Report("stub", 1.0, 4)
    # (frame it ended at, own steps, those with an enemy on a firing line, aimed steps)
    report.lined = [
        (1000, 200, 60, 5),
        (1100, 200, 20, 15),
        (2000, 50, 0, 0),
        (3599, 300, 30, 0),
        (3700, 100, 10, 4),  # past the limit: the last third
    ]
    heading = "Aiming at what it could hit:"
    text = report.text()
    assert heading in text
    after = text.split(heading)[1].splitlines()[1:4]
    lined = "an enemy on a firing line on"
    assert after == [
        # How often it has something to aim at, then how often it is aiming there.
        f"  third 1: {lined} 80 of 400 own steps (20%), aiming along it on 20 of those (25%)",
        "  third 2: no enemy on a firing line in the AI's own steps",
        f"  third 3: {lined} 40 of 400 own steps (10%), aiming along it on 4 of those (10%)",
    ]
    d = report.to_dict()
    assert d["lined_thirds"] == [
        {"own_steps": 400, "lined_steps": 80, "aimed_steps": 20},
        {"own_steps": 50, "lined_steps": 0, "aimed_steps": 0},
        {"own_steps": 400, "lined_steps": 40, "aimed_steps": 4},
    ]


class _MadeUpLines(bench.TrainingService):
    """As :class:`_MadeUpAims`, every go 10 own steps, 6 of them with an enemy on a
    firing line and 2 of those aimed along it."""

    def step(self) -> bool:
        adapter = self._connection.adapter
        assert isinstance(adapter, CoreAdapter)
        adapter.advance_frames(40)
        self._made = getattr(self, "_made", 0) + 1
        if self._made % 4 == 0:
            self._episodes += 1
            result = EpisodeResult(
                10, 400, 0.0, "max_steps", 10, own_steps=10, lined_steps=6, aimed_steps=2
            )
            self._history.append(EpisodeRecord(self._episodes, Mode.INDEPENDENT, result, 0))
        return True


def test_a_run_keeps_each_go_s_lined_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "TrainingService", _MadeUpLines)
    report = bench.run(StubCore, game="stub", minutes=0.5, seed=1, eval_goes=0)
    assert len(report.goes) >= 10
    assert report.lined == [(frame, 10, 6, 2) for frame, _ in report.goes]
    assert report.aimed == [(frame, 10, 2, 0, 0) for frame, _ in report.goes]  # as before


# ------------------------------- the picture of the state that was put back (T-1223)


class BlankAfterLoad(StubCore):
    """As a real core does, it draws nothing when a state is put back: its screen stays
    black until the next frame."""

    def __init__(self) -> None:
        super().__init__()
        self.blank = False

    def step(self, held: frozenset[str]) -> None:
        super().step(held)
        self.blank = False

    def screen(self) -> tuple[int, int, int, bytes]:
        if self.blank:
            return WIDTH, HEIGHT, 3, bytes(WIDTH * HEIGHT * 3)
        return super().screen()

    def load(self, state: bytes) -> None:
        super().load(state)
        self.blank = True


def _blanking() -> tuple[CoreAdapter, BlankAfterLoad]:
    core = BlankAfterLoad()
    adapter = CoreAdapter(core=lambda: core, game="stub")
    adapter.connect()
    return adapter, core


def _dot(frame: Frame) -> int | None:
    """Where across the screen the one lit pixel is; None on a black screen."""
    return next((i // 3 % WIDTH for i, value in enumerate(frame.pixels) if value), None)


def test_after_a_load_the_picture_is_the_state_s_own() -> None:
    adapter, core = _blanking()
    middle = WIDTH // 2
    assert _dot(adapter.capture_frame()) == middle  # nothing was put back yet: what the core shows
    _hold(adapter, "right", 3)
    adapter.save_state("spot")
    _hold(adapter, "right", 2)
    assert _dot(adapter.capture_frame()) == middle + 5
    for _ in range(2):  # and again after the same slot is put back once more
        adapter.load_state("spot")
        assert core.blank and _dot(adapter.capture_frame()) == middle + 3
        assert adapter.capture_frame().number == adapter.frames
        assert _dot(adapter.capture_frame()) == middle + 3  # looked at twice, the same


def test_the_next_frame_shows_what_the_core_draws() -> None:
    adapter, _ = _blanking()
    adapter.save_state("spot")
    _hold(adapter, "right", 4)
    adapter.load_state("spot")
    _hold(adapter, "left", 1)
    assert _dot(adapter.capture_frame()) == WIDTH // 2 - 1
    # A step that asks for its picture gives the core's too.
    adapter.load_state("spot")
    step = adapter.step(2, pressed=[Button("right", "Right")], screenshot=True)
    assert step.frame is not None and _dot(step.frame) == WIDTH // 2 + 2


def test_each_slot_keeps_its_own_picture() -> None:
    adapter, core = _blanking()
    adapter.save_state("first")
    _hold(adapter, "right", 6)
    adapter.save_state("second")
    adapter.load_state("first")
    assert _dot(adapter.capture_frame()) == WIDTH // 2
    # Saved before the console ran a frame: what was in sight then, not the black screen.
    adapter.save_state("copy")
    adapter.load_state("second")
    assert _dot(adapter.capture_frame()) == WIDTH // 2 + 6
    adapter.load_state("copy")
    assert core.blank and _dot(adapter.capture_frame()) == WIDTH // 2
    assert adapter.read_memory("ram", 5, 1) == bytes([WIDTH // 2])  # the game is back too


def test_a_console_connected_afresh_shows_its_own_picture() -> None:
    adapter, core = _blanking()
    adapter.save_state("spot")
    adapter.load_state("spot")
    adapter.disconnect()
    adapter.connect()
    core.blank, core.x = False, 5  # the console as it now stands
    assert _dot(adapter.capture_frame()) == 5


def test_a_thing_is_seen_where_it_stood_when_its_runs_begin() -> None:
    """What it is for: the app plays one saved moment with each button held and matches
    the things of two runs by where they stood on the first picture."""
    adapter, _ = _blanking()
    adapter.save_state("spot")
    starts = []
    for name in ("left", "right"):
        adapter.load_state("spot")
        starts.append(_dot(adapter.capture_frame()))
        _hold(adapter, name, 5)
    assert starts == [WIDTH // 2, WIDTH // 2]
