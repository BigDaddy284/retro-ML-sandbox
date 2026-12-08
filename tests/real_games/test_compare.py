"""T-1132: the bench writes its numbers, and the compare says whether two builds differ
by more than the bench's own spread.

These run everywhere: the reports are made up, and the bench's command is driven
with its run stood in. No console, no ROM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from tests.real_games import bench, compare
from tests.real_games.bench import Played, Report
from tests.real_games.compare import (
    HEADLINE,
    MEASURES,
    Run,
    Tally,
    check_alike,
    draws,
    paired,
    read_run,
    read_set,
    seed_words,
)

GAME = "Shooter"


def made_up_report(seed: int = 3) -> Report:
    report = Report(GAME, 1.0, seed, start="game")
    report.steps, report.loads = 900, 40
    report.goes = [
        (1000, Played(points=20, lost=1, frames=900, games=1)),
        (1300, Played(points=40, lost=2, frames=300)),
        (3599, Played(points=100, lost=1, frames=1000, games=1)),
        (3700, Played(points=10, lost=0, frames=100)),
    ]
    report.ai = (Played(points=60, lost=3, frames=3000), Played(points=0, lost=1, frames=1000))
    report.random = (Played(points=20, lost=4, frames=2000, games=2),)
    return report


def as_file(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def data_of(
    seed: int,
    last: tuple[int, int, int, int] = (400, 4, 20000, 2),
    *,
    game: str = GAME,
    minutes: float = 90.0,
    early: tuple[int, int, int, int] = (100, 5, 10000, 3),
    ai: tuple[int, int, int, int] = (50, 10, 6000, 0),
    rand: tuple[int, int, int, int] = (300, 10, 6000, 3),
) -> dict[str, Any]:
    """A report file's numbers; each tuple is points, lives lost, frames, games."""

    def part(t: tuple[int, int, int, int]) -> dict[str, int]:
        return dict(zip(("points", "lost", "frames", "games"), t, strict=True)) | {"goes": 2}

    return {
        "bench": bench.REPORT_KIND,
        "game": game,
        "minutes": minutes,
        "seed": seed,
        "start": "game",
        "steps": 1,
        "loads": 1,
        "thirds": [part(early), part(early), part(last)],
        "ai": part(ai),
        "random": part(rand),
    }


def run_of(seed: int, last: tuple[int, int, int, int] = (400, 4, 20000, 2), **kw: Any) -> Run:
    """A run as the compare reads it from a file of :func:`data_of`."""
    d = data_of(seed, last, **kw)

    def t(x: dict[str, int]) -> Tally:
        return Tally(x["goes"], x["points"], x["lost"], x["frames"], x["games"])

    a, b, c = (t(x) for x in d["thirds"])
    return Run(f"seed{seed}", d["game"], d["minutes"], seed, (a, b, c), t(d["ai"]), t(d["random"]))


# A spread like the real bench's: points, lives lost and frames kept, whole runs of
# twelve seeds of the same code on Airstriker (T-1132).
SPREAD = [
    (2800, 2, 83540), (1200, 8, 27864), (1580, 6, 38552), (1980, 4, 38312),
    (3700, 5, 66780), (3100, 6, 65772), (1780, 5, 27944), (1640, 8, 31912),
    (3280, 27, 79068), (2040, 5, 31296), (2900, 2, 77680), (980, 5, 19256),
]  # fmt: skip
NOTHING = (0, 0, 0, 0)


def spread_runs(first_seed: int = 0, factor: float = 1.0) -> list[Run]:
    """The spread, all of it in the last third, its points times ``factor``."""
    return [
        run_of(first_seed + i, (round(p * factor), lost, frames, 0), early=NOTHING)
        for i, (p, lost, frames) in enumerate(SPREAD)
    ]


def result(results: tuple[compare.Compared, ...], name: str) -> compare.Compared:
    return next(r for r in results if r.measure.name == name)


# ------------------------------------------------------------ criterion 1


def test_the_report_gives_its_numbers_by_third_and_the_evaluation() -> None:
    d = made_up_report().to_dict()
    assert d["bench"] == bench.REPORT_KIND == "real-game bench"
    assert (d["game"], d["minutes"], d["seed"], d["start"]) == (GAME, 1.0, 3, "game")
    assert (d["steps"], d["loads"]) == (900, 40)
    assert d["thirds"] == [
        {"goes": 1, "points": 20, "lost": 1, "frames": 900, "games": 1},
        {"goes": 1, "points": 40, "lost": 2, "frames": 300, "games": 0},
        {"goes": 2, "points": 110, "lost": 1, "frames": 1100, "games": 1},
    ]
    assert d["ai"] == {"goes": 2, "points": 60, "lost": 4, "frames": 4000, "games": 0}
    assert d["random"] == {"goes": 1, "points": 20, "lost": 4, "frames": 2000, "games": 2}
    assert json.loads(json.dumps(d)) == d
    empty = Report(GAME, 1.0, 0).to_dict()
    assert [t["goes"] for t in empty["thirds"]] == [0, 0, 0] and empty["ai"]["goes"] == 0


@pytest.fixture
def stood_in(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The bench's command with its core and run stood in: no console."""
    runs: list[int] = []

    class _Core:
        def __init__(self, game: str, start: str = bench.DEFAULT_START) -> None:
            pass

        def close(self) -> None:
            pass

    def run(core: object, **kwargs: Any) -> Report:
        runs.append(int(kwargs["seed"]))
        return made_up_report(int(kwargs["seed"]))

    monkeypatch.setattr(bench, "RetroCore", _Core)
    monkeypatch.setattr(bench, "run", run)
    return runs


def test_the_command_writes_the_numbers_and_prints_the_report_as_before(
    stood_in: list[int], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "seed7.json"
    assert bench.main([GAME, "--seed", "7", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.strip() == made_up_report(7).text()
    assert json.loads(out.read_text(encoding="utf-8")) == made_up_report(7).to_dict()
    assert read_run(out).seed == 7
    # Without --json, nothing is written.
    assert bench.main([GAME, "--seed", "8"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["seed7.json"]
    assert stood_in == [7, 8]


def test_a_place_the_numbers_cannot_go_is_said_before_the_run(
    stood_in: list[int], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.main([GAME, "--json", str(tmp_path / "no" / "such.json")]) == 2
    assert "there is no folder" in capsys.readouterr().err
    assert stood_in == []  # said before the run, not after it
    assert bench.main([GAME, "--json", str(tmp_path)]) == 2  # a folder, not a file
    assert "Could not write" in capsys.readouterr().err


# ------------------------------------------------------------ criterion 2


def test_a_set_is_a_folders_report_files_or_the_files_named(tmp_path: Path) -> None:
    folder = tmp_path / "before"
    folder.mkdir()
    for seed in (2, 0, 1):
        as_file(folder / f"{seed}.json", data_of(seed))
    (folder / "notes.txt").write_text("not a report", encoding="utf-8")
    runs = read_set([folder], "before")
    assert [r.seed for r in runs] == [0, 1, 2]
    assert runs[0].last == Tally(2, 400, 4, 20000, 2)
    assert runs[0].whole == Tally(6, 600, 14, 40000, 8)
    extra = as_file(tmp_path / "x.json", data_of(5))
    assert [r.seed for r in read_set([folder, extra], "before")] == [0, 1, 2, 5]
    assert [r.seed for r in read_set([extra], "after")] == [5]


@pytest.mark.parametrize(
    "content",
    [
        "not json at all",
        json.dumps([1, 2]),
        json.dumps({"bench": "something else"} | {"seed": 1}),
        json.dumps(data_of(1) | {"thirds": []}),
        json.dumps(data_of(1) | {"ai": {"points": 1}}),
        json.dumps(data_of(1) | {"seed": "one"}),
        json.dumps(data_of(1) | {"random": {**data_of(1)["random"], "lost": -1}}),
    ],
)
def test_a_file_that_is_no_bench_report_is_said_plainly(tmp_path: Path, content: str) -> None:
    path = tmp_path / "r.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="is not a real-game bench report"):
        read_run(path)


def test_what_cannot_be_compared_is_said_plainly(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="There is no file"):
        read_set([tmp_path / "missing.json"], "before")
    with pytest.raises(ConfigurationError, match="no bench reports"):
        read_set([tmp_path], "before")
    with pytest.raises(ConfigurationError, match="no bench reports"):
        read_set([], "after")
    one = as_file(tmp_path / "a.json", data_of(4))
    two = as_file(tmp_path / "b.json", data_of(4))
    with pytest.raises(ConfigurationError, match="both seed 4 of the before build"):
        read_set([one, two], "before")
    with pytest.raises(ConfigurationError, match="different games or lengths"):
        check_alike([run_of(0)], [run_of(0, game="Racer")])
    with pytest.raises(ConfigurationError, match="different games or lengths"):
        check_alike([run_of(0), run_of(1, minutes=30.0)], [run_of(0)])
    check_alike([run_of(0)], [run_of(1)])  # like with like: nothing said
    with pytest.raises(ConfigurationError, match="one run at least"):
        compare.compare([], [run_of(0)])


def test_the_command_says_what_is_wrong_and_stops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    as_file(a / "0.json", data_of(0))
    as_file(b / "0.json", data_of(0, game="Racer"))
    assert compare.main(["--before", str(a), "--after", str(b)]) == 2
    assert "different games" in capsys.readouterr().err
    assert compare.main(["--before", str(a), "--after", str(tmp_path / "c")]) == 2
    assert "There is no file" in capsys.readouterr().err


# ------------------------------------------------------------ criterion 3


def test_each_measure_is_a_ratio_of_sums_over_the_set() -> None:
    by_name = {m.name: m for m in MEASURES}
    assert list(by_name) == [
        "points per 1000 frames, whole run",
        "points per 1000 frames, last third",
        "points a life, whole run",
        "its best move: points a life",
        "random buttons: points a life",
    ]
    assert HEADLINE is MEASURES[0]
    # Two runs whose own ratios differ: the sums win, not the mean of the ratios.
    uneven = [
        run_of(0, (100, 1, 1000, 1), early=NOTHING),
        run_of(1, (900, 3, 3000, 3), early=NOTHING),
    ]
    assert by_name["points per 1000 frames, last third"].of(uneven) == 250.0  # 1000/4000
    assert by_name["points a life, whole run"].of(uneven) == 250.0  # 1000/4, not (100+300)/2
    # The whole run adds the first two thirds (100 points, 5 lives, 10,000 frames each).
    runs = [run_of(0, (100, 1, 1000, 1)), run_of(1, (900, 3, 3000, 3))]
    assert by_name["points a life, whole run"].of(runs) == pytest.approx(1400 / 24)
    assert by_name["points per 1000 frames, whole run"].of(runs) == pytest.approx(
        1000 * 1400 / 44000
    )
    assert by_name["points per 1000 frames, last third"].of(runs) == 250.0
    assert by_name["its best move: points a life"].of(runs) == 5.0
    assert by_name["random buttons: points a life"].of(runs) == 30.0


def test_a_measure_with_nought_to_divide_by_gets_no_verdict() -> None:
    lost_none = [run_of(s, (400, 0, 20000, 0), early=NOTHING) for s in range(4)]
    lost_some = [run_of(s, (500, 4, 20000, 0), early=NOTHING) for s in range(4)]
    lives = result(compare.compare(lost_none, lost_some), "points a life, whole run")
    assert lives.before is None and lives.change is None and lives.verdict == "no verdict"
    assert lives.low is None and lives.high is None
    frames = result(compare.compare(lost_none, lost_some), HEADLINE.name)
    assert frames.verdict == "better"  # 20 to 25 points per 1000 frames on every seed
    nought = [run_of(s, (0, 4, 20000, 0), early=NOTHING) for s in range(4)]
    from_nought = result(compare.compare(nought, lost_some), HEADLINE.name)
    assert from_nought.before == 0.0 and from_nought.verdict == "no verdict"
    text = compare.text(lost_none, lost_some, compare.compare(lost_none, lost_some))
    assert "no verdict: nought to divide by" in text


# ------------------------------------------------------------ criterion 4


def test_the_draws_are_the_same_every_time_and_shared_seeds_go_together() -> None:
    before, after = spread_runs(), spread_runs(factor=1.1)
    assert paired(before, after)
    one, two = draws(before, after, 50), draws(before, after, 50)
    assert one == two
    assert draws(before, after, 50, dice=7) != one
    for b, a in one:
        assert [r.seed for r in b] == [r.seed for r in a]
        assert len(b) == len(before)
    assert len({tuple(r.seed for r in b) for b, _ in one}) > 40  # drawn, not the same each time
    assert compare.compare(before, after) == compare.compare(before, after)


def test_runs_of_other_seeds_are_drawn_each_set_alone() -> None:
    before, after = spread_runs(0), spread_runs(100)
    assert not paired(before, after)
    drawn = draws(before, after, 200)
    assert any([r.seed for r in b] != [r.seed - 100 for r in a] for b, a in drawn)
    for b, a in drawn:
        assert all(r.seed < 100 for r in b) and all(r.seed >= 100 for r in a)
    assert not paired(spread_runs()[:6], spread_runs())  # some shared is not the same seeds


def test_the_same_numbers_cannot_be_told_apart() -> None:
    same = result(compare.compare(spread_runs(), spread_runs()), HEADLINE.name)
    assert same.change == 0.0 and same.low == same.high == 0.0
    assert same.verdict == "can't tell"
    # The same numbers under other seeds: drawn alone, a range round no change.
    alone = result(compare.compare(spread_runs(0), spread_runs(100)), HEADLINE.name)
    assert alone.change == 0.0 and alone.verdict == "can't tell"
    assert alone.low is not None and alone.high is not None
    assert alone.low < -0.1 and alone.high > 0.1


def test_doubled_is_better_and_halved_is_worse() -> None:
    for first in (0, 100):  # drawn together, and alone
        up = result(compare.compare(spread_runs(), spread_runs(first, 2.0)), HEADLINE.name)
        assert up.change == pytest.approx(1.0) and up.verdict == "better"
        assert up.low is not None and up.low > 0
        down = result(compare.compare(spread_runs(), spread_runs(first, 0.5)), HEADLINE.name)
        assert down.change == pytest.approx(-0.5) and down.verdict == "worse"
        assert down.high is not None and down.high < 0


def test_a_wider_spread_widens_the_range() -> None:
    def width(runs: list[Run], other: list[Run]) -> float:
        r = result(compare.compare(runs, other), HEADLINE.name)
        assert r.low is not None and r.high is not None
        return r.high - r.low

    calm = [run_of(s, (400 + 10 * (s % 3), 4, 20000, 2)) for s in range(12)]
    calm_after = [run_of(s + 50, (400 + 10 * (s % 3), 4, 20000, 2)) for s in range(12)]
    wild = spread_runs(0)
    assert width(calm, calm_after) < width(wild, spread_runs(50))
    # More seeds of the same spread narrow it.
    lasts = [(p, lost, frames, 0) for p, lost, frames in SPREAD * 4]
    many = [run_of(s, last, early=NOTHING) for s, last in enumerate(lasts)]
    many_after = [run_of(s + 100, last, early=NOTHING) for s, last in enumerate(lasts)]
    assert width(many, many_after) < width(wild, spread_runs(50))


def test_a_small_real_change_on_few_seeds_is_not_called() -> None:
    """10% more on 12 seeds of the real spread, other seeds: within the spread."""
    r = result(compare.compare(spread_runs(0), spread_runs(100, 1.1)), HEADLINE.name)
    assert r.change == pytest.approx(0.1, abs=0.01) and r.verdict == "can't tell"


# ------------------------------------------------------------ criterion 5


def test_the_output_names_the_seeds_each_measure_and_what_the_seeds_could_tell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for folder, factor in ((a, 1.0), (b, 2.0)):
        for r in spread_runs(0, factor):
            last = (r.last.points, r.last.lost, r.last.frames, r.last.games)
            as_file(folder / f"{r.seed}.json", data_of(r.seed, last, early=NOTHING))
    assert compare.main(["--before", str(a), "--after", str(b)]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == f"{GAME}, 90 minutes of the console's clock."
    assert lines[1] == "Before: 12 runs (seeds 0 to 11). After: 12 runs (seeds 0 to 11)."
    assert "2000 draws of the runs, a seed's two runs drawn together" in lines[2]
    for m in MEASURES:
        assert sum(line.startswith(m.name) for line in lines) == 1
    head = next(line for line in lines if line.startswith(HEADLINE.name))
    assert "+100.0%" in head and head.endswith("better")
    assert "these runs could tell a change of about" in out.lower()
    assert out.strip().endswith("a smaller one is within their spread.")
    # A build against itself: the same, run for run.
    assert compare.main(["--before", str(a), "--after", str(a)]) == 0
    same = capsys.readouterr().out
    assert same.strip().endswith("The two builds played the same, run for run.")
    assert "could tell" not in same
    # The same output again: the dice are fixed.
    assert compare.main(["--before", str(a), "--after", str(b)]) == 0
    assert capsys.readouterr().out == out


def test_seeds_are_said_in_runs() -> None:
    def say(*seeds: int) -> str:
        return seed_words([run_of(s) for s in seeds])

    assert say(0, 1, 2, 3) == "seeds 0 to 3"
    assert say(5) == "seed 5"
    assert say(0, 1, 2, 7, 9, 10) == "seeds 0 to 2, 7, 9 to 10"
