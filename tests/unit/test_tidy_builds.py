"""T-1192: only the newest three saved app builds of main are kept. T-1203: and old
workflow runs are deleted, but for those of the kept builds' commits."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "packaging" / "tidy_builds.py"
WORKFLOW = ROOT / ".github" / "workflows" / "package.yml"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tidy_builds", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["tidy_builds"] = module
    spec.loader.exec_module(module)
    return module


tidy_builds = _load()


def build(
    ident: int,
    day: int,
    *,
    branch: str = "main",
    name: str = "RetroAILab-windows",
    expired: bool = False,
) -> dict[str, Any]:
    return {
        "id": ident,
        "name": name,
        "expired": expired,
        "created_at": f"2026-12-{day:02d}T10:00:00Z",
        "workflow_run": {"head_branch": branch},
    }


def test_the_newest_three_of_main_are_kept_whatever_the_order() -> None:
    builds = [build(4, 14), build(1, 11), build(6, 16), build(3, 13), build(5, 15), build(2, 12)]
    assert tidy_builds.KEEP == 3
    assert sorted(tidy_builds.to_delete(builds)) == [1, 2, 3]


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_three_or_fewer_are_all_kept(count: int) -> None:
    builds = [build(i, 10 + i) for i in range(count)]
    assert tidy_builds.to_delete(builds) == []


def test_other_branches_names_and_expired_builds_are_left_and_not_counted() -> None:
    builds = [
        build(1, 11),
        build(2, 12),
        build(3, 13),
        build(4, 14),
        build(10, 20, branch="claude/work"),
        build(11, 21, name="something-else"),
        build(12, 22, expired=True),
        build(13, 23, branch="claude/work"),
    ]
    assert tidy_builds.to_delete(builds) == [1]


def test_a_build_without_a_run_is_left() -> None:
    lone = build(9, 9)
    del lone["workflow_run"]
    assert tidy_builds.to_delete([lone, build(1, 11), build(2, 12), build(3, 13)]) == []


class FakeApi:
    """Answers the artifact list in pages of 100 and records deletes."""

    def __init__(self, builds: list[dict[str, Any]]) -> None:
        self.builds = builds
        self.deleted: list[str] = []
        self.asked: list[str] = []

    def get(self, path: str) -> dict[str, Any]:
        self.asked.append(path)
        page = int(path.rsplit("page=", 1)[1])
        part = self.builds[(page - 1) * 100 : page * 100]
        return {"total_count": len(self.builds), "artifacts": part}

    def delete(self, path: str) -> None:
        self.deleted.append(path)


def test_the_job_reads_every_page_and_deletes_by_id(capsys: pytest.CaptureFixture[str]) -> None:
    builds = [build(i, 1 + i % 28) for i in range(1, 251)]
    builds[-1]["created_at"] = "2027-01-03T10:00:00Z"
    builds[0]["created_at"] = "2027-01-02T10:00:00Z"
    builds[120]["created_at"] = "2027-01-01T10:00:00Z"
    api = FakeApi(builds)
    kept, deleted = tidy_builds.tidy(api, "o/r")
    assert (kept, deleted) == (3, 247)
    assert len(api.asked) == 3
    assert all("name=RetroAILab-windows" in p and "per_page=100" in p for p in api.asked)
    gone = {p.rsplit("/", 1)[1] for p in api.deleted}
    assert len(api.deleted) == 247
    assert gone.isdisjoint({"250", "1", "121"})
    assert all(p.startswith("/repos/o/r/actions/artifacts/") for p in api.deleted)
    assert "kept 3" in capsys.readouterr().out


def test_the_job_stops_without_a_token_or_repository(capsys: pytest.CaptureFixture[str]) -> None:
    assert tidy_builds.main(env={"GITHUB_REPOSITORY": "o/r"}) == 2
    assert tidy_builds.main(env={"GITHUB_TOKEN": "t"}) == 2
    assert "GITHUB_TOKEN" in capsys.readouterr().err


def test_the_workflow_saves_and_tidies_only_off_pull_requests() -> None:
    text = WORKFLOW.read_text()
    build_job, tidy_job = text.split("\n  tidy-builds:\n")
    upload = build_job.split("- name: Upload build", 1)[1]
    assert "if: github.event_name != 'pull_request'" in upload
    assert "pyinstaller packaging/retro_ai_lab.spec" in build_job
    assert "packaging/smoke_test.py dist/RetroAILab/RetroAILab.exe" in build_job
    assert "needs: windows-build" in tidy_job
    assert "if: github.event_name != 'pull_request'" in tidy_job
    assert "actions: write" in tidy_job
    assert "python packaging/tidy_builds.py" in tidy_job
    assert "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in tidy_job


# ------------------------------------------------------------- T-1203: the runs too


def run(ident: int, sha: str, *, status: str = "completed") -> dict[str, Any]:
    return {"id": ident, "head_sha": sha, "status": status}


def test_old_finished_runs_are_deleted_but_the_kept_builds_and_open_pulls() -> None:
    runs = [
        run(1, "kept1"),
        run(2, "kept1"),  # the CI and the Package run of a kept build's commit
        run(3, "old"),
        run(4, "old"),
        run(5, "pull"),  # the head of an open pull request
        run(6, "older"),
        run(7, "new", status="in_progress"),  # this run, or the CI beside it
        run(8, "gone", status="queued"),
    ]
    gone = tidy_builds.runs_to_delete(runs, keep_shas={"kept1"}, open_shas={"pull"})
    assert gone == [3, 4, 6]
    assert tidy_builds.runs_to_delete([], keep_shas=set(), open_shas=set()) == []


class FakeGitHub:
    """Answers artifacts, runs and open pull requests by path, in pages of 100, and
    records deletes."""

    def __init__(
        self, builds: list[dict[str, Any]], runs: list[dict[str, Any]], heads: list[str]
    ) -> None:
        self.builds, self.runs, self.heads = builds, runs, heads
        self.deleted: list[str] = []
        self.asked: list[str] = []

    def get(self, path: str) -> Any:
        self.asked.append(path)
        page = int(path.rsplit("page=", 1)[1])
        cut = slice((page - 1) * 100, page * 100)
        if "/actions/artifacts" in path:
            return {"total_count": len(self.builds), "artifacts": self.builds[cut]}
        if "/actions/runs" in path:
            return {"total_count": len(self.runs), "workflow_runs": self.runs[cut]}
        assert "/pulls?state=open" in path
        return [{"head": {"sha": sha}} for sha in self.heads[cut]]

    def delete(self, path: str) -> None:
        self.deleted.append(path)


def test_the_job_reads_every_page_of_runs_and_deletes_by_id(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs = [run(i, f"c{i % 120}") for i in range(1, 251)]
    api = FakeGitHub([], runs, ["c7"])
    kept, deleted = tidy_builds.tidy_runs(api, "o/r", {"c5"})
    # c5 and c7 each have 2 or 3 runs among 250: c5 at 5, 125, 245; c7 at 7, 127, 247.
    assert (kept, deleted) == (6, 244)
    assert sum("/actions/runs?" in p for p in api.asked) == 3
    assert all("per_page=100" in p for p in api.asked)
    assert len(api.deleted) == 244
    assert all(p.startswith("/repos/o/r/actions/runs/") for p in api.deleted)
    gone = {int(p.rsplit("/", 1)[1]) for p in api.deleted}
    assert gone.isdisjoint({5, 125, 245, 7, 127, 247})
    assert "Workflow runs: kept 6, deleted 244" in capsys.readouterr().out


def test_main_keeps_the_runs_of_the_builds_it_keeps(monkeypatch: pytest.MonkeyPatch) -> None:
    builds = []
    for i, day in enumerate((10, 11, 12, 13, 14)):
        b = build(100 + i, day)
        b["workflow_run"]["head_sha"] = f"b{day}"
        builds.append(b)
    runs = [run(i, f"b{10 + i % 5}") for i in range(20)]
    api = FakeGitHub(builds, runs, [])
    monkeypatch.setattr(tidy_builds, "GitHub", lambda token: api)
    assert tidy_builds.main(env={"GITHUB_TOKEN": "t", "GITHUB_REPOSITORY": "o/r"}) == 0
    builds_gone = [p for p in api.deleted if "/artifacts/" in p]
    runs_gone = {int(p.rsplit("/", 1)[1]) for p in api.deleted if "/runs/" in p}
    assert sorted(builds_gone) == [
        "/repos/o/r/actions/artifacts/100",
        "/repos/o/r/actions/artifacts/101",
    ]
    # The runs of b12, b13 and b14 are kept; those of b10 and b11 go.
    assert runs_gone == {i for i in range(20) if i % 5 in (0, 1)}
