"""Keep only the newest saved app builds of main on GitHub (T-1192), and the
workflow runs of their commits (T-1203).

Run by the Package workflow after each build of main. A build is saved only
after its launch test passed, so every one kept is a working build. Builds of
other names or branches, and builds already expired, are left alone.

Then every finished workflow run is deleted but those of the kept builds'
commits and of open pull requests' heads. A run not finished (this one, and the
tests of the same commit) is left alone.

Needs GITHUB_TOKEN (with actions: write) and GITHUB_REPOSITORY ("owner/name").
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol

NAME = "RetroAILab-windows"
BRANCH = "main"
KEEP = 3
PAGE = 100
API = "https://api.github.com"


class Api(Protocol):
    def get(self, path: str) -> Any: ...

    def delete(self, path: str) -> None: ...


def _counted(artifact: Mapping[str, Any], name: str, branch: str) -> bool:
    run = artifact.get("workflow_run") or {}
    return (
        artifact.get("name") == name
        and not artifact.get("expired", False)
        and run.get("head_branch") == branch
    )


def to_delete(
    artifacts: list[dict[str, Any]],
    *,
    name: str = NAME,
    branch: str = BRANCH,
    keep: int = KEEP,
) -> list[int]:
    """The ids of the builds to delete: all of ``branch`` named ``name`` but the newest ``keep``."""
    ours = [a for a in artifacts if _counted(a, name, branch)]
    ours.sort(key=lambda a: str(a["created_at"]), reverse=True)
    return [int(a["id"]) for a in ours[keep:]]


def kept_shas(artifacts: list[dict[str, Any]], *, keep: int = KEEP) -> set[str]:
    """The commits of the builds that are kept."""
    ours = [a for a in artifacts if _counted(a, NAME, BRANCH)]
    ours.sort(key=lambda a: str(a["created_at"]), reverse=True)
    shas = ((a.get("workflow_run") or {}).get("head_sha") for a in ours[:keep])
    return {sha for sha in shas if sha}


def runs_to_delete(
    runs: list[dict[str, Any]], *, keep_shas: set[str], open_shas: set[str]
) -> list[int]:
    """The ids of the finished runs whose commit is neither a kept build's nor the
    head of an open pull request."""
    spared = keep_shas | open_shas
    return [
        int(r["id"])
        for r in runs
        if r.get("status") == "completed" and r.get("head_sha") not in spared
    ]


def list_runs(api: Api, repo: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    page = 1
    while True:
        answer = api.get(f"/repos/{repo}/actions/runs?per_page={PAGE}&page={page}")
        part = list(answer.get("workflow_runs", []))
        found.extend(part)
        if len(part) < PAGE:
            return found
        page += 1


def list_open_heads(api: Api, repo: str) -> set[str]:
    heads: set[str] = set()
    page = 1
    while True:
        part = list(api.get(f"/repos/{repo}/pulls?state=open&per_page={PAGE}&page={page}"))
        heads.update(str(p["head"]["sha"]) for p in part)
        if len(part) < PAGE:
            return heads
        page += 1


def tidy_runs(api: Api, repo: str, keep_shas: set[str]) -> tuple[int, int]:
    """Delete the old finished runs; returns how many runs were kept and deleted."""
    runs = list_runs(api, repo)
    gone = runs_to_delete(runs, keep_shas=keep_shas, open_shas=list_open_heads(api, repo))
    for ident in gone:
        api.delete(f"/repos/{repo}/actions/runs/{ident}")
    kept = len(runs) - len(gone)
    print(f"Workflow runs: kept {kept}, deleted {len(gone)}")
    return kept, len(gone)


def list_artifacts(api: Api, repo: str, name: str = NAME) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    page = 1
    while True:
        answer = api.get(f"/repos/{repo}/actions/artifacts?name={name}&per_page={PAGE}&page={page}")
        part = list(answer.get("artifacts", []))
        found.extend(part)
        if len(part) < PAGE:
            return found
        page += 1


def tidy(api: Api, repo: str, *, keep: int = KEEP) -> tuple[int, int]:
    """Delete the older builds; returns how many of main were kept and how many deleted."""
    artifacts = list_artifacts(api, repo)
    gone = to_delete(artifacts, keep=keep)
    for ident in gone:
        api.delete(f"/repos/{repo}/actions/artifacts/{ident}")
    ours = sum(1 for a in artifacts if _counted(a, NAME, BRANCH))
    kept = ours - len(gone)
    print(f"{NAME} builds of {BRANCH}: kept {kept}, deleted {len(gone)}")
    return kept, len(gone)


class GitHub:
    def __init__(self, token: str) -> None:
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _send(self, method: str, path: str) -> bytes:
        request = urllib.request.Request(API + path, method=method, headers=self._headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            body: bytes = response.read()
            return body

    def get(self, path: str) -> Any:
        return json.loads(self._send("GET", path))

    def delete(self, path: str) -> None:
        self._send("DELETE", path)


def main(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    token = env.get("GITHUB_TOKEN")
    repo = env.get("GITHUB_REPOSITORY")
    if not token or not repo:
        print("tidy_builds needs GITHUB_TOKEN and GITHUB_REPOSITORY", file=sys.stderr)
        return 2
    api = GitHub(token)
    tidy(api, repo)
    tidy_runs(api, repo, kept_shas(list_artifacts(api, repo)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
