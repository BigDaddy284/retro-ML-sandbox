"""The brain: everything the AI has learned about one game, ready to save.

A brain is the learner (whatever it has learned, its settings, exploration
rate and random state) plus the story of its goes, so that the next session carries on where
this one stopped (DESIGN.md Phase 5 "training history").
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.demonstrations import Demonstrations
from retro_ai_lab.learning.learner import Learner, learner_from_dict
from retro_ai_lab.learning.policy import Policy
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.training.records import EpisodeRecord

SCHEMA_VERSION = 1

log = logging.getLogger(__name__)


def saved_pupil(data: dict[str, Any], space: ActionSpace) -> Pupil | None:
    """What a saved brain learned from lessons (T-1247), to choose among ``space``. None
    where there is nothing, or nothing that can be used: the rest of the brain is as
    good without it."""
    lessons = data.get("lessons")
    if lessons is None:
        return None
    try:
        return Pupil.from_dict(lessons, space=space)
    except ConfigurationError as exc:
        log.warning(
            "Couldn't use what the saved AI learned from lessons, so it is left out: %s", exc
        )
        return None


def saved_network(data: dict[str, Any], space: ActionSpace) -> Policy | None:
    """What a saved brain learned from practice (T-1264), to choose among ``space``. None
    where there is nothing, or nothing that can be used, as for lessons."""
    network = data.get("network")
    if network is None:
        return None
    try:
        policy = Policy.from_dict(network)
        if policy.moves != len(space):
            raise ConfigurationError(f"it has {policy.moves} moves and the AI {len(space)}.")
        return policy
    except ConfigurationError as exc:
        log.warning(
            "Couldn't use what the saved AI learned from practice, so it is left out: %s", exc
        )
        return None


@dataclass(frozen=True, slots=True)
class Brain:
    game_id: str
    agent: Learner
    goes: tuple[EpisodeRecord, ...] = ()
    episodes: int = 0  # all goes ever, even those no longer in ``goes``
    total_steps: int = 0
    demonstrations: Demonstrations | None = None  # the child's moves, if any were shown
    # The go settings a person chose for this game (T-873); None means the app's default.
    go_length: int | None = None  # steps a go lasts at most
    give_up_after: int | None = None  # steps with nothing changing before a go gives up
    closer: tuple[tuple[str, int], ...] = ()  # sights read in fine steps (T-981)
    until_over: bool = False  # a go lasts until the game is over, not for a set time (T-1044)
    pupil: Pupil | None = None  # what it learned from lessons (T-1247)
    network: Policy | None = None  # what it learned from practice (T-1264)

    def __post_init__(self) -> None:
        if not self.game_id or not isinstance(self.game_id, str):
            raise ConfigurationError("A brain needs a game id.")
        if self.episodes < len(self.goes) or self.total_steps < 0:
            raise ConfigurationError("A brain's counts can't be smaller than its goes.")
        for name in ("go_length", "give_up_after"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ConfigurationError(f"A brain's {name} must be a whole number of steps.")
        if not isinstance(self.until_over, bool):
            raise ConfigurationError("A brain's until_over must be true or false.")

    @property
    def algorithm(self) -> str:
        return self.agent.algorithm

    def to_dict(self) -> dict[str, Any]:
        data = {
            "schema": SCHEMA_VERSION,
            "game_id": self.game_id,
            "agent": self.agent.to_dict(),
            "goes": [g.to_dict() for g in self.goes],
            "episodes": self.episodes,
            "total_steps": self.total_steps,
        }
        if self.demonstrations is not None:
            data["demonstrations"] = self.demonstrations.to_dict()
        if self.go_length is not None:
            data["go_length"] = self.go_length
        if self.give_up_after is not None:
            data["give_up_after"] = self.give_up_after
        if self.closer:
            data["closer"] = [[vid, b] for vid, b in self.closer]
        if self.until_over:
            data["until_over"] = True
        if self.pupil is not None and self.pupil.lessons:
            data["lessons"] = self.pupil.to_dict()
        if self.network is not None and self.network.steps:
            data["network"] = self.network.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, space: ActionSpace | None = None) -> Brain:
        """Rebuild a brain; ``space`` (the connected game's controls) must match."""
        try:
            schema = int(data.get("schema", SCHEMA_VERSION))
            if schema > SCHEMA_VERSION:
                raise ConfigurationError(f"This brain is from a newer version (schema {schema}).")
            agent = learner_from_dict(data["agent"], space=space)
            goes = tuple(EpisodeRecord.from_dict(g) for g in data.get("goes", []))
            demos = data.get("demonstrations")
            return cls(
                str(data["game_id"]),
                agent,
                goes,
                int(data.get("episodes", len(goes))),
                int(data.get("total_steps", 0)),
                Demonstrations.from_dict(demos) if demos is not None else None,
                _steps_or_none(data.get("go_length")),
                _steps_or_none(data.get("give_up_after")),
                tuple((str(vid), int(b)) for vid, b in data.get("closer", [])),
                data.get("until_over", False),
                saved_pupil(data, agent.space),
                saved_network(data, agent.space),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Bad brain data: {exc}") from exc


def _steps_or_none(value: Any) -> int | None:
    return None if value is None else int(value)


__all__ = ["SCHEMA_VERSION", "Brain", "saved_network", "saved_pupil"]
