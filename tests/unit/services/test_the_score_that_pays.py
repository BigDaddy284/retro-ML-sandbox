"""T-1247: the reward service says which value's every rise pays: what lessons go by."""

from __future__ import annotations

from dataclasses import replace

from retro_ai_lab.rewards import RewardProfile
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID, score_rises_behaviour
from retro_ai_lab.services import DiscoveryService, RewardService
from retro_ai_lab.understanding import Evidence, VariableKind
from retro_ai_lab.understanding.knowledge import Variable
from tests.unit.services import test_rewards as base

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards


def a_score(discovery: DiscoveryService) -> Variable:
    discovery._connection.connect("fake", seed=3)
    k = discovery.knowledge
    assert k is not None
    sure = [Evidence("test", "", 6.0)]
    return k.propose("ram", 0x21, kind=VariableKind.SCORE, name="Points", evidence=sure)


def profile_of(rewards: RewardService) -> RewardProfile:
    assert rewards.profile is not None
    return rewards.profile


def test_the_value_the_row_pays_for(rewards: RewardService, discovery: DiscoveryService) -> None:
    score = a_score(discovery)
    assert rewards.paid_score() is None  # the guess alone pays nothing yet
    profile_of(rewards).add(score_rises_behaviour(score, "Points"))
    assert rewards.paid_score() == score


def test_not_while_the_row_is_off_or_pays_nothing(
    rewards: RewardService, discovery: DiscoveryService
) -> None:
    score = a_score(discovery)
    profile = profile_of(rewards)
    row = score_rises_behaviour(score, "Points")
    for changed in ({"enabled": False}, {"value": 0.0}, {"value": -1.0}):
        profile.add(replace(row, **changed))
        assert rewards.paid_score() is None
        profile.remove(SCORE_RISES_ID)
    profile.add(row)
    assert rewards.paid_score() == score
    profile.remove(SCORE_RISES_ID)
    assert rewards.paid_score() is None


def test_not_for_a_value_that_is_gone(rewards: RewardService, discovery: DiscoveryService) -> None:
    score = a_score(discovery)
    profile_of(rewards).add(score_rises_behaviour(replace(score, id="gone"), "Points"))
    assert rewards.paid_score() is None


def test_not_without_a_game(rewards: RewardService, discovery: DiscoveryService) -> None:
    score = a_score(discovery)
    profile_of(rewards).add(score_rises_behaviour(score, "Points"))
    assert rewards.paid_score() == score
    discovery._connection.disconnect()
    assert rewards.paid_score() is None
