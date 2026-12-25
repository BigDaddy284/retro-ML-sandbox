"""Every rise of the score, where the AI has no ground to go by (T-1089).

The suggested "<score> jumps up" row pays only a jump of at least three times
the score's usual rise (:class:`~retro_ai_lab.understanding.events.EventDetector`),
so an ordinary rise pays nothing. In a game the AI gets further in, that is as
meant: the ground it covers and its progress pay, and a coin is not worth a
detour. Where it covers no ground at all, as in a game played on one screen
(Boss's Smash T.V., 1 Dec: every enemy shot adds the usual amount), the score
is the game's own measure of doing well, and the AI was paid for 2 or 3 rises
a go out of all it made. So after a whole go with no ground covered since the
game was connected, where the AI's best score guess rises in separate jumps
(:func:`in_jumps`), this row is added: every rise of that guess pays, past
the best the go has reached. Like the ground row, it is added once, unless a
person removed it, and is theirs to change. Ground walked on a screen that never
scrolls does not hold it back (T-1144): there the one screen is the whole game.
Nor does any ground where the AI's buttons are known to fire shots (T-1226): what is
shot is what the game pays for, and a shooter's background scrolls by itself, which
reads as new ground go after go.
"""

from __future__ import annotations

from dataclasses import replace

from retro_ai_lab.observation.digits import IN_A_ROW_ONE_IN
from retro_ai_lab.rewards.model import Behaviour, Category, RewardProfile, Trigger
from retro_ai_lab.understanding.events import EventKind
from retro_ai_lab.understanding.knowledge import Variable

# Not named after an event kind, so the suggestions made from memory leave the row alone.
SCORE_RISES_ID = "score:rises"
SCORE_RISES_POINTS = 5.0  # as much as a jump: each rise is the game saying "well done"
# Risen this often at least, fewer than one rise in RISES_IN_A_ROW came straight after another.
RISES_SEEN = 10
RISES_IN_A_ROW = IN_A_ROW_ONE_IN  # as the digit finder asks (T-1156: it was 2)
# A score falls in play fewer than once in FALLS_ONE_IN rises (T-1157): a real one falls
# only when a new game starts, which ends a go.
FALLS_ONE_IN = 10
# Points come in round sums (T-1130): at most one rise in ODD_ONE_IN of a score is no
# multiple of ten (T-1159).
ODD_ONE_IN = 10
SCORE_RISES_NOTE = (
    "Each time the score goes up, past the best this go. Added because the AI found no "
    "ground to cover in this game, so the score is how it can tell it is doing well."
)

SCORE_FIRES_NOTE = (
    "Each time the score goes up, past the best this go. Added because the AI's buttons "
    "fire shots in this game, so the score is how it can tell that a shot was a good one."
)


def in_jumps(rises: int, in_a_row: int) -> bool:
    """Does a score that rose ``rises`` times, ``in_a_row`` of them straight after a
    rise in the snapshot before, rise in separate jumps? One that rises step after
    step counts the time or the way gone (the practice racer's score counts each
    unit driven), which progress and ground pay for; one that rises in separate
    jumps marks something the player did."""
    return rises >= RISES_SEEN and in_a_row * RISES_IN_A_ROW < rises


def seldom_falls(rises: int, falls: int) -> bool:
    """Does a score that rose ``rises`` times in play and fell ``falls`` times fall
    seldom enough to be one (T-1157)? On Boss's PC the real scores never fell within
    a go; the counters taken for them (a count of enemies, a timer, a countdown, an
    animation byte) fell again and again. Never falling is always enough."""
    return falls * FALLS_ONE_IN <= rises


def round_sums(rises: int, odd: int) -> bool:
    """Does a score that rose ``rises`` times, ``odd`` of them by a sum that is no
    multiple of ten, rise in round sums (T-1159)? On Boss's PC every real score did,
    every time; the timers and counts taken for scores rose by ones, twos, fives and
    eights, and hardly one rise in a hundred of theirs was round."""
    return odd * ODD_ONE_IN <= rises


def score_rises_behaviour(score: Variable, name: str, note: str = SCORE_RISES_NOTE) -> Behaviour:
    return Behaviour(
        SCORE_RISES_ID,
        f"{name} goes up",
        Category.COLLECTION,
        Trigger(EventKind.UP, score.id),
        suggested=SCORE_RISES_POINTS,
        value=SCORE_RISES_POINTS,
        notes=note,
    )


def ensure_score_rises_row(
    profile: RewardProfile, score: Variable, name: str, note: str = SCORE_RISES_NOTE
) -> bool:
    """Add the row for ``score``, or point the row at it where the AI's best score
    guess has changed, keeping its points, its switch and its note. Nothing where a person
    removed it (``profile.dismissed``). Says whether the profile changed."""
    if SCORE_RISES_ID in profile.dismissed:
        return False
    had = profile.find(SCORE_RISES_ID)
    if had is None:
        profile.add(score_rises_behaviour(score, name, note))
        profile.reset_to_suggested(SCORE_RISES_ID)  # the profile's personality weighs it
        return True
    if had.trigger.variable_id == score.id:
        return False
    profile.remove(SCORE_RISES_ID)
    profile.add(
        replace(
            had,
            name=f"{name} goes up",
            trigger=Trigger(EventKind.UP, score.id),
        )
    )
    return True


__all__ = [
    "FALLS_ONE_IN",
    "ODD_ONE_IN",
    "RISES_IN_A_ROW",
    "RISES_SEEN",
    "SCORE_FIRES_NOTE",
    "SCORE_RISES_ID",
    "SCORE_RISES_NOTE",
    "SCORE_RISES_POINTS",
    "ensure_score_rises_row",
    "in_jumps",
    "round_sums",
    "score_rises_behaviour",
    "seldom_falls",
]
