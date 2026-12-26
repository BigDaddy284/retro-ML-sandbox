"""A try from a saved moment, off the record (T-1001).

To find a way past a place it died the AI plays small changes of what it did
(:mod:`retro_ai_lab.training.ways`) from a save taken a moment before. A try is
only a try: :func:`play` talks to the emulator and to nothing else, so nothing
is learned from it, no reward is counted and the statistics of the game's
memory do not see a death that never counted.

Whether a try got past is told from two things the app already has: the values
it reads as lives or health (one going down ends the try), and the new ground
the watch of the screen counts (:meth:`ScreenWatch.trial`, T-1000). Alive is
not enough, since standing still stays alive; alive and somewhere the go had
not been is.

Since T-1062 that is somewhere the life had not been
(:meth:`ScreenWatch.take_life_ground`). Until the game first puts the player back
the two are the same ground. After it has, the go has been beyond everything
within reach of a place's door, and no try there could ever have got past.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, StepResult
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.training.vision import DEFAULT_LOOK_EVERY, ScreenWatch
from retro_ai_lab.understanding.knowledge import Variable, decode

PAST = 2  # steps of ground new to the life, of the player's own size: getting past


@dataclass(frozen=True, slots=True)
class Outcome:
    """What a try came to."""

    steps: int  # steps played: all of them, or up to the one a value went down in
    lost: bool  # a life or health value went down
    # Steps the watch counted that the life it is on had not covered (T-1062; the
    # go's new ground until the game first puts the player back). 0 without a watch.
    ground: int
    # The screen after the last move, where it was asked for and every move was played
    # (T-1018). Not part of what a try came to: two tries are compared without it.
    screen: bytes | None = field(default=None, compare=False)
    # Where the watch last had the AI in the level (:attr:`ScreenWatch.spot`, T-1018);
    # None without a watch. Not part of what a try came to either.
    spot: tuple[int, int] | None = field(default=None, compare=False)
    # Steps the score rose in past the best of the try, where it was told which value
    # that is (T-1244). Not part of what a try came to for a search either.
    rises: int = field(default=0, compare=False)

    @property
    def past(self) -> bool:
        """Alive, and somewhere the life it is on had not been."""
        return not self.lost and self.ground >= PAST


def _at_least_one(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigurationError(f"{what} must be a whole number, 1 or more.")
    return value


def play(
    connection: ConnectionService,
    slot: str,
    moves: Sequence[int],
    space: ActionSpace,
    *,
    frames_per_step: int,
    lives: Sequence[Variable],
    watch: ScreenWatch | None = None,
    look_every: int = DEFAULT_LOOK_EVERY,
    end: bool = False,
    score: Variable | None = None,
) -> Outcome:
    """Load the save in ``slot`` and play ``moves``, one step of ``frames_per_step``
    frames each, until they are done or one of the ``lives`` values goes down.

    ``watch`` (a :meth:`ScreenWatch.trial`) is shown a screenshot every
    ``look_every`` steps, on the steps a go would look, and its count of ground new
    to the life is the outcome's, with the spot it last had the AI at. With ``end``
    the screen after the last move is the outcome's ``screen`` (T-1018): what a try
    without a watch can be told apart by. With ``score`` the steps that value rose in
    are the outcome's ``rises`` (T-1244). The pad is let go at the end. The game is
    left where the try ended: putting it back is the caller's. An emulator error
    comes out as it is.
    """
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("A try needs the name of the save to start from.")
    if not moves:
        raise ConfigurationError("A try needs at least one move.")
    _at_least_one(frames_per_step, "frames_per_step")
    _at_least_one(look_every, "look_every")
    if watch is not None and not isinstance(watch, ScreenWatch):
        raise ConfigurationError("watch must be a ScreenWatch.")
    if any(not isinstance(v, Variable) for v in lives):
        raise ConfigurationError("lives must be variables the AI reads.")
    if score is not None and not isinstance(score, Variable):
        raise ConfigurationError("score must be a variable the AI reads.")
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    held = []
    # Pressed again and again where the game wants it so (T-1110); refuses a move
    # these controls don't have.
    for names in space.presses(moves):
        unknown = sorted(names - known.keys())
        if unknown:
            raise ConfigurationError(f"Unknown buttons for this game: {unknown}.")
        held.append(tuple(known[n] for n in sorted(names)))
    told = (*lives, *(() if score is None else (score,)))  # the score last
    reads = tuple((v.region, v.offset, v.width) for v in told)

    def values(raw: Sequence[bytes]) -> list[int]:
        return [decode(data, v.encoding) for data, v in zip(raw, told, strict=True)]

    def step(pressed: tuple[Button, ...], look: bool) -> StepResult:
        return connection.call(
            lambda a: a.step(frames_per_step, pressed=pressed, reads=reads, screenshot=look)
        )

    steps, lost, rises, best = 0, False, 0, 0
    screen: bytes | None = None
    try:
        connection.call(lambda a: a.load_state(slot))
        was = values(connection.call(lambda a: a.read_many(reads))) if reads else []
        if score is not None:
            best = was.pop()
        for pressed in held:
            looks = watch is not None and steps % look_every == 0
            last = end and steps == len(held) - 1
            result = step(pressed, looks or last)
            steps += 1
            if watch is not None and looks and result.frame is not None:
                watch.look(result.frame)
            if last and result.frame is not None:
                screen = result.frame.pixels
            now = values(result.reads) if reads else []
            if score is not None:
                points = now.pop()
                rises += points > best
                best = max(best, points)
            if any(n < w for n, w in zip(now, was, strict=True)):
                lost = True
                screen = None
                break
            was = now
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))
    if watch is None:
        return Outcome(steps, lost, 0, screen, rises=rises)
    return Outcome(steps, lost, watch.take_life_ground(), screen, watch.spot, rises)


__all__ = ["PAST", "Outcome", "play"]
