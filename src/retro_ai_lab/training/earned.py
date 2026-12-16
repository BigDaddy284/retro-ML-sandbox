"""Whether a value went up whatever was pressed (T-1034).

Some of what the AI reads as progress is no doing of the player's. The high byte
of a game's clock goes up every so many frames, and looks like a counter of
rounds; paid as progress, it pays best for standing still and staying alive. Its
own statistics do not tell it from a checkpoint. What it rises on does.

:func:`rose_anyway` asks the game. It plays what the AI did up to a rise again
from a save taken before it, and then, from the same save and for as many steps,
every other move of the controls held instead. Where the value ends as high with
every one of them, nothing pressed in those steps had a part in the rise. Where
one of them leaves it lower, the rise was earned, and that is known at once. No
game, no value and no button is named here, and a play is a try like any other
(:mod:`retro_ai_lab.training.trial`): off the record.

Another move can also get the player killed, or a level restarted, and a clock
with it: then a rise that was no doing of the player's looks earned. So one
answer is one piece of evidence, and what follows from several is the caller's.

:func:`fell_anyway` asks the same of a life count (T-1107). Standing still is a fine
way to lose a life, so a fall while nothing is pressed tells nothing; but a clock
the AI takes for lives (Batman's, on Boss's PC, one every 24 steps) falls at the
same steps whatever is played, and a life count does not. From a save, each move
of the controls is held in turn for as many steps, and the steps the value falls
at are compared. The same steps every time, at least ``FALLS`` of them, and it fell
whatever was played; other steps, or fewer falls, with any one move, and the falls
were the play's. Twice, because a game already taking a life when the moment was
saved takes it at the same step whatever is held: the life after it is the
player's again. Where every play ends on the same screen the game was not
listening, and that tells nothing.

:func:`control_at_fall` asks whether the player could still play just before a value
fell (T-1116). When a life is lost the game takes the controls away for a moment (the
player falls, explodes, the screen fades) and gives them back when the next life
starts; a clock, ammunition or an enemy's energy falls while the player still plays.
From a save before the fall the AI's own moves are played again to ``CONTROL_BEFORE``
steps before it, and the game is asked there the wake-up's own question: do the
buttons change anything from here? Then on to the fall, and from there, holding
nothing, the same question at each of ``CONTROL_AFTER`` steps after it, until the
buttons work again. A game that takes the life sooner than ``CONTROL_BEFORE`` steps
after the fatal touch was still listening when asked: so where the buttons did
change something there, the question is asked again at the fall (T-1172), and only
where they change something there too did the player play through it. (A real
game's own count read "played on" at every fall and was dropped for it.) The
question holds the buttons for some frames: a pause over within those is not seen.

:func:`still_screen` asks what a screen is on which nothing the AI sees has changed
for a while (T-1164). That used to mean a dead screen: the wake button was pressed,
or the go ended stuck. But an AI that believes little sees little change while the
game plays on, and the wake button of most games is the one that pauses them. So the
game is asked the wake-up's question where it stands: do the buttons change anything?
Where they do and there is a wake press to make, the press is tried, the game let
run, and the question asked again: a press after which the buttons no longer matter
takes the controls away. Where they do not, the game is let run with nothing held
and asked again: a game that takes its time over a lost life, or shows a banner,
listens again by itself, and a dead screen never does. The game is put back where it
was.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, StepResult
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.understanding.knowledge import Variable, decode
from retro_ai_lab.understanding.wakeup import inputs_matter, probe_inputs


@dataclass(frozen=True, slots=True)
class Rise:
    """What the game said of a rise."""

    anyway: bool  # the value ended as high whatever was held: nothing pressed earned it
    plays: int  # plays it took to find out


class _TimeUpError(Exception):
    """The time it may take has passed."""


def ends(
    connection: ConnectionService,
    slot: str,
    moves: Sequence[int],
    space: ActionSpace,
    *,
    frames_per_step: int,
    value: Variable,
) -> tuple[int, int]:
    """Load the save in ``slot`` and play ``moves``, one step of ``frames_per_step``
    frames each: what ``value`` read at the save, and after the last move.

    The pad is let go at the end. The game is left where the moves ended: putting it
    back is the caller's, and so is an emulator error.
    """
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    held = []
    # Pressed again and again where the game wants it so (T-1110); refuses a move
    # these controls don't have.
    for names in space.presses(moves):
        unknown = sorted(names - known.keys())
        if unknown:
            raise ConfigurationError(f"Unknown buttons for this game: {unknown}.")
        held.append(tuple(known[n] for n in sorted(names)))
    reads = ((value.region, value.offset, value.width),)

    def step(pressed: tuple[Button, ...]) -> StepResult:
        return connection.call(lambda a: a.step(frames_per_step, pressed=pressed, reads=reads))

    try:
        connection.call(lambda a: a.load_state(slot))
        began = decode(connection.call(lambda a: a.read_many(reads))[0], value.encoding)
        ended = began
        for pressed in held:
            ended = decode(step(pressed).reads[0], value.encoding)
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))
    return began, ended


def rose_anyway(
    connection: ConnectionService,
    slot: str,
    trace: Sequence[int],
    space: ActionSpace,
    *,
    frames_per_step: int,
    value: Variable,
    seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Rise | None:
    """Whether ``value`` went up over ``trace``, played from the save in ``slot``,
    whatever was pressed.

    ``trace`` is what the AI did from the save to the step the value rose at. None
    where, played again, it leaves the value no higher than the save has it (then
    there is no rise to ask about). Otherwise every other move of the controls is
    held from the save for as many steps, those a button away from the first move
    made first: ``Rise(False, plays)`` at the first that leaves the value lower
    than the trace left it, ``Rise(True, plays)`` where none does.

    With ``seconds``, no play is started once that long has passed on ``clock``; a
    play in flight is finished, and the answer is None. The game is left wherever
    the last play ended.
    """
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("Asking about a rise needs the name of the save to start from.")
    if not trace:
        raise ConfigurationError("There is nothing it did to play again.")
    if not isinstance(value, Variable):
        raise ConfigurationError("value must be a value of the game's memory the AI reads.")
    if isinstance(frames_per_step, bool) or not isinstance(frames_per_step, int):
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if frames_per_step < 1:
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if seconds is not None and (
        isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not seconds > 0
    ):
        raise ConfigurationError("The time asking about a rise may take must be above 0.")
    if not callable(clock):
        raise ConfigurationError("clock must give the time when called.")
    for move in trace:
        space[move]  # refuses a move the controls don't have, before anything is played
    length = len(trace)
    began = clock()
    plays = 0

    def end_of(moves: Sequence[int]) -> tuple[int, int]:
        nonlocal plays
        if seconds is not None and clock() - began >= seconds:
            raise _TimeUpError
        plays += 1
        return ends(connection, slot, moves, space, frames_per_step=frames_per_step, value=value)

    try:
        before, top = end_of(trace)
        if top <= before:
            return None
        made = trace[0]
        near = space.near(made)
        others = (*near, *(m for m in range(len(space)) if m != made and m not in near))
        for other in others:
            if end_of([other] * length)[1] < top:
                return Rise(False, plays)
        return Rise(True, plays)
    except _TimeUpError:
        return None


FALLS = 2  # falls a play must show, at the same steps in every play, to be no play's


@dataclass(frozen=True, slots=True)
class Fall:
    """What the game said of a value's falls (T-1107)."""

    anyway: bool  # it fell at the same steps whatever was held: no play's doing
    plays: int  # plays it took to find out


def falls(
    connection: ConnectionService,
    slot: str,
    moves: Sequence[int],
    space: ActionSpace,
    *,
    frames_per_step: int,
    value: Variable,
) -> tuple[tuple[int, ...], bytes | None]:
    """Load the save in ``slot`` and play ``moves``, one step of ``frames_per_step``
    frames each: the steps, counted from 1, after which ``value`` read lower than it
    did the step before, and the screen after the last move (None where the
    emulator gives none).

    The pad is let go at the end. The game is left where the moves ended: putting it
    back is the caller's, and so is an emulator error.
    """
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    held = []
    # Pressed again and again where the game wants it so (T-1110); refuses a move
    # these controls don't have.
    for names in space.presses(moves):
        unknown = sorted(names - known.keys())
        if unknown:
            raise ConfigurationError(f"Unknown buttons for this game: {unknown}.")
        held.append(tuple(known[n] for n in sorted(names)))
    reads = ((value.region, value.offset, value.width),)
    last = len(held)

    def step(pressed: tuple[Button, ...], look: bool) -> StepResult:
        return connection.call(
            lambda a: a.step(frames_per_step, pressed=pressed, reads=reads, screenshot=look)
        )

    fell: list[int] = []
    screen: bytes | None = None
    try:
        connection.call(lambda a: a.load_state(slot))
        was = decode(connection.call(lambda a: a.read_many(reads))[0], value.encoding)
        for at, pressed in enumerate(held, start=1):
            result = step(pressed, at == last)
            now = decode(result.reads[0], value.encoding)
            if now < was:
                fell.append(at)
            was = now
            if at == last and result.frame is not None:
                screen = result.frame.pixels
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))
    return tuple(fell), screen


def fell_anyway(
    connection: ConnectionService,
    slot: str,
    length: int,
    space: ActionSpace,
    *,
    frames_per_step: int,
    value: Variable,
    seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Fall | None:
    """Whether ``value`` falls at the same steps whatever is played, from the save in
    ``slot``, over ``length`` steps.

    Each move of the controls is held from the save for ``length`` steps, in turn.
    ``Fall(False, plays)`` at the first play that makes it fall fewer than
    ``FALLS`` times, or at other steps than the first play did; ``Fall(True,
    plays)`` where every play makes it fall at the same steps. None where every
    play ends on the same screen (the game was not listening, and nothing is
    told), or where the time was up.

    With ``seconds``, no play is started once that long has passed on ``clock``; a
    play in flight is finished. The game is left wherever the last play ended.
    """
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("Asking about a fall needs the name of the save to start from.")
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ConfigurationError("length must be a whole number, 1 or more.")
    if not isinstance(value, Variable):
        raise ConfigurationError("value must be a value of the game's memory the AI reads.")
    if isinstance(frames_per_step, bool) or not isinstance(frames_per_step, int):
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if frames_per_step < 1:
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if seconds is not None and (
        isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not seconds > 0
    ):
        raise ConfigurationError("The time asking about a fall may take must be above 0.")
    if not callable(clock):
        raise ConfigurationError("clock must give the time when called.")
    began = clock()
    first: tuple[int, ...] | None = None
    screens: set[bytes | None] = set()
    for plays, move in enumerate(range(len(space)), start=1):
        if seconds is not None and clock() - began >= seconds:
            return None
        fell, screen = falls(
            connection,
            slot,
            [move] * length,
            space,
            frames_per_step=frames_per_step,
            value=value,
        )
        screens.add(screen)
        if first is None:
            first = fell
        if len(fell) < FALLS or fell != first:
            return Fall(False, plays)
    if len(screens) == 1 and None not in screens:
        return None  # every play ended on the same screen: the game was not listening
    return Fall(True, len(space))


CONTROL_BEFORE = 8  # steps before a fall at which the game is asked
CONTROL_AFTER = (8, 16, 32, 64, 128, 192)  # steps after it, until the buttons work again
PLAYING = "playing"  # the buttons worked just before the fall
DIED = "died"  # they did not, and came back after it: a life lost
GAME_OVER_ANSWER = "game over"  # they did not, and did not come back


@dataclass(frozen=True, slots=True)
class Control:
    """What the game said of the controls about a fall (T-1116)."""

    before: bool  # the buttons changed something ``CONTROL_BEFORE`` steps before it
    back_after: int | None  # where they did not: the steps after it they worked again

    @property
    def answer(self) -> str:
        if self.before:
            return PLAYING
        return GAME_OVER_ANSWER if self.back_after is None else DIED


def control_at_fall(
    connection: ConnectionService,
    slot: str,
    moves: Sequence[int],
    space: ActionSpace,
    *,
    frames_per_step: int,
    buttons: Sequence[str],
    seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Control | None:
    """Whether the player could still play just before a value fell (T-1116).

    ``moves`` are the moves played from the save in ``slot`` up to and with the step
    the value fell on. They are played again but the last ``CONTROL_BEFORE``, and
    the game is asked there whether holding ``buttons`` changes anything
    (:func:`retro_ai_lab.understanding.wakeup.inputs_matter`, which leaves the game
    where it was). The rest of the moves are played. Where it did, the same is
    asked at the fall (T-1172: a life may go at the touch): it does there too where
    the player played through the fall. Where it did not, before or at the fall,
    the game is asked again, holding nothing, at each of ``CONTROL_AFTER`` steps
    after the fall, until it does.

    None where the moves are fewer than ``CONTROL_BEFORE``, or where with
    ``seconds`` that long has passed on ``clock`` before the answer is known (each
    question is begun only within the time). The game is left wherever the last
    question left it: putting it back is the caller's, and so is an emulator error.
    """
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("Asking about the controls needs the name of a save.")
    if isinstance(moves, (str, bytes)) or not isinstance(moves, Sequence):
        raise ConfigurationError("moves must be a list of the AI's moves.")
    for move in moves:
        if isinstance(move, bool) or not isinstance(move, int) or not 0 <= move < len(space):
            raise ConfigurationError("Each move must be one of the action space's.")
    if isinstance(frames_per_step, bool) or not isinstance(frames_per_step, int):
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if frames_per_step < 1:
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if isinstance(buttons, str) or not isinstance(buttons, Sequence) or not buttons:
        raise ConfigurationError("Asking about the controls needs the buttons to try.")
    if not all(isinstance(b, str) and b for b in buttons):
        raise ConfigurationError("Buttons are named by their names.")
    if seconds is not None and (
        isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not seconds > 0
    ):
        raise ConfigurationError("The time asking about the controls may take must be above 0.")
    if not callable(clock):
        raise ConfigurationError("clock must give the time when called.")
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    unknown = sorted(set(buttons) - known.keys())
    if unknown:
        raise ConfigurationError(f"Unknown buttons for this game: {unknown}.")
    if len(moves) < CONTROL_BEFORE:
        return None
    began = clock()

    def in_time() -> bool:
        return seconds is None or clock() - began < seconds

    held = [tuple(known[n] for n in sorted(names)) for names in space.presses(moves)]

    def step(pressed: tuple[Button, ...]) -> StepResult:
        return connection.call(lambda a: a.step(frames_per_step, pressed=pressed))

    def play(pressed: Sequence[tuple[Button, ...]]) -> None:
        for each in pressed:
            step(each)

    try:
        if not in_time():
            return None
        connection.call(lambda a: a.load_state(slot))
        play(held[: len(held) - CONTROL_BEFORE])
        connection.call(lambda a: a.set_input(()))
        before = inputs_matter(connection, buttons)
        if before and not in_time():
            return None
        play(held[len(held) - CONTROL_BEFORE :])
        connection.call(lambda a: a.set_input(()))
        # Still listening that far before: a game may take the life at the touch, so
        # it is asked again at the fall (T-1172).
        if before and inputs_matter(connection, buttons):
            return Control(True, None)  # played through the fall
        played = 0
        for after in CONTROL_AFTER:
            if not in_time():
                return None
            play([()] * (after - played))
            played = after
            if inputs_matter(connection, buttons):
                return Control(False, after)
        return Control(False, None)
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))


STILL_SLOT = "still_screen"  # where the game is kept while a still screen is asked about
# Frames the game is let run after a tried press before it is asked again, at the
# first, second, ... question of one standstill (T-1164): a press may take a while to
# bring the game on (a banner that ignores the pad), and a pause never does. Also the
# frames a screen that does not listen is let run, holding nothing, to see whether
# its buttons work again by themselves: asked at each of them in turn.
STILL_WAITS = (300, 600, 1200, 2400)


@dataclass(frozen=True, slots=True)
class Still:
    """What the game said of a screen that stands still (T-1164)."""

    listens: bool  # its buttons change something there
    after: bool | None = None  # they do, and a press was tried: whether they still do after it
    back: int | None = None  # they do not: the frames after which, nothing held, they do
    # What its buttons change there, as (region, offset) (T-1166). Told with the
    # answer and no part of it: two answers are the same whatever was moved.
    moves: frozenset[tuple[str, int]] = field(default=frozenset(), compare=False)

    @property
    def dead(self) -> bool:
        """The player's buttons change nothing, and nothing changes that while they
        are left alone: a screen to be woken."""
        return not self.listens and self.back is None

    @property
    def pauses(self) -> bool:
        """The game listens, and the press tried would take that away."""
        return self.listens and self.after is False

    @property
    def comes_back(self) -> bool:
        """The game does not listen now and will again by itself: it is taking its
        time over something (a life lost, a banner)."""
        return not self.listens and self.back is not None


def still_screen(
    connection: ConnectionService,
    *,
    buttons: Sequence[str],
    press: Sequence[str] = (),
    frames_per_step: int,
    wait: int = STILL_WAITS[0],
    waits: Sequence[int] = STILL_WAITS,
) -> Still:
    """What the screen the game stands on is, asked of the game (T-1164).

    ``buttons`` are the ones the player plays with: does holding them change anything
    (:func:`retro_ai_lab.understanding.wakeup.inputs_matter`)?

    Where it does and ``press`` names buttons, they are held together for one step of
    ``frames_per_step`` frames, the game is let run ``wait`` frames with nothing held,
    and the same question is asked there (``after``).

    Where it does not, the game is let run with nothing held and asked again after
    each of ``waits`` frames in turn (counted from now), until its buttons change
    something: ``back`` is that many frames, or None where they never did.

    The game is left where it was, nothing held. An emulator error is the caller's.
    """
    if isinstance(buttons, str) or not isinstance(buttons, Sequence) or not buttons:
        raise ConfigurationError("Asking about a still screen needs the buttons to try.")
    if isinstance(press, str) or not isinstance(press, Sequence):
        raise ConfigurationError("The press to try is a list of button names.")
    if not all(isinstance(b, str) and b for b in (*buttons, *press)):
        raise ConfigurationError("Buttons are named by their names.")
    if isinstance(frames_per_step, bool) or not isinstance(frames_per_step, int):
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if frames_per_step < 1:
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if isinstance(wait, bool) or not isinstance(wait, int) or wait < 0:
        raise ConfigurationError("The wait after a tried press is a whole number of frames.")
    if isinstance(waits, (str, bytes)) or not isinstance(waits, Sequence):
        raise ConfigurationError("The waits for the buttons to come back are a list of frames.")
    if any(isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in waits):
        raise ConfigurationError("Each wait for the buttons to come back is 1 frame or more.")
    if list(waits) != sorted(set(waits)):
        raise ConfigurationError("The waits for the buttons to come back grow, one to the next.")
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    unknown = sorted({*buttons, *press} - known.keys())
    if unknown:
        raise ConfigurationError(f"Unknown buttons for this game: {unknown}.")
    moves = probe_inputs(connection, buttons).driven
    listens = bool(moves)
    if listens and not press:
        return Still(True, moves=moves)
    held = tuple(known[n] for n in sorted(set(press)))
    after: bool | None = None
    back: int | None = None
    connection.call(lambda a: a.save_state(STILL_SLOT))
    try:
        if listens:
            connection.call(lambda a: a.step(frames_per_step, pressed=held))
            connection.call(lambda a: a.set_input(()))
            if wait:
                connection.call(lambda a: a.step(wait))
            after = inputs_matter(connection, buttons)
        else:
            connection.call(lambda a: a.set_input(()))
            waited = 0
            for upto in waits:
                _let_run(connection, upto - waited)
                waited = upto
                if inputs_matter(connection, buttons):
                    back = upto
                    break
    finally:
        connection.call(lambda a: a.load_state(STILL_SLOT))
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))
    return Still(listens, after, back, moves)


def moves_here(connection: ConnectionService, buttons: Sequence[str]) -> frozenset[tuple[str, int]]:
    """The memory the buttons change where the game is now (T-1166): each byte that
    ends up different for ``buttons`` being held, as (region, offset). The game is
    left where it was."""
    return probe_inputs(connection, buttons).driven


def same_answer(here: frozenset[tuple[str, int]], there: frozenset[tuple[str, int]]) -> bool:
    """Do the buttons move the same memory in two places (T-1166)? They do where at
    least half of the smaller of the two sets is in the other: what is moved shifts
    a little from spot to spot (a speed, an animation), and a menu moves something
    else altogether. An empty set is the same as nothing."""
    if not here or not there:
        return False
    return 2 * len(here & there) >= min(len(here), len(there))


def as_at_start(start: frozenset[tuple[str, int]], here: frozenset[tuple[str, int]]) -> bool:
    """Is the game being played here as it is where the goes start (T-1170)? It is
    where at least half of the memory the buttons move at the start is moved here
    too. Stricter than :func:`same_answer`: a title screen shares the few bytes
    that mirror the controller with any place in play, and that is half of the
    little it moves, not half of what play moves. Nothing moved at the start is
    nothing to go by: False."""
    if not start:
        return False
    return 2 * len(here & start) >= len(start)


def _let_run(connection: ConnectionService, frames: int) -> None:
    connection.call(lambda a: a.step(frames))


__all__ = [
    "CONTROL_AFTER",
    "CONTROL_BEFORE",
    "DIED",
    "FALLS",
    "GAME_OVER_ANSWER",
    "PLAYING",
    "STILL_SLOT",
    "STILL_WAITS",
    "Control",
    "Fall",
    "Rise",
    "Still",
    "as_at_start",
    "control_at_fall",
    "ends",
    "falls",
    "fell_anyway",
    "moves_here",
    "rose_anyway",
    "same_answer",
    "still_screen",
]
