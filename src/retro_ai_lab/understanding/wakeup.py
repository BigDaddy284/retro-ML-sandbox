"""Working out which button gets a game going (T-844).

A title screen with a demo, a "press start" prompt or a game-over screen
all look alive to the AI (values move) while ignoring everything it
presses. DESIGN.md asks that nothing about a game be coded in, so the app
must find the way out itself: it tries every button the console has, one
at a time, and keeps the first one after which its buttons start to
matter. The answer is remembered with the game's knowledge.

Two questions, both answered by experiment from a save state:

* :func:`inputs_matter`: from here, does holding buttons change where the
  memory ends up, compared with holding nothing? Both runs end with a few
  idle frames so a controller mirror (a byte that just echoes the pad)
  settles to the same value in both. Where every button in turn changes
  nothing, each is held by itself and asked again (T-1057): left and then
  right may only have walked something there and back.
* :func:`find_wake_button`: press one button, wait for the game to settle
  (a "WORLD 1-1" splash takes a few seconds), then ask the first question
  again. The first button that makes inputs matter is the answer, and the
  game is left running from there. A press that changed something lasting
  while the game stays deaf is the most promising kind (Start during a
  title demo only brings the title screen back; the next press starts the
  game), so such a button is pressed again, a few times at most (T-851).
  Before each press again the game is let run as long again with nothing
  pressed and asked once more: a press may take longer than the wait to take
  hold, as a level's banner that ignores every button does (T-1106). Where no
  button got the game going so, each button whose press changed something is
  pressed twice a short while apart (T-1161): a title that a press brings on
  may give way to its demo again before the wait is over, and take the press
  that begins the game only while it shows.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.types import Button
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.observation.memory import MemoryCapture, MemorySnapshot

if TYPE_CHECKING:  # the services package imports this one; no cycle at run time
    from retro_ai_lab.services.connection import ConnectionService

log = logging.getLogger(__name__)

WAKE_SLOT = "wakeup"  # where the search keeps the spot it is probing from
START_SLOT = "wakeup_start"  # where the game was when the search began
PRESS_SLOT = "wakeup_press"  # where a promising button left the game, for the next press
DEFAULT_PER_BUTTON = 5  # frames each button is held, in turn, in the "busy" probe
DEFAULT_SETTLE = 10  # idle frames at the end of a probe, for controller mirrors
DEFAULT_HOLD = 8  # frames a candidate button is held
DEFAULT_WAIT = 300  # frames to let the game settle after the press (a splash screen)
DEFAULT_PRESSES = 3  # most presses of one button while each keeps changing something
# How soon after the first a second press comes, as shares of the wait, where no
# button got the game going otherwise (T-1161): 30 and 120 frames of the usual 300.
SOON_SHARES = (0.1, 0.4)


@dataclass(frozen=True, slots=True)
class InputProbe:
    """What one probe from a save state showed (T-848, T-855)."""

    matters: bool  # holding the buttons changed where memory ended up
    self_moving: frozenset[tuple[str, int]]  # bytes that changed holding nothing, and
    # ended up the same whatever was held: a timer, an enemy, a demo; not a score
    # The bytes that ended up different for the buttons being held (T-1166): what
    # the buttons move here. Empty where they do not matter.
    driven: frozenset[tuple[str, int]] = frozenset()


def inputs_matter(
    connection: ConnectionService,
    buttons: Iterable[str],
    *,
    per_button: int = DEFAULT_PER_BUTTON,
    settle: int = DEFAULT_SETTLE,
) -> bool:
    """From where the game is now: does holding buttons change where memory ends up?"""
    return probe_inputs(connection, buttons, per_button=per_button, settle=settle).matters


def probe_inputs(
    connection: ConnectionService,
    buttons: Iterable[str],
    *,
    per_button: int = DEFAULT_PER_BUTTON,
    settle: int = DEFAULT_SETTLE,
) -> InputProbe:
    """Probe from where the game is now: do the buttons matter, and what moves by itself?

    The busy probe holds each button in turn for ``per_button`` frames; the idle
    probe plays the same number of frames holding nothing. Leaves the game where
    it was. Locations that differ between two idle runs (noise) are ignored. The
    bytes that changed during the idle run yet ended the same after the busy run
    are ``self_moving`` (T-855): they move whether or not anyone plays.

    Where the busy run ends like the idle one, each button is asked by itself
    before the buttons are said not to matter (T-1057): one may have undone
    what another did.
    """
    names = tuple(dict.fromkeys(buttons))
    if not names:
        raise ConfigurationError("inputs_matter needs at least one button.")
    if per_button < 1 or settle < 0:
        raise ConfigurationError("per_button must be positive and settle non-negative.")
    known = _buttons(connection)
    _check_known(names, known)
    capture = MemoryCapture(connection)
    frames = per_button * len(names)
    connection.call(lambda a: a.save_state(WAKE_SLOT))
    try:
        before = _probe(connection, capture, [])
        idle = _probe(connection, capture, [((), frames + settle)])
        again = _probe(connection, capture, [((), frames + settle)])
        unstable = _differences(idle, again)
        plan: list[tuple[tuple[Button, ...], int]] = [
            ((known[name],), per_button) for name in names
        ]
        plan.append(((), settle))
        busy = _probe(connection, capture, plan)
        driven = _differences(idle, busy) - unstable
        if not driven:
            driven = _driven_alone(
                connection, capture, [known[n] for n in names], per_button, settle
            )
    finally:
        connection.call(lambda a: a.load_state(WAKE_SLOT))
    alone = _differences(before, idle) - unstable - driven
    return InputProbe(bool(driven), alone, frozenset(driven))


def _driven_alone(
    connection: ConnectionService,
    capture: MemoryCapture,
    buttons: list[Button],
    per_button: int,
    settle: int,
) -> frozenset[tuple[str, int]]:
    """What each button drives when it is held by itself (T-1057).

    One button may undo another: where the pad only walks something left and right
    at one speed, left and then right puts it back where it was, and the run of
    every button in turn ends like the run holding nothing. So where that run showed
    nothing, each button is held alone, then let go for the settling frames, and
    compared with holding nothing for as long. Every button is asked, also after one
    has answered: what each drives is not something that moves by itself.
    """
    wait: list[tuple[tuple[Button, ...], int]] = [((), per_button + settle)]
    idle = _probe(connection, capture, wait)
    unstable = _differences(idle, _probe(connection, capture, wait))
    driven: frozenset[tuple[str, int]] = frozenset()
    for button in buttons:
        held = _probe(connection, capture, [((button,), per_button), ((), settle)])
        driven |= _differences(idle, held) - unstable
    return driven


def find_wake_button(
    connection: ConnectionService,
    candidates: Iterable[str],
    playing: Iterable[str],
    *,
    first: str | None = None,
    hold: int = DEFAULT_HOLD,
    wait: int = DEFAULT_WAIT,
    per_button: int = DEFAULT_PER_BUTTON,
    settle: int = DEFAULT_SETTLE,
    presses: int = DEFAULT_PRESSES,
    soon: Sequence[int] | None = None,
) -> str | None:
    """Try each candidate (``first`` first) until the playing buttons matter again.

    ``candidates`` are every button the console has; ``playing`` are the ones
    the AI plays with. A candidate counts when its press changes something
    lasting (the memory after pressing it and waiting differs from just
    waiting) and the playing buttons matter afterwards. When the press changed
    something lasting but the playing buttons still do not matter, the game is
    first let run as long again and asked once more (T-1106: a banner after the
    press may outlast the wait); then the same button is pressed again from
    where the press left the game, up to ``presses`` times in all.

    Where no candidate got the game going so and ``presses`` allows two, each
    whose first press changed something lasting is pressed twice from the start,
    ``soon`` frames apart (each gap in turn; None: ``SOON_SHARES`` of the wait),
    and the game is asked after the wait and once more after as long again
    (T-1161): a title may give way to its demo again before the wait is over.

    Returns the button's name with the game left running after its press (and
    any wait), or None with the game back where it was.
    """
    names = tuple(dict.fromkeys(candidates))
    plays = tuple(dict.fromkeys(playing))
    if not names or not plays:
        raise ConfigurationError("find_wake_button needs candidate and playing buttons.")
    if hold < 1 or wait < 0 or presses < 1:
        raise ConfigurationError("hold and presses must be positive and wait non-negative.")
    gaps = _gaps(wait, soon)
    if first is not None and first in names:
        names = (first, *(n for n in names if n != first))
    known = _buttons(connection)
    _check_known(names + plays, known)
    capture = MemoryCapture(connection)
    connection.call(lambda a: a.save_state(START_SLOT))
    baseline = _play(connection, capture, START_SLOT, [((), hold + wait)])
    again = _play(connection, capture, START_SLOT, [((), hold + wait)])
    unstable = _differences(baseline, again)
    changed: list[str] = []  # buttons whose first press changed something lasting
    for name in names:
        press: list[tuple[tuple[Button, ...], int]] = [((known[name],), hold), ((), wait)]
        slot, before = START_SLOT, baseline
        for pressed in range(1, presses + 1):
            after = _play(connection, capture, slot, press)
            if not (_differences(before, after) - unstable):
                break  # the press changed nothing lasting
            if pressed == 1:
                changed.append(name)
            if inputs_matter(connection, plays, per_button=per_button, settle=settle):
                label = known[name].label
                if pressed == 1:
                    log.info("Pressing %s gets the game going.", label)
                else:
                    log.info("Pressing %s %d times gets the game going.", label, pressed)
                return name
            # The game is where the press left it (inputs_matter put it back); press
            # again from here, compared with just waiting from here.
            connection.call(lambda a: a.save_state(PRESS_SLOT))
            slot = PRESS_SLOT
            before = _play(connection, capture, PRESS_SLOT, [((), hold + wait)])
            # A press can take longer than the wait to take hold: a level's banner
            # that ignores the pad, Start too (T-1106). Waited as long again, with
            # nothing pressed, the game may be listening; if so it is left there.
            if inputs_matter(connection, plays, per_button=per_button, settle=settle):
                label = known[name].label
                times = "" if pressed == 1 else f" {pressed} times"
                log.info(
                    "Pressing %s%s, and then waiting a while, gets the game going.", label, times
                )
                return name
    # No button got the game going, pressed and waited for. A press may bring on a
    # title that gives way to its demo again before the wait is over, so that the
    # demo is what was asked each time; the press that begins the game counts only
    # while the title shows (T-1161). Each button that changed something is pressed
    # twice from the start, a short while apart, and the game asked as above; not
    # where one press of a button is the most that was asked for.
    for name in changed if presses >= 2 else ():
        button, label = known[name], known[name].label
        for gap in gaps:
            twice: list[tuple[tuple[Button, ...], int]] = [
                ((button,), hold),
                ((), gap),
                ((button,), hold),
                ((), wait),
            ]
            _play(connection, capture, START_SLOT, twice)
            if inputs_matter(connection, plays, per_button=per_button, settle=settle):
                log.info("Pressing %s twice, a short while apart, gets the game going.", label)
                return name
            connection.call(_stepper((), hold + wait))
            if inputs_matter(connection, plays, per_button=per_button, settle=settle):
                log.info(
                    "Pressing %s twice, a short while apart, and then waiting a while, "
                    "gets the game going.",
                    label,
                )
                return name
    connection.call(lambda a: a.load_state(START_SLOT))
    log.info("No button got the game going: tried %s.", ", ".join(names))
    return None


def _gaps(wait: int, soon: Sequence[int] | None) -> tuple[int, ...]:
    """The frames between two presses a short while apart (T-1161): those given, or
    ``SOON_SHARES`` of the wait (none where the wait is too short for a gap)."""
    if soon is None:
        return tuple(dict.fromkeys(g for g in (round(wait * s) for s in SOON_SHARES) if g > 0))
    gaps = tuple(soon)
    if any(not isinstance(g, int) or isinstance(g, bool) or g < 1 for g in gaps):
        raise ConfigurationError("soon must be positive whole numbers of frames.")
    return gaps


# ------------------------------------------------------------------ helpers


def _buttons(connection: ConnectionService) -> dict[str, Button]:
    return {b.name: b for b in connection.call(lambda a: a.buttons())}


def _check_known(names: tuple[str, ...], known: dict[str, Button]) -> None:
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ConfigurationError(f"Unknown buttons for this game: {unknown}.")


def _probe(
    connection: ConnectionService,
    capture: MemoryCapture,
    plan: list[tuple[tuple[Button, ...], int]],
) -> MemorySnapshot:
    """From the wake slot: play ``plan`` ((held buttons, frames) in turn), read memory."""
    return _play(connection, capture, WAKE_SLOT, plan)


def _play(
    connection: ConnectionService,
    capture: MemoryCapture,
    slot: str,
    plan: list[tuple[tuple[Button, ...], int]],
) -> MemorySnapshot:
    connection.call(lambda a: a.load_state(slot))
    played = 0
    for held, count in plan:
        if count <= 0:
            continue
        connection.call(_stepper(held, count))
        played += count
    connection.call(lambda a: a.set_input(()))
    return capture.capture(played)


def _stepper(held: tuple[Button, ...], count: int) -> Callable[[EmulatorAdapter], None]:
    def step(adapter: EmulatorAdapter) -> None:
        adapter.step(count, pressed=held)

    return step


def _differences(a: MemorySnapshot, b: MemorySnapshot) -> frozenset[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for name in a.region_names:
        if name not in b.regions:
            continue
        x, y = a.regions[name], b.regions[name]
        out.update((name, i) for i in range(min(len(x), len(y))) if x[i] != y[i])
    return frozenset(out)


__all__ = [
    "DEFAULT_HOLD",
    "DEFAULT_PER_BUTTON",
    "DEFAULT_PRESSES",
    "DEFAULT_SETTLE",
    "DEFAULT_WAIT",
    "PRESS_SLOT",
    "SOON_SHARES",
    "START_SLOT",
    "WAKE_SLOT",
    "InputProbe",
    "find_wake_button",
    "inputs_matter",
    "probe_inputs",
]
