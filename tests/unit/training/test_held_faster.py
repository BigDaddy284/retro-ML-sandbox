"""T-1129: the question about holding a button asks the same in fewer plays.

On Boss's PC (7 Dec, T-1128's build) the one question a go asks about holding each
button (T-1111, T-1112) took 24 to 31 seconds in every go of Smash T.V., 162 of its
600: there the moment told nothing, and every play of every way was made. The one
press was played twice from the same save, once for each comparison, and the plays
with the button never pressed, which do not depend on the button, again for the
next button. Now each is played once; the answers are the same.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Sequence

import pytest

from retro_ai_lab.core import Button, EmulatorError, StepResult
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.learning.actions import DIRECTIONS
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.training.episode import HELD_AT
from retro_ai_lab.training.held import AFTER, HOLD, Held, Holding
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_held as held_tests
from tests.unit.training.test_going_back import Lab
from tests.unit.training.test_held import DIRS, SHOTS, Shooter, ask, reads
from tests.unit.training.test_held_asked import Asked, go
from tests.unit.training.test_trial import FRAMES, SPOT, Hopper

hopper = held_tests.hopper  # the practice game behind a real connection (pytest fixture)
shooter = held_tests.shooter  # the same with a gun on b (pytest fixture)
lab = going_back.lab  # the practice game behind the real services (pytest fixture)

WAYS = 1 + len(DIRS)  # nothing else held, then each direction


def as_it_was(
    connection: ConnectionService,
    slot: str,
    button: str,
    directions: Iterable[str],
    *,
    frames_per_step: int,
    reads: Sequence[tuple[str, int, int]],
) -> Held:
    """The question as T-1111 asked it, every play made, for the answers to be held
    against."""
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    ways = [(), *((d,) for d in dict.fromkeys(directions) if d in known and d in DIRECTIONS)]
    steps = HOLD + AFTER
    wanted = tuple(reads)

    def play(presses: Sequence[tuple[Button, ...]], look_from: int) -> list[tuple[bytes, ...]]:
        connection.call(lambda a: a.load_state(slot))
        seen = []
        for i, pressed in enumerate(presses, 1):
            asked = wanted if i >= look_from else ()

            def step(
                a: EmulatorAdapter, p: tuple[Button, ...] = pressed, r: object = asked
            ) -> StepResult:
                return a.step(frames_per_step, pressed=p, reads=r)  # type: ignore[arg-type]

            result = connection.call(step)
            if i >= look_from:
                seen.append(tuple(result.reads))
        return seen

    did = False
    try:
        for way in ways:
            base = tuple(known[d] for d in way)
            down = (*base, known[button])
            lead: list[tuple[Button, ...]] = [()]
            once = lead + [down] + [base] * (steps - 1)
            longer = lead + [down] * HOLD + [base] * (steps - HOLD)
            if play(longer, HOLD + 3) != play(once, HOLD + 3):
                return Held.MATTERS
            if not did:
                never = lead + [base] * steps
                did = play(once, 4) != play(never, 4)
        return Held.ONCE if did else Held.NOTHING
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))


class Loads:
    """Counts the plays: each begins by putting the save back."""

    def __init__(self, h: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = h.adapter.load_state

        def counted(slot: str) -> None:
            self.count += 1
            real(slot)

        monkeypatch.setattr(h.adapter, "load_state", counted)

    def of(self, asking: Callable[[], object]) -> tuple[object, int]:
        before = self.count
        out = asking()
        return out, self.count - before


def both(
    h: Hopper, button: str, slot: str = SPOT, *, watched: object = None
) -> tuple[Held, Held | None]:
    """The answer as it was asked before, and as it is now."""
    r = reads(h) if watched is None else watched
    old = as_it_was(h.connection, slot, button, DIRS, frames_per_step=FRAMES, reads=r)  # type: ignore[arg-type]
    return old, ask(h, button, slot, reads=r)


# ------------------------------------------------------------ criterion 1


def test_the_same_answers_on_the_ground_and_in_the_air(hopper: Hopper) -> None:
    assert both(hopper, "a") == (Held.MATTERS, Held.MATTERS)
    assert both(hopper, "b") == (Held.NOTHING, Held.NOTHING)
    jump = hopper.move("a")
    hopper.play([jump, jump])
    hopper.adapter.save_state("air")
    assert both(hopper, "a", "air") == (Held.NOTHING, Held.NOTHING)


def test_the_same_answers_with_a_gun(shooter: Hopper) -> None:
    assert both(shooter, "b") == (Held.ONCE, Held.ONCE)
    pad = (("ram", LAYOUT.input, 1),)
    assert both(shooter, "b", watched=pad) == (Held.NOTHING, Held.NOTHING)
    assert both(shooter, "b", watched=(("ram", SHOTS, 1),)) == (Held.ONCE, Held.ONCE)
    Shooter.auto = True
    try:
        assert both(shooter, "b") == (Held.MATTERS, Held.MATTERS)
    finally:
        Shooter.auto = False


# ------------------------------------------------------------ criterion 2


def test_fewer_plays(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    loads = Loads(hopper, monkeypatch)
    r = reads(hopper)
    # The moment tells nothing: every way played. Before, four plays a way; now three.
    out, n = loads.of(
        lambda: as_it_was(hopper.connection, SPOT, "b", DIRS, frames_per_step=FRAMES, reads=r)
    )
    assert (out, n) == (Held.NOTHING, 4 * WAYS)
    out, n = loads.of(lambda: ask(hopper, "b"))
    assert (out, n) == (Held.NOTHING, 3 * WAYS)
    # Holding does more on the first way: two plays, as before.
    out, n = loads.of(lambda: ask(hopper, "a"))
    assert (out, n) == (Held.MATTERS, 2)


def test_the_plays_with_nothing_pressed_are_kept_for_the_next_button(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads = Loads(hopper, monkeypatch)
    kept: dict[tuple[object, ...], list[tuple[bytes, ...]]] = {}
    out, n = loads.of(lambda: ask(hopper, "b", unpressed=kept))
    assert (out, n) == (Held.NOTHING, 3 * WAYS) and len(kept) == WAYS
    # Another button from the same save, with the same reads: two plays a way.
    out, n = loads.of(lambda: ask(hopper, "start", unpressed=kept))
    assert (out, n) == (Held.NOTHING, 2 * WAYS) and len(kept) == WAYS


def test_kept_plays_serve_only_the_same_save_and_reads(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept: dict[tuple[object, ...], list[tuple[bytes, ...]]] = {}
    assert ask(hopper, "b", unpressed=kept) is Held.NOTHING
    # In the air the same handful of plays would say otherwise: they are not used.
    jump = hopper.move("a")
    hopper.play([jump, jump])
    hopper.adapter.save_state("air")
    loads = Loads(hopper, monkeypatch)
    out, n = loads.of(lambda: ask(hopper, "a", "air", unpressed=kept))
    assert (out, n) == (Held.NOTHING, 3 * WAYS) and len(kept) == 2 * WAYS
    # Nor with other reads.
    pad = (("ram", LAYOUT.input, 1),)
    out, n = loads.of(lambda: ask(hopper, "b", reads=pad, unpressed=kept))
    assert (out, n) == (Held.NOTHING, 3 * WAYS) and len(kept) == 3 * WAYS


# ------------------------------------------------------------ criterion 3


def test_a_go_hands_each_asking_one_keeping_of_its_own(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = Asked(monkeypatch, lab)
    for _ in range(2):
        r = go(lab, Holding())
        for _ in range(HELD_AT + 1):
            assert r.step()
        r.finish()
    assert len(asked.calls) >= 4
    first = asked.calls[: len(asked.calls) // 2]
    later = asked.calls[len(asked.calls) // 2 :]
    assert all(c["unpressed"] is first[0]["unpressed"] for c in first)
    assert all(c["unpressed"] is later[0]["unpressed"] for c in later)
    assert first[0]["unpressed"] is not later[0]["unpressed"]
    assert isinstance(first[0]["unpressed"], dict)
