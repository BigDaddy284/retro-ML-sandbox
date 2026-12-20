"""T-1191: a byte whose values lie closer read as signed is classed so: from 0 to 255
is a fall of one, not a rise of 255.

On Boss's PC (19 Dec) Balloon Fight's real life count, ram[65], read 0 to 255 twice on
the game over screen, with 255 to 0 between. The change tracker counted 0 to 255 as a
rise, so the count looked as much up as down, and the AI took it for "unknown" five
seconds later. A life count below nought is a fall (T-1053, as the signals read it).
A byte that toggles between 0 and 255 still bounces read so (T-1101).
"""

from __future__ import annotations

from retro_ai_lab.observation.diff import ByteStats, ChangeTracker
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import VariableKind
from retro_ai_lab.understanding.variables import as_read, find_candidates, read_signed

AT = 1
HOLD = 300  # snapshots each value is held for: a life count changes rarely


def walk(values: list[int], hold: int = HOLD) -> ChangeTracker:
    """One byte through ``values``, held ``hold`` snapshots each; the others still."""
    tracker = ChangeTracker()
    ram = bytearray(8)
    frame = 0
    for value in values:
        for _ in range(hold):
            ram[AT] = value
            tracker.observe(MemorySnapshot(frame, {"ram": bytes(ram)}))
            frame += 1
    return tracker


def stats(values: list[int], hold: int = HOLD) -> ByteStats:
    return walk(values, hold).stats("ram", AT)


def kind_of(values: list[int]) -> VariableKind | None:
    found = {c.offset: c for c in find_candidates(walk(values))}
    return found[AT].kind if AT in found else None


# ------------------------------------------------------------ criterion 1


def test_a_count_that_flickers_below_nought_at_a_game_over_is_lives() -> None:
    assert kind_of([2, 1, 0, 255, 0, 255]) is VariableKind.LIVES
    found = {c.offset: c for c in find_candidates(walk([2, 1, 0, 255, 0, 255]))}
    assert "Nearly always goes down." in [e.detail for e in found[AT].evidence]


def test_and_so_it_is_with_a_new_game_after_it() -> None:
    assert kind_of([2, 1, 0, 2, 1, 0, 255, 0, 255, 2, 1]) is VariableKind.LIVES


# ------------------------------------------------------------ criterion 2


def test_read_as_signed_nought_to_255_is_one_fall() -> None:
    st = stats([2, 1, 0, 255, 0, 255])
    assert (st.signed_ups, st.signed_downs) == (1, 4)
    assert (st.ups, st.downs, st.wraps) == (2, 3, 1)  # the plain counts as before
    assert read_signed(st)
    read = as_read(st)
    assert (read.ups, read.downs, read.wraps) == (1, 4, 0)


def test_a_new_game_from_below_nought_is_a_rise() -> None:
    st = stats([2, 1, 0, 255, 2])
    assert (st.signed_ups, st.signed_downs) == (1, 3)


# ------------------------------------------------------------ criterion 3


def test_bytes_that_lie_closer_unsigned_are_read_as_before() -> None:
    counter = stats([253, 254, 255, 0, 1, 2], hold=1)  # rolls over: as near either way
    assert (counter.ups, counter.downs, counter.wraps, counter.unit_steps) == (4, 1, 1, 5)
    for values in ([2, 1, 0, 2, 1, 0], [10, 210], [3, 200, 100], [0, 1, 2, 3]):
        st = stats(values)
        assert not read_signed(st)
        assert as_read(st) is st


def test_a_toggle_between_nought_and_255_still_bounces() -> None:
    # T-1101: a byte reading 0, 1 and 255 is no life count; read as signed it goes up
    # as often as down.
    st = stats([0, 255, 0, 255, 0, 1, 0, 255, 0, 255, 0, 255, 0, 255, 0], hold=150)
    assert read_signed(st)
    assert abs(st.signed_ups - st.signed_downs) <= 1
    assert kind_of([0, 255, 0, 255, 0, 1, 0, 255, 0, 255, 0, 255, 0, 255, 0]) is not (
        VariableKind.LIVES
    )


# ------------------------------------------------------------ criterion 4


def test_a_place_stepping_left_across_nought_only_falls_read_as_signed() -> None:
    st = stats([2, 1, 0, 255, 254], hold=1)
    assert (st.signed_ups, st.signed_downs) == (0, 4)
