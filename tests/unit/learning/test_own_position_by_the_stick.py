"""T-1186: distances to moving things are measured from the position the stick moves.

On Boss's PC (19 Dec) Balloon Fight's brain measured all eight distances from a
value the fire and flap buttons moved (four links: A, B, Left or Right; B; Start;
A or B), because every distinct set of buttons adds evidence, and the positions the
stick alone moved (Left or Right; Right; Left; Start) ranked below it.
"""

from __future__ import annotations

from retro_ai_lab.learning import StateEncoder
from retro_ai_lab.understanding import Evidence, Knowledge, VariableKind
from retro_ai_lab.understanding.knowledge import INPUT_LINKED, MOVER
from retro_ai_lab.understanding.linking import stick_share

RAM = "ram"
POS = VariableKind.POSITION
SMALL = Evidence("moves-both-ways", "Moves in small steps, often.", 1.5)


def held(words: str, weight: float) -> Evidence:
    return Evidence(INPUT_LINKED, f"Changes when {words} is held.", weight)


FLAP = [
    SMALL,
    Evidence("many-values", "26 different values seen.", 0.5),
    held("A, B, Left or Right", 2.0),
    Evidence("same-places", "Steps up when Position at ram[21] is at the same few places.", 1.0),
    held("B", 1.0),
    held("Start", 1.0),
    held("A or B", 1.5),
]
STEER = [
    SMALL,
    Evidence("many-values", "78 different values seen.", 0.5),
    held("Left or Right", 1.5),
    held("Right", 1.0),
    held("Left", 1.0),
    held("Start", 1.0),
]


def movers(k: Knowledge, count: int, at: int = 600):  # type: ignore[no-untyped-def]
    return [
        k.propose(RAM, at + i, kind=POS, evidence=[Evidence(MOVER, "Moves.", 1.5)])
        for i in range(count)
    ]


def test_all_eight_distances_are_measured_from_the_position_the_stick_moves() -> None:
    k = Knowledge("g")
    flap = k.propose(RAM, 561, kind=POS, evidence=FLAP)
    steer = k.propose(RAM, 547, kind=POS, evidence=STEER)
    things = movers(k, 8)
    assert sum(e.weight for e in flap.evidence) > sum(e.weight for e in steer.evidence)
    enc = StateEncoder(k)
    assert len(enc.pairs) == 8
    assert all(mine is steer for _, mine in enc.pairs)
    assert sorted(m.id for m, _ in enc.pairs) == sorted(m.id for m in things)
    assert (
        "8 distances to moving things from Position at ram[547] which the stick moves"
        in enc.describe()
    )


def test_a_position_only_buttons_move_is_still_the_player_s() -> None:
    """The other axis (T-931): a jump's height is moved by a button, not the stick."""
    k = Knowledge("g")
    jump = k.propose(RAM, 40, kind=POS, evidence=[held("A", 6.0)])
    steer = k.propose(RAM, 10, kind=POS, evidence=[held("Left or Right", 1.5)])
    things = movers(k, 2)
    enc = StateEncoder(k)
    assert enc.pairs == tuple((m, steer) for m in things) + tuple((m, jump) for m in things)


def test_among_positions_the_stick_moves_alike_belief_decides() -> None:
    k = Knowledge("g")
    weak = k.propose(RAM, 5, kind=POS, evidence=[held("Left or Right", 1.5)])
    strong = k.propose(RAM, 9, kind=POS, evidence=[held("Up or Down", 1.5), SMALL])
    things = movers(k, 1)
    enc = StateEncoder(k)
    assert enc.pairs == ((things[0], strong), (things[0], weak))


def test_a_confirmed_position_comes_first_whatever_moves_it() -> None:
    k = Knowledge("g")
    mine = k.propose(RAM, 70, kind=POS, evidence=[held("B", 1.0)])
    steer = k.propose(RAM, 10, kind=POS, evidence=STEER)
    things = movers(k, 1)
    k.confirm(mine.id)
    enc = StateEncoder(k)
    assert [p.id for _, p in enc.pairs] == [mine.id, steer.id]
    assert things[0].id == enc.pairs[0][0].id


def test_the_words_say_buttons_where_no_direction_moves_it() -> None:
    k = Knowledge("g")
    k.propose(RAM, 561, kind=POS, evidence=[held("A or B", 1.5), held("B", 1.0)])
    movers(k, 2)
    words = StateEncoder(k).describe()
    assert "2 distances to moving things from Position at ram[561] which the buttons move" in (
        words
    )
    assert "stick" not in words


def test_stick_share_reads_the_words_the_links_are_written_in() -> None:
    k = Knowledge("g")
    flap = k.propose(RAM, 1, kind=POS, evidence=FLAP)
    steer = k.propose(RAM, 2, kind=POS, evidence=STEER)
    old = k.propose(RAM, 3, kind=POS, evidence=[Evidence(INPUT_LINKED, "Left/Right", 1.5)])
    shouted = k.propose(RAM, 4, kind=POS, evidence=[Evidence(INPUT_LINKED, "UP or DOWN", 1.0)])
    none = k.propose(RAM, 5, kind=POS, evidence=[SMALL])
    buttons = k.propose(RAM, 6, kind=POS, evidence=[held("A", 1.0), held("Select or Start", 1.0)])
    assert stick_share(flap) == 0.25
    assert stick_share(steer) == 0.75
    assert stick_share(old) == 1.0
    assert stick_share(shouted) == 1.0
    assert stick_share(none) == 0.0
    assert stick_share(buttons) == 0.0
