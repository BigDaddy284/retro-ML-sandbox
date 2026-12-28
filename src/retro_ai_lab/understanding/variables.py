"""Variable candidate finder: turn change statistics into first guesses.

Given how every byte behaved while someone played (:class:`ChangeTracker`),
propose which bytes might be a score, a counter, lives, a position and so
on, each with plain-words evidence and a modest weight. Nothing here is
certain: candidates land in :class:`Knowledge` at Low or Medium confidence
and later tasks (input linking, event detection, a person's say-so) raise
or sink them.

The rules are deliberately simple and game-agnostic (DESIGN.md §3.6: no
pre-built game profiles):

* a byte that only ever goes up by one, every frame, is a counter;
* two neighbouring bytes where the upper one changes only when the lower
  one rolls over are one 16-bit value;
* a 16-bit value that only goes up, in uneven steps, looks like a score;
* a byte that nearly only goes down, rarely, through a handful of values,
  looks like lives (it jumps back up on a restart);
* exactly two values, rarely switching, looks like a flag;
* a handful of values, mostly climbing, rarely changing, looks like
  progress (level, lap, checkpoint);
* always climbing in small uneven steps (rolling over) looks like a position;
* a small set of values moving both ways looks like a speed or similar gauge;
* bytes that never change, or change almost every frame in no pattern, are
  skipped as constants or noise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.observation.diff import SMALL_HOP, AllStats, ByteStats, ChangeTracker
from retro_ai_lab.observation.digits import IN_A_ROW_ONE_IN, NumberStats
from retro_ai_lab.understanding.knowledge import (
    INPUT_LINKED,
    MOVER,
    Encoding,
    Evidence,
    Knowledge,
    Variable,
    VariableKind,
    rejected_by_ai,
)

MIN_TRANSITIONS = 30
NOISE_RATE = 0.9
RARE_RATE = 0.1
FEW_VALUES = 16
BOUNCE_UPS = 4  # a "lives" byte restored this often is judged on its ups against its downs
LIVES_SAMPLES = 100  # a "lives" byte is judged on how often it changes after this many steps
BIG_FALLS = 2  # falls by more than one before a byte is no life count (T-1097)
ONE_IN = 10  # and more than one such fall in this many: fewer are the game's own doing
LOOK_ONE_IN = 3  # falls that fit their look: at most one in this many falls (T-1105)
FALLS_BY_MORE = "falls-by-more"  # the reason, and the evidence kind
EARLIER_AT_MOST = 30  # changes a guess of an earlier session waits for at most (T-1259)
SELDOM = 0.01  # changes a step: a count gained as it is lost moves no oftener (T-1101)
ROUND_LEAST = 4  # rises, every one round, before a byte is taken for points (T-1130)
ROUND_RISES = "round-rises"  # the evidence kind (T-1130)
ROUND_WEIGHT = 3.0  # with "mostly-up", ahead of any score guess that is not round
STEP_SHARE = 0.75  # of a progress byte's rises at least are by exactly one (T-1133)


def steps_by_one(st: ByteStats) -> bool:
    """Progress is counted, and a count goes up by one (T-1133).

    A level, a lap, a checkpoint, a stage or a screen goes up a step at a time;
    every progress value of the practice games rose by one every time it rose.
    On Airstriker the values paid as progress, rare and of few values as progress
    is, rose by large and uneven amounts, and with them paid nought the AI scored
    a third more. Asked: at least ``STEP_SHARE`` of the rises by exactly one. A
    roll-over (255 to 0, a fall) is counted by the tracker as a step of one and
    is taken back out here.
    """
    by_one = max(0, st.unit_steps - st.wraps)
    return st.ups > 0 and by_one >= STEP_SHARE * st.ups


def _no_steps() -> tuple[VariableKind, tuple[Evidence, ...]]:
    return VariableKind.UNKNOWN, (
        Evidence("changes", "Changes sometimes, in no clear pattern yet.", 1.0),
    )


def pays_round(st: ByteStats) -> bool:
    """The byte rises the way points are given: in round sums (T-1130).

    A game's points come in tens, twenties, fifties and hundreds. On Airstriker the
    game's score rose by 20 a few times a go and fell only when a game started
    again: rare, few values and mostly up, so it was guessed as progress, and the
    score the AI paid itself for was a value that rose in twos. On a long run of
    random presses there no other byte rose by a multiple of ten every time it rose.
    Asked: at least ``ROUND_LEAST`` rises, every one round; at least three values
    (two are a switch); no more falls than rises (a score falls only when a game
    starts again, at most once for each rise of a poor player's); no more than
    half its rises straight after another (points come a sum at a time, and a
    speed under gravity, which on the practice hopper rose by twenty a look while
    the player fell, rises look after look, as a clock counting in tens does); and
    not one pace every step (a thing swinging to and fro by tens). The least, and the
    share straight after another, are asked of the rises from one step to the next
    alone (T-1281).
    """
    seen = st.ups - st.ups_unseen
    return (
        seen >= ROUND_LEAST
        and st.round_rises == st.ups
        and len(st.distinct) >= 3
        and st.downs <= st.ups
        and 2 * st.rises_in_a_row <= seen
        and not _is_steady(st)
    )


def _round_evidence() -> tuple[Evidence, Evidence]:
    return (
        Evidence(
            ROUND_RISES,
            "Goes up only by round amounts (10, 20, 50, 100 ...), as points are given.",
            ROUND_WEIGHT,
        ),
        Evidence("mostly-up", "Goes up, and falls only now and then.", 1.5),
    )


def falls_by_more(st: ByteStats) -> bool:
    """Lives are lost one at a time (T-1097): a byte that has fallen by more than
    one ``BIG_FALLS`` times, and more than once in ``ONE_IN`` falls, is no life count.

    One at a time is the game's time, not the app's (T-1105). The app looks once a
    step, and a count lost one a frame can fall by as many as the look has frames:
    the practice racer takes two lives two frames apart. Falls no deeper than
    their look are not held against a byte while they are the odd ones
    (:func:`odd_falls_fit_their_look`).
    """
    deep = st.big_falls - (st.look_falls if odd_falls_fit_their_look(st) else 0)
    return deep >= BIG_FALLS and deep * ONE_IN > st.downs


def odd_falls_fit_their_look(st: ByteStats) -> bool:
    """Are this byte's falls by more than one that fit their look the exception?

    Two dangers close together take two lives between two looks now and then. A
    byte that falls so more than once in ``LOOK_ONE_IN`` falls does it as a rule:
    on a real game the places of things that drift down the screen two to four at
    a look were taken for life counts when every such fall was let pass (T-1105).
    """
    return st.look_falls * LOOK_ONE_IN <= st.downs


def next_to_each_other(st: ByteStats) -> bool:
    """Do the values this byte has shown lie next to each other, none left out?

    A count lost and gained one at a time has been at every value between its
    lowest and its highest (T-1101). A byte that reads 0, 1 and 255 has not: it is
    a small number with a sign (a direction), and its step from 0 to 255 is one
    below nothing, not a count put back to its top.
    """
    return bool(st.distinct) and max(st.distinct) - min(st.distinct) == len(st.distinct) - 1


def lost_and_put_back(st: ByteStats) -> bool:
    """Has this byte only ever been lost one at a time and put back to its top?

    That is a life count whatever its ups come to against its downs (T-1097): a go
    that ends before the lives are gone, and a go put back to before a life went,
    take falls out of the sums and leave every new game's rise in them. A byte of
    two values says nothing either way (each rise of a switch is to its top), so
    it takes three, and they lie next to each other (T-1101): from 0 "up" to 255
    is no life count put back. Two lives gone between two looks were lost one at a
    time too (T-1105): only a fall deeper than its look says otherwise.
    """
    return (
        st.ups > 0
        and st.top_rises == st.ups
        # none deeper than its look, and those the odd ones (T-1105)
        and st.big_falls == st.look_falls
        and odd_falls_fit_their_look(st)
        and len(st.distinct) > 2
        and next_to_each_other(st)
    )


def one_at_a_time(st: ByteStats) -> bool:
    """Has this byte only ever moved by one, either way, and seldom?

    That is a life count in a game that hands lives out (T-1101). An extra life is
    one life, and a player who keeps their lives gains about as many as they lose,
    so the sums of its ups and downs say nothing: the better the AI plays, the
    more they speak against the count. What weaves about a middle (a lane, a
    cursor, a gauge) moves by one as well, and every few steps; nobody gains or
    loses a life oftener than once in a hundred steps and goes on gaining. A byte
    of two values says nothing either way, so it takes three: two changes, and
    with them two hundred steps at the least before anything is said. And the
    values lie next to each other: a byte that reads 0, 1 and 255 has moved by one
    each time as well, and is a small number with a sign (a direction), not a count.
    """
    return (
        st.unit_hops == st.changes
        and len(st.distinct) > 2
        and next_to_each_other(st)
        and st.changes <= SELDOM * st.samples
    )


@dataclass(frozen=True, slots=True)
class Candidate:
    region: str
    offset: int
    encoding: Encoding
    kind: VariableKind
    evidence: tuple[Evidence, ...]
    changes: int = 0  # how many changes of the byte the verdict rests on (T-917)
    by_one: bool = False  # the byte has fallen and is one_at_a_time: a count as lives are (T-1101)
    length: int = 0  # bytes of a sized layout (T-1136: a run of digits); 0 for the others

    @property
    def weight(self) -> float:
        return sum(e.weight for e in self.evidence)

    @property
    def width(self) -> int:
        return self.length if self.encoding.sized else self.encoding.width

    def covers(self, offset: int) -> bool:
        return self.offset <= offset < self.offset + self.width


def _is_noise(st: ByteStats) -> bool:
    # A walking enemy changes every step too, by small hops; noise jumps about (T-914).
    return st.change_rate >= NOISE_RATE and not st.mostly_up and not st.smooth


def _is_mover(st: ByteStats) -> bool:
    """Moves by small hops (one way or both), enough to be something on screen.

    A respawn or a slot taken by a new thing is one big hop; ``smooth`` allows a few.
    Every hop exactly one is a slow timer, not a thing moving (as the climbing
    position rule asks for varied steps), so at least one hop must be larger.
    A thing that is on screen only now and then (T-918: the user's enemies, a few
    seconds of every go) changes rarely over a session, so a rare byte counts
    when it has moved through more values than a life count or a level could
    have and changed enough times to be judged.
    """
    if not st.smooth or len(st.distinct) <= 2 or st.unit_hops >= st.changes:
        return False
    if st.change_rate > RARE_RATE:
        return True
    return st.changes >= MIN_TRANSITIONS and len(st.distinct) > FEW_VALUES


def _is_counter(st: ByteStats) -> bool:
    """Ticks by one nearly every observation, up or down (T-914 adds the down)."""
    ticks = max(st.unit_steps, st.unit_hops)
    return ticks >= 0.95 * st.changes and st.change_rate >= 0.95


def _is_steady(st: ByteStats) -> bool:
    """Changes nearly every step, nearly always by the same hop as the change before.

    A frame counter read every four frames (T-921) steps by four every step; one
    the game resets at a level start or a death jumps once in thousands of
    steps (T-924), so the hops are compared with their neighbours, not the
    extremes. A thing that moves at one speed for a whole session reads the
    same way, and a clock it is for the brain's purposes.
    """
    return (
        st.changes >= 2 and st.change_rate >= NOISE_RATE and st.same_hops >= 0.95 * (st.changes - 1)
    )


def _is_pair(low: ByteStats, high: ByteStats) -> bool:
    """``high`` is the upper byte of a 16-bit value whose lower byte is ``low``.

    Every change of the upper byte should coincide with the lower byte
    rolling over, except for resets (both bytes dropping together).
    """
    if low.wraps < 1 or high.changes < 1 or _is_noise(low):
        return False
    stray = high.changes - high.carry_ins
    return high.carry_ins >= 0.6 * high.changes and stray <= high.resets


CLOCK_CHANGES = 3  # changes of the upper byte before it is judged the top of a clock


def clock_top(low: ByteStats, high: ByteStats) -> bool:
    """``high`` is the upper byte of a number that ticks at one pace: a clock (T-996).

    The two bytes count together as one number (:func:`_is_pair`), the upper
    one has changed at least ``CLOCK_CHANGES`` times, and the lower one moved
    by the same hop as the time before in 95% of its changes. How often it
    changes is not asked: a level's clock stops while the player is dying and
    still ticks at one pace. A position's page counts roll-overs as well, of a
    byte that moves by whatever the player's speed is; that is not a clock.
    """
    if high.changes < CLOCK_CHANGES or not _is_pair(low, high):
        return False
    return low.same_hops >= 0.95 * (low.changes - 1)


def lives_bounce(st: ByteStats) -> bool:
    """A life count does not bounce: it is lost one at a time and restored on a restart.

    True when the byte has gone up at least ``BOUNCE_UPS`` times and down fewer
    than twice that often (T-864); such a byte is not a life count whatever it
    looked like when first proposed. Two kinds of byte are spared the sums:
    :func:`lost_and_put_back` and :func:`one_at_a_time`.
    """
    if st.ups < BOUNCE_UPS or st.downs >= 2 * st.ups:
        return False
    # The sums alone had the real one dropped: where goes ended early (T-1097), and
    # where the game hands out lives to an AI that has stopped losing them (T-1101).
    return not lost_and_put_back(st) and not one_at_a_time(st)


def lives_busy(st: ByteStats) -> bool:
    """A life count changes rarely: more than one change in ten steps is no life count (T-865).

    Judged only after ``LIVES_SAMPLES`` observed steps, so a lively first few
    seconds do not condemn a byte. Progress (T-866) and flags (T-869) are held
    to the same rule.
    """
    return st.samples >= LIVES_SAMPLES and st.change_rate > RARE_RATE


def flag_doubt(st: ByteStats) -> str | None:
    """Why this byte is not a flag ("busy"), or None when it may be (T-869).

    A flag worth an event (game over, a menu, a pause) switches rarely; a
    two-value byte toggling every few steps is an animation or a "jumping" bit.
    """
    return "busy" if lives_busy(st) else None


def lives_doubt(st: ByteStats) -> str | None:
    """Why this byte is not a life count ("busy" or "bounces"), or None when it may be."""
    if lives_busy(st):
        return "busy"
    if lives_bounce(st):
        return "bounces"
    if falls_by_more(st):
        return FALLS_BY_MORE
    return None


def progress_doubt(st: ByteStats) -> str | None:
    """Why this byte is not progress ("busy" or "bounces"), or None when it may be (T-866).

    Progress (a level, lap or checkpoint) steps up rarely and only comes down
    on a restart, so a byte that changes more than once in ten steps, or has
    gone down at least as often as up, is not progress.
    """
    if lives_busy(st):
        return "busy"
    if st.ups >= BOUNCE_UPS and st.downs >= st.ups:
        return "bounces"
    return None


BELOW_NOUGHT = 8  # how far below nought a count may go and still be read as signed (T-1191)


def read_signed(st: ByteStats) -> bool:
    """Is the byte a small count that went just below nought (T-1191): its values that
    read 128 or more lie within ``BELOW_NOUGHT`` under 256, and the values lie closer
    together read as signed, -128 to 127? A count gone below nought reads 255: 0, 1, 2,
    255 lie three apart so, and 255 apart unsigned. A byte of 10 and 210 is no such."""
    high = [v for v in st.distinct if v >= 128]
    if not high or min(high) < 256 - BELOW_NOUGHT:
        return False
    signed = [(v + 128) % 256 for v in st.distinct]
    return max(signed) - min(signed) < max(st.distinct) - min(st.distinct)


def as_read(st: ByteStats) -> ByteStats:
    """``st`` with its rises and falls as :func:`read_signed` says to read them: read
    as signed, 0 to 255 is a fall of one and 255 to 0 a rise of one, and nothing rolls
    over (T-1191). On Boss's PC Balloon Fight's life count read 0, 255, 0, 255 at a
    game over and was taken for "unknown", its two rises as many as its falls."""
    if not read_signed(st):
        return st
    return replace(st, ups=st.signed_ups, downs=st.signed_downs, wraps=0)


def _classify_single(st: ByteStats) -> tuple[VariableKind, tuple[Evidence, ...]] | None:
    """Kind and evidence for one 8-bit byte, or None to skip it."""
    if st.constant or _is_noise(st):
        return None
    st = as_read(st)
    if pays_round(st):  # points, however rare and few their values (T-1130)
        return VariableKind.SCORE, _round_evidence()
    values = len(st.distinct)
    rare = st.change_rate <= RARE_RATE
    if st.mostly_up:
        if _is_counter(st):
            return VariableKind.COUNTER, (
                Evidence("monotonic", "Only ever goes up.", 2.0),
                Evidence("every-frame", "Changes every frame.", 1.0),
                Evidence("unit-steps", "Always by exactly one.", 1.0),
            )
        if _is_steady(st):
            # A frame counter read every four frames steps by four every step (T-921):
            # the same hop every time is a clock, not something moving about. One the
            # game resets now and then jumps once in thousands of steps (T-924).
            hop = st.max_hop if st.min_hop == st.max_hop else st.usual_hop
            how = "Always by exactly" if st.min_hop == st.max_hop else "Nearly always by"
            return VariableKind.COUNTER, (
                Evidence("monotonic", "Only ever goes up.", 2.0),
                Evidence("every-frame", "Changes every frame.", 1.0),
                Evidence("unit-steps", f"{how} {hop}.", 1.0),
            )
        if values == 2:
            if not rare:  # a blinking bit is no flag (T-869), and nothing else fits
                return None
            return VariableKind.FLAG, (
                Evidence("two-values", "Only ever two different values.", 1.5),
                Evidence("rare", "Hardly ever changes.", 0.5),
            )
        if values <= FEW_VALUES and rare:
            if not steps_by_one(st):  # rises by jumps: no count (T-1133)
                return _no_steps()
            return VariableKind.PROGRESS, (
                Evidence("rare", "Hardly ever changes.", 0.5),
                Evidence("few-values", f"Only {values} different values seen.", 1.0),
                Evidence("mostly-up", "Nearly always goes up.", 1.0),
            )
        if st.max_step <= 8 and st.unit_steps < st.changes:
            return VariableKind.POSITION, (
                Evidence("monotonic", "Keeps climbing and rolls over.", 1.0),
                Evidence("varied-steps", "Moves by small, varying amounts.", 1.0),
                Evidence("frequent", "Changes often.", 0.5),
            )
        return VariableKind.SCORE, (
            Evidence("monotonic", "Only ever goes up.", 2.0),
            Evidence("irregular", "Goes up by different amounts.", 1.0),
        )
    if values == 2:
        if not rare:  # a blinking bit is no flag (T-869), and nothing else fits
            return None
        return VariableKind.FLAG, (
            Evidence("two-values", "Only ever two different values.", 1.5),
            Evidence("rare", "Switches now and then.", 0.5),
        )
    if (
        st.downs > 0
        # Twice as often down as up, or (T-1097) only ever lost one at a time and put
        # back to its top: goes that end early take falls out of the sums.
        and (st.downs >= 2 * st.ups or (lost_and_put_back(st) and st.downs >= st.ups))
        and values <= FEW_VALUES
        and rare
        and not falls_by_more(st)
    ):
        return VariableKind.LIVES, (
            Evidence("mostly-down", "Nearly always goes down.", 1.5),
            Evidence("few-values", f"Only {values} different values seen.", 1.0),
            Evidence("rare", "Changes rarely.", 0.5),
        )
    if values <= FEW_VALUES and rare and st.ups >= st.downs:
        if not steps_by_one(st):  # rises by jumps: no count (T-1133)
            return _no_steps()
        return VariableKind.PROGRESS, (
            Evidence("rare", "Hardly ever changes.", 0.5),
            Evidence("few-values", f"Only {values} different values seen.", 1.0),
            Evidence("mostly-up", "Goes up more than down.", 1.0),
        )
    if values <= FEW_VALUES and not rare:
        return VariableKind.SPEED, (
            Evidence("both-ways", "Goes up and down.", 0.5),
            Evidence("few-values", f"Only {values} different values seen.", 1.0),
            Evidence("frequent", "Changes often.", 0.5),
        )
    if _is_counter(st):  # a timer ticking down every frame (T-914)
        return VariableKind.COUNTER, (
            Evidence("monotonic", "Only ever goes down.", 2.0),
            Evidence("every-frame", "Changes every frame.", 1.0),
            Evidence("unit-steps", "Always by exactly one.", 1.0),
        )
    if _is_mover(st):
        # An enemy, a platform, a ball: a number that moves in small steps, often. It is
        # a position of something, not of the player (T-911): the input link says whose
        # it is, and until then the brain still gets to watch it.
        return VariableKind.POSITION, (
            Evidence(MOVER, "Moves in small steps, often.", 1.5),
            Evidence("many-values", f"{values} different values seen.", 0.5),
        )
    return VariableKind.UNKNOWN, (
        Evidence("changes", "Changes sometimes, in no clear pattern yet.", 1.0),
    )


def _classify_pair(low: ByteStats, high: ByteStats) -> tuple[VariableKind, tuple[Evidence, ...]]:
    pair = Evidence("16-bit", "Two bytes count together as one number.", 1.0)
    if pays_round(low):  # its lower byte rises by points (T-1130)
        return VariableKind.SCORE, (*_round_evidence(), pair)
    if low.mostly_up:
        if _is_counter(low):
            return VariableKind.COUNTER, (
                Evidence("monotonic", "Only ever goes up.", 2.0),
                Evidence("every-frame", "Changes every frame.", 1.0),
                Evidence("unit-steps", "Always by exactly one.", 1.0),
                pair,
            )
        return VariableKind.SCORE, (
            Evidence("monotonic", "Only ever goes up.", 2.0),
            Evidence("irregular", "Goes up by different amounts.", 1.0),
            pair,
        )
    return VariableKind.UNKNOWN, (
        Evidence("changes", "A number that moves both ways.", 1.0),
        pair,
    )


def find_candidates(
    tracker: ChangeTracker,
    *,
    min_transitions: int = MIN_TRANSITIONS,
    stats: Mapping[tuple[str, int], ByteStats] | None = None,
) -> tuple[Candidate, ...]:
    """Propose variables from what the tracker has seen so far, lowest offset first.

    ``stats`` are the tracker's :meth:`~ChangeTracker.all_stats` where the caller
    has them already (T-1088).
    """
    if min_transitions < 1:
        raise ConfigurationError("min_transitions must be at least 1.")
    if tracker.transitions < min_transitions:
        return ()
    if stats is None:
        stats = tracker.all_stats()
    # A byte that never changed is no guess, alone or as the top of a pair (T-1093):
    # from the tracker's own statistics only the bytes that moved are gone through,
    # and the rest are never built.
    looked = stats.moved() if isinstance(stats, AllStats) else stats
    out: list[Candidate] = []
    taken: set[tuple[str, int]] = set()
    for (region, offset), st in sorted(looked.items()):
        if (region, offset) in taken:
            continue
        upper = looked.get((region, offset + 1))
        if upper is not None and (region, offset + 1) not in taken and _is_pair(st, upper):
            kind, evidence = _classify_pair(st, upper)
            out.append(Candidate(region, offset, Encoding.U16LE, kind, evidence, st.changes))
            taken.update({(region, offset), (region, offset + 1)})
            continue
        single = _classify_single(st)
        if single is None:
            continue
        kind, evidence = single
        by_one = st.downs > 0 and one_at_a_time(st)
        out.append(Candidate(region, offset, Encoding.U8, kind, evidence, st.changes, by_one))
        taken.add((region, offset))
    return tuple(out)


def propose_candidates(
    knowledge: Knowledge, candidates: tuple[Candidate, ...]
) -> tuple[Variable, ...]:
    """Add candidates the knowledge has no opinion about yet. Returns what was added.

    A location already covered by any variable, confirmed, rejected or
    merely proposed, is left alone: the discovery engine never argues with
    a person and never duplicates itself.
    """
    # Every byte a variable spans, looked up once per candidate byte (T-951): the
    # old check compared each candidate with every variable, a million pairs a
    # review at the user's scale, and took the review over a second.
    covered = _covered_bytes(knowledge)
    added: list[Variable] = []
    for c in candidates:
        span = [(c.region, c.offset + i) for i in range(c.width)]
        if any(byte in covered for byte in span):
            continue
        added.append(
            knowledge.propose(
                c.region,
                c.offset,
                encoding=c.encoding,
                kind=c.kind,
                evidence=c.evidence,
                judged=c.changes,
            )
        )
        covered.update(span)  # a candidate added here blocks the next one over it
    return tuple(added)


DIGITS = "digits"  # evidence: a number held one decimal digit a byte (T-1136)
DIGITS_WEIGHT = 3.0  # with "mostly-up" and "in-jumps", ahead of any score guess a byte alone makes

DIGIT_VALUES = 16  # values a run of digits must have held before it is taken for the score
# ... or this many, where every rise was a round sum (T-1146): a score that stores the
# nought the screen shows last rises only so, and goes that start from the same spot
# pass the same few values go after go (0, 500, 1000 ...).
ROUND_VALUES = 5
STRAY_SHARE = 4  # of a score's falls, at most one in this many may land anywhere but nought
# Of its rises, fewer than one in this many may be one no sum makes (T-1150): a digit
# went down and the one above it did not change. A look caught while the game was still
# writing the digits can show one; bytes side by side that are no number show many.
UNCARRIED_SHARE = 8


def digit_score(stats: NumberStats, nought: bool = False) -> tuple[Evidence, ...] | None:
    """The evidence that a run of digits holds the score, or None (T-1136).

    Asked, as of a score held in one byte (T-1130): at least ``ROUND_LEAST`` rises,
    and every byte a digit at every look; at least ``DIGIT_VALUES`` values, because
    a run the AI takes for the score puts its other guesses there aside, and a
    flag next to a byte that counts makes a two-digit number of a few values, though
    ``ROUND_VALUES`` are enough for a run whose lowest digit is a stored nought
    (``nought``) and whose every rise was round (T-1146: the four scores found on
    Boss's PC all store the last 0 the screen shows, and goes from the same spot pass
    the same few values); at
    most one fall for each two rises (a score falls only when a game starts again),
    and those falls back to nought, as a new game's score is: one fall in
    ``STRAY_SHARE`` (and one in all) may land elsewhere. Lanes, speeds and lives side
    by side read as a number that falls to all sorts (the toy racer); fewer than one
    rise in ``IN_A_ROW_ONE_IN`` straight after another (points come a sum at a time,
    in up to ``WRITTEN_OVER`` parts; a clock counts look after look; T-1156); and no
    rise that no sum makes, a digit gone down with the one above it unchanged, but
    one in ``UNCARRIED_SHARE`` (T-1150: on Boss's PC the runs taken in Bomberman that
    were not its score were small counters and a map row side by side, 1,121,310 then
    11,121,110). Every rise round adds the round-rises
    evidence.
    """
    seen = stats.ups - stats.ups_unseen  # from one step to the next (T-1281)
    round_only = nought and stats.ups > 0 and stats.round_rises == stats.ups
    if (
        seen < ROUND_LEAST
        or len(stats.distinct) < (ROUND_VALUES if round_only else DIGIT_VALUES)
        or stats.broken
        or stats.uncarried > stats.ups // UNCARRIED_SHARE
        or stats.stray_falls > max(1, stats.downs // STRAY_SHARE)
        or 2 * stats.downs > stats.ups
        or IN_A_ROW_ONE_IN * stats.rises_in_a_row >= seen
    ):
        return None
    out = [
        Evidence(
            DIGITS, "Held as decimal digits, one a byte, as a score shows on screen.", DIGITS_WEIGHT
        ),
        Evidence("mostly-up", "Goes up, and down only when a game starts again.", 1.5),
        Evidence("in-jumps", "Goes up a sum at a time, not step after step.", 1.0),
    ]
    if stats.round_rises == stats.ups:
        out.append(
            Evidence(
                ROUND_RISES,
                "Goes up only by round amounts (10, 20, 50, 100 ...), as points are given.",
                1.0,
            )
        )
    return tuple(out)


def digit_candidates(tracker: ChangeTracker) -> tuple[Candidate, ...]:
    """The runs of digits the tracker reads that hold a score (T-1136): of a run read
    both ways round, the way that holds one, highest digit first where both do.

    Not a way round that fell more often than the same digits read the other way
    (T-1147): a score read the wrong way round falls at every carry (240 and 50 is
    290 and 340; read lowest digit first, 420, 920 and 430), and read the right way
    it falls only when a game starts again. On Boss's PC the AI took Arkanoid's score
    the wrong way round, and in Balloon Fight's memory the wrong way round fell twice
    where the right way never did. A twin with a byte that was no digit says nothing.
    """
    numbers = tracker.digit_numbers()
    found: dict[tuple[str, int, int], Candidate] = {}
    for run, stats in sorted(
        numbers,
        key=lambda item: (item[0].region, item[0].start, not item[0].high_first),
    ):
        evidence = digit_score(stats, run.nought)
        if evidence is None:
            continue
        if any(
            twin.twin_of(run) and not other.broken and other.downs < stats.downs
            for twin, other in numbers
        ):
            continue  # the same digits read the other way round are the steadier number
        key = (run.region, run.start, run.length)
        if any(
            c.region == run.region
            and c.offset < run.start + run.length
            and run.start < c.offset + c.width
            for c in found.values()
        ):
            continue  # one number to a place: the first way round that holds one
        found[key] = Candidate(
            run.region,
            run.start,
            run.encoding,
            VariableKind.SCORE,
            evidence,
            stats.changes,
            length=run.length,
        )
    return tuple(found.values())


def _give_way(knowledge: Knowledge, over: Sequence[Variable]) -> None:
    """Take ``over`` out of the knowledge, with the links to them no person had a say
    in: guesses that were a part of a number the AI now reads whole."""
    ids = {v.id for v in over}
    for rel in knowledge.relationships():
        if rel.confirmed or rel.rejected:
            continue
        if any(key.split(":", 1)[-1] in ids for key in (rel.cause, rel.effect)):
            knowledge.remove_relationship(rel.id)
    for v in over:
        knowledge.remove(v.id)


def adopt_digit_scores(
    knowledge: Knowledge, candidates: tuple[Candidate, ...], keep: frozenset[str] = frozenset()
) -> tuple[tuple[Variable, ...], tuple[Variable, ...]]:
    """Take each run of digits that holds a score as a score guess (T-1136). The AI's
    own guesses of single digits over its bytes give way to it: a digit of the score
    is no value of its own. A guess a person had a say in (confirmed, named, rejected,
    or in ``keep``: one a person's reward watches) stands, and the run is not taken.
    Returns the guesses added and those that gave way."""
    added: list[Variable] = []
    dropped: list[Variable] = []
    for c in candidates:
        if any(
            v.region == c.region
            and v.offset == c.offset
            and v.encoding is c.encoding
            and v.width == c.width
            for v in knowledge
        ):
            continue  # already a guess
        over = [
            v
            for v in knowledge
            if v.region == c.region
            and v.offset < c.offset + c.width
            and c.offset < v.offset + v.width
        ]
        if any(v.confirmed or v.rejected or v.name or v.id in keep for v in over):
            continue
        _give_way(knowledge, over)
        dropped.extend(over)
        added.append(
            knowledge.propose(
                c.region,
                c.offset,
                encoding=c.encoding,
                kind=c.kind,
                evidence=c.evidence,
                judged=c.changes,
                length=c.length,
            )
        )
    return tuple(added), tuple(dropped)


# The evidence kinds the classifier itself writes; a rethought guess loses these and
# takes the fresh ones, keeping what other findings attached (T-916).
CLASSIFIER_KINDS = frozenset(
    {
        "16-bit",
        "both-ways",
        "changes",
        "every-frame",
        "few-values",
        "frequent",
        "irregular",
        "many-values",
        "monotonic",
        "mostly-down",
        "mostly-up",
        "rare",
        ROUND_RISES,
        "two-values",
        "unit-steps",
        "varied-steps",
        MOVER,
    }
)
# Evidence that placed the guess by a person's word ("told", T-901) or by the AI's own
# restart finding ("restarts", T-904): both outrank the statistics, so the guess holds.
HELD_KINDS = frozenset({"told", "restarts"})


def rethink_candidates(
    knowledge: Knowledge,
    candidates: tuple[Candidate, ...],
    keep: frozenset[str] = frozenset(),
) -> tuple[Variable, ...]:
    """Change the AI's mind about its own guesses whose statistics now say another kind.

    A byte is judged at the first review after it changes, often on a handful of
    changes: on the user's game an enemy slot became "a speed" on five values and
    stayed so for 77 goes, so the mover rule never ran on it (T-916). At every
    review a guess the AI made itself takes the classifier's current kind when
    that differs, with the classifier's fresh evidence; evidence other findings
    attached (the input link, "played", the long look's) is kept and the old
    kind's zero-weight doubts go. A life count that moves only by one, and
    seldom, is not rethought when it stops being mostly down (T-1101): a game
    that hands lives out to a player who keeps them. Nor does a guess of
    another kind become a flag, dropped or not (T-1258): a flag is a byte of two
    values, every other kind is found on three or more, and the values seen only
    grow within a session. So such a verdict comes early in a later session, which
    counts from nothing (T-926): on Boss's PC the real count of lives, which the game
    had borne out six times of six, became a flag at the first life lost of the next
    session. A person's word is never
    argued with: a confirmed, named or person-rejected guess holds, as does one
    placed by a person's "I just …" or by the restart finding, and a position
    the input link found. A guess the AI dropped stays dropped while the classifier
    repeats the kind it dropped, and comes back as the other kind. The same
    kind for other reasons counts as another verdict (T-922): a position by
    the climbing rule and one by the mover rule share a kind, but only the
    second is "something moving" to the brain. A guess is rethought only
    once the byte has changed at least twice as often as when it was last
    judged (T-917): on the user's game a byte on the edge of a rule flipped
    kind at every review, and with it the brain's seats; doubling bounds the
    rethinks of a byte to a handful over a session and lets each verdict
    rest on twice the evidence of the last. A guess of an earlier session waits
    until this one has seen its byte change as often as it had when the guess was
    judged there, ``EARLIER_AT_MOST`` times at the most (T-1259): the counts start
    from nothing at every connection, and on two or three rises any score is a
    value that takes few values and jumps. A guess with no record (an older
    file, a planted guess) is rethought on the first differing verdict.

    A score guess of two bytes counting together whose low byte the classifier
    now judges alone takes the one-byte verdict (T-1131): on Airstriker such
    guesses, found early as "only goes up", had since gone down as often as up,
    and the stale verdicts kept their seats and were paid as the score.

    A score guess of one byte whose byte above now takes what it carries takes the
    two-byte verdict (T-1163): on Airstriker the score row's guess was the low byte
    of the game's score, 20 points a kill took it round after twelve kills, and a
    rise pays only past the go's best, so every go paid twelve rises and no more.
    It grows at the first review that judges the two bytes one number, without the
    wait for its changes to double: the way back (T-1131) still waits, which bounds
    a byte on the edge of the rule. Its id is kept, so the rows and seats that
    follow it still do. A one-byte guess of the AI's own on the byte above gives way
    with its unconfirmed links, as a digit of a run of digits does (T-1136); where a
    person had a say in a guess there (confirmed, named, rejected by them, or in
    ``keep``: one a reward watches), or a wider number starts there, nothing grows.
    Returns the variables whose kind or width changed.
    """
    at: dict[tuple[str, int, Encoding], Variable] = {
        (v.region, v.offset, v.encoding): v for v in knowledge
    }
    changed: list[Variable] = []
    for c in candidates:
        v = at.get((c.region, c.offset, c.encoding))
        above: list[Variable] | None = None  # set where a one-byte score grows (T-1163)
        if v is None and c.encoding is Encoding.U8:
            # A score of two bytes whose low byte is judged alone now (T-1131).
            v = at.get((c.region, c.offset, Encoding.U16LE))
            if v is None or v.kind is not VariableKind.SCORE:
                continue
        elif v is None and c.encoding is Encoding.U16LE:
            # A score of one byte whose byte above now takes what it carries (T-1163).
            v = at.get((c.region, c.offset, Encoding.U8))
            if v is None or v.kind is not VariableKind.SCORE or not _rethinkable(v):
                continue
            above = _above(knowledge, v, keep)
            if above is None:
                continue
        if v is None or not _rethinkable(v):
            continue
        if above is None and c.changes < max(2 * v.judged, min(v.earlier, EARLIER_AT_MOST)):
            continue
        if c.kind is VariableKind.FLAG and v.kind not in (VariableKind.FLAG, VariableKind.UNKNOWN):
            # Two values seen this session, of a byte that had shown more in one before
            # (T-1258): it is early, and no other verdict.
            continue
        if above is None and v.kind is c.kind and _reasons(v.evidence) == _reasons(c.evidence):
            continue  # the same verdict for the same reasons: nothing to rethink
        if (
            v.kind is VariableKind.LIVES
            and c.kind is not VariableKind.LIVES
            and not v.rejected
            and c.by_one
        ):
            # A life count the AI has stopped losing, in a game that hands lives out
            # (T-1101): the classifier wants a life count mostly down, and a good
            # player's is not. It stays what it was found as.
            continue
        if above:
            _give_way(knowledge, above)
            for gone in above:
                at.pop((gone.region, gone.offset, gone.encoding), None)
        changed.append(_take(knowledge, v, c))
    return tuple(changed)


def _above(knowledge: Knowledge, v: Variable, keep: frozenset[str]) -> list[Variable] | None:
    """The guesses on the byte above the one-byte guess ``v`` that give way when it
    grows into two bytes (T-1163): one-byte guesses of the AI's own. None where one
    there stands: a person had a say in it, a reward watches it (``keep``), or it is
    a wider number of its own."""
    high = v.offset + 1
    over = [
        o
        for o in knowledge
        if o.id != v.id and o.region == v.region and o.offset <= high < o.offset + o.width
    ]
    for o in over:
        mine = not (o.confirmed or o.name or o.id in keep or (o.rejected and not rejected_by_ai(o)))
        if not mine or o.width != 1:
            return None
    return over


def _take(knowledge: Knowledge, v: Variable, c: Candidate) -> Variable:
    """``v`` with the classifier's verdict ``c``: its kind, width and evidence, and the
    evidence other findings attached (T-916)."""
    kept = tuple(e for e in v.evidence if e.kind not in CLASSIFIER_KINDS and e.weight > 0)
    return knowledge.update(
        v.id,
        kind=c.kind,
        encoding=c.encoding,
        rejected=False,
        evidence=(*c.evidence, *kept),
        judged=c.changes,
        earlier=0,
    )


def _reasons(evidence: tuple[Evidence, ...]) -> frozenset[str]:
    """The classifier's grounds for a verdict (T-922): a position by the climbing rule
    and one by the mover rule share a kind but not a meaning."""
    return frozenset(e.kind for e in evidence if e.kind in CLASSIFIER_KINDS)


def _rethinkable(v: Variable) -> bool:
    if v.confirmed or v.name or (v.rejected and not rejected_by_ai(v)):
        return False
    kinds = {e.kind for e in v.evidence}
    if kinds & HELD_KINDS:
        return False
    return not (v.kind is VariableKind.POSITION and INPUT_LINKED in kinds)


def _covered_bytes(knowledge: Knowledge) -> set[tuple[str, int]]:
    """Every (region, offset) some variable, confirmed, rejected or proposed, spans."""
    covered: set[tuple[str, int]] = set()
    for v in knowledge:
        covered.update((v.region, v.offset + i) for i in range(v.width))
    return covered


__all__ = [
    "BIG_FALLS",
    "BOUNCE_UPS",
    "CLASSIFIER_KINDS",
    "DIGITS",
    "DIGITS_WEIGHT",
    "EARLIER_AT_MOST",
    "FALLS_BY_MORE",
    "FEW_VALUES",
    "HELD_KINDS",
    "LIVES_SAMPLES",
    "LOOK_ONE_IN",
    "MIN_TRANSITIONS",
    "MOVER",
    "NOISE_RATE",
    "RARE_RATE",
    "SELDOM",
    "SMALL_HOP",
    "Candidate",
    "adopt_digit_scores",
    "clock_top",
    "digit_candidates",
    "digit_score",
    "find_candidates",
    "flag_doubt",
    "lives_bounce",
    "lives_busy",
    "lives_doubt",
    "next_to_each_other",
    "odd_falls_fit_their_look",
    "one_at_a_time",
    "progress_doubt",
    "propose_candidates",
    "rethink_candidates",
    "steps_by_one",
]
