"""The knowledge model: what the app believes about a game, and how sure it is.

DESIGN.md §3.5 and §3.6 drive the shape of this module:

* every belief carries a :class:`Confidence`, and ``CONFIRMED`` can only be
  reached by a person confirming it (the system never pretends);
* beliefs carry their :class:`Evidence` so a child can see *why* the app
  thinks a byte is the score;
* knowledge is plain data that round-trips through JSON, so it can be saved,
  edited, exported and shared without any pre-built game profile.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

from retro_ai_lab.core import ConfigurationError

if TYPE_CHECKING:
    from retro_ai_lab.observation.memory import MemorySnapshot
    from retro_ai_lab.understanding.player import PlayerFinding

BELIEVED_PER_KIND = 16  # the most guesses of one kind the AI acts on at once (T-850)
OFFERED_PER_KIND = 1  # guesses of one kind offered as rewards and steps (T-858) ...
OFFERED_MANY = 3  # ... except progress values and switches: a level, a checkpoint and a lap
SCHEMA_VERSION = 2  # 2: relationships added (older files load fine)
# The diagonal check that answered (T-1206): a "no" from an older one (T-1200 saved
# Smash T.V. as having none, wrongly) is asked again.
DIAGONALS_CHECK = 3  # 3: a drift is no answer (T-1209)


class Confidence(Enum):
    UNKNOWN = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CONFIRMED = 4

    @property
    def label(self) -> str:
        return self.name.capitalize()

    def __lt__(self, other: Confidence) -> bool:
        return self.value < other.value

    def __le__(self, other: Confidence) -> bool:
        return self.value <= other.value


# Evidence weight needed to reach each automatic level. CONFIRMED is never
# reached automatically, whatever the weight.
THRESHOLDS: tuple[tuple[float, Confidence], ...] = (
    (6.0, Confidence.HIGH),
    (3.0, Confidence.MEDIUM),
    (1.0, Confidence.LOW),
)


def belief_rank(
    v: Variable, counting: bool = False
) -> tuple[bool, bool, bool, bool, int, int, float, bool, float, bool, str, int]:
    """Sort key for the guesses the AI acts on: the most trusted first (T-850, T-908).

    Confirmed first, then by confidence, then by evidence weight, then by
    address. :meth:`Knowledge.believed` seats guesses in this order, the state
    encoder fills the brain's slots in it, and :meth:`Knowledge.best` is the first
    of a kind in it (T-1113).

    A life count is lost by play, not by holding a button: a lives guess that
    changes when a button is held (a shot count, a fire button's timer) comes after
    every lives guess that does not, whatever its confidence (T-1113: on Boss's PC
    the fire button's bytes outranked Smash T.V.'s life count). So is a score (T-1135):
    a score guess that changes when a button is held (a shot count) comes after every
    score guess that does not (on Boss's PC the score row paid each rise of a value
    the fire buttons moved in every button experiment, Smash T.V.'s ram[639]). Among
    lives guesses
    otherwise alike, the one that moved the fewest times a step while the AI played
    comes first, one never seen to move last: a life goes a few times a go, the
    timers and hit counters that look like one move more (Kung Fu's count moved
    once or twice a go, the guess that took its seat three to five times).

    A score held as decimal digits, one a byte, comes before every score guess that is
    not, whatever their evidence, and before a byte's guess moved by a button (T-1147):
    the screen shows the score so, and the digits finder takes a run only where it
    behaves like a score. A byte's guess gathers evidence go after go ("played" each go
    it moved, "third value", "same places"); on Boss's PC Balloon Fight's real score
    (digits at ram[2..9], weight 7.0) gave its seat to a byte at ram[90] (8.5) 97
    seconds after it was found, and was paid no more. A shooter's score rises when the
    fire button is held, so the button rule after it does not put it back.

    Then, among lives guesses, what the game said of the controls at their falls
    (T-1117, :func:`control_rank`): one that mostly fell as the controls went and
    came back first, whatever its confidence, and one that mostly fell while the
    player could still play after every one not asked about.

    The guess lives lost (or health) are counted on is marked (T-1174, ``COUNTED_ON``),
    and keeps its place against a guess no better: among lives and health guesses alike
    in all the above, its rate of moving counts as half, and it comes before an unmarked
    one that the address alone would put first. On Boss's PC 11 of 24 changes of the
    value lives were counted on were made by those last parts (4.1 against 5.0 times in
    1000 steps; the address), and each throws away the lives counted so far in the go.

    While lives are counted on one of the guesses compared (``counting``, which
    :func:`rank_among` finds out), the controls are read by clear verdicts only
    (T-1176, :func:`control_place`): one answer more or less is no finding, and the
    count holds its place until the game clearly says more for another.

    A lives guess seen to fall by more than one at once in ``JUMPS_SAY`` goes or more
    (T-1202, ``FELL_AT_ONCE``) comes after every lives guess seen so fewer times, just
    after the button rule and before what the controls said: a count of lives falls by
    one. A go sets such a guess aside for the rest of it (T-1125); on Boss's PC
    Bubble Bobble's ram[1032] was set aside so in every go from 2 to 12, and was counted
    on again at the start of each next one.

    And before the rate of moving, the guess counted on whose falls the game has said
    came as the controls went more often than in play (T-1190, :func:`_held_by_falls`)
    comes before one that is not: on Boss's PC Balloon Fight's real count (2 of 2 such
    falls) gave its place to a value that moved once a go and that the game had said
    nothing of, "less than half as often", and most goes after it played on through a
    game over without seeing it.
    """
    lives = v.kind is VariableKind.LIVES
    moved = played_rate(v) if lives else None
    counted = counted_on(v)
    if moved is not None and counted:
        moved /= 2
    score = v.kind is VariableKind.SCORE
    held = lives or score  # earned by play, not by a button
    return (
        not v.confirmed,
        score and v.encoding not in DIGIT_ENCODINGS,
        held and any(e.kind == INPUT_LINKED for e in v.evidence),
        lives and _jumps(v) >= JUMPS_SAY,
        (control_place(v) if counting else control_rank(v)) if lives else 1,
        -v.confidence.value,
        -sum(e.weight for e in v.evidence),
        not _held_by_falls(v),
        (float("inf") if moved is None else moved) if lives else 0.0,
        not counted,
        v.region,
        v.offset,
    )


FELL_AT_ONCE = "fell-at-once"  # evidence: it fell by more than one in one step (T-1202)
JUMPS_SAY = 2  # goes in which a lives guess fell so, at which it comes after the others


def fell_at_once_words(before: int, after: int) -> str:
    """The words of a "fell at once" line."""
    return f"Fell from {before} to {after} in one step."


def _jumps(v: Variable) -> int:
    """Goes in which this guess fell by more than one at once (T-1202): a go tells it
    once at most."""
    return sum(e.kind == FELL_AT_ONCE for e in v.evidence)


def _held_by_falls(v: Variable) -> bool:
    """Whether lives are counted on this guess and the game has said more of its falls
    came as the controls went than while the player could still play (T-1190)."""
    if not counted_on(v):
        return False
    lost = sum(e.kind == LOST_CONTROL for e in v.evidence)
    return lost > sum(e.kind == PLAYED_ON for e in v.evidence)


COUNTED_ON = "counted-on"  # evidence: lives lost (or health) are counted on this guess (T-1174)
COUNTED_ON_WORDS = "The AI counts lives lost on it."


def counted_on(v: Variable) -> bool:
    """Whether this is the guess of its kind that lives lost are counted on (T-1174)."""
    return v.kind in COUNTED_KINDS and any(e.kind == COUNTED_ON for e in v.evidence)


def _controls_said(v: Variable) -> str:
    lost = sum(e.kind == LOST_CONTROL for e in v.evidence)
    asked = lost + sum(e.kind == PLAYED_ON for e in v.evidence)
    return f"{lost} of {asked}"


def _rate_said(v: Variable) -> str:
    moved = played_rate(v)
    return "never seen to move" if moved is None else f"{1000 * moved:.1f} times in 1000 steps"


def why_ahead(first: Variable, second: Variable) -> str:
    """In plain words, the first part of :func:`belief_rank` in which ``first`` comes
    before ``second``, with the figures of both (T-1173); "" where it does not come
    before it. For the log: on Boss's PC the value lives were counted on changed 37
    times in six games' runs, and no line said which part of the order moved it."""
    rank = rank_among((first, second))
    ahead, behind = rank(first), rank(second)
    if ahead >= behind:
        return ""
    part = next(i for i, (a, b) in enumerate(zip(ahead, behind, strict=True)) if a != b)
    if part == 0:
        return "you confirmed it"
    if part == 1:
        return "it is held as decimal digits, as a score is shown"
    if part == 2:
        return "a button moves the other when it is held, and does not move this one"
    if part == 3:
        return (
            f"the other fell by more than one at once in {_jumps(second)} goes, and a "
            "count of lives falls by one"
        )
    if part == 4:
        figures = (
            f"{_controls_said(first)} of its falls asked about came as the controls went, "
            f"against {_controls_said(second)}"
        )
        if counted_on(second) and ahead[4] == 0:
            return (
                "the game clearly said more for it than for the one counted on when asked "
                f"about the controls: {figures}"
            )
        if counted_on(second):
            return (
                "the game clearly said against the one counted on when asked about the "
                f"controls: {figures}"
            )
        return f"the game said more for it when asked about the controls: {figures}"
    if part == 5:
        return f"the AI is surer of it ({first.confidence.label} against {second.confidence.label})"
    if part == 6:
        return (
            f"it has more evidence ({sum(e.weight for e in first.evidence):.1f} against "
            f"{sum(e.weight for e in second.evidence):.1f})"
        )
    if part == 7:
        return (
            "lives are counted on it, and the game said more of its falls came as the "
            f"controls went than in play ({_controls_said(first)}), as it has not of the "
            f"other ({_controls_said(second)})"
        )
    if part == 8:
        rates = f"({_rate_said(first)} against {_rate_said(second)})"
        if counted_on(first):
            return (
                "lives are counted on it already, and the other did not move less than "
                f"half as often {rates}"
            )
        if counted_on(second):
            return f"it moved less than half as often as the one counted on {rates}"
        return f"it moved less often while the AI played {rates}"
    if part == 9:
        return "it is the one counted on already, and the two are otherwise alike"
    return "the two are alike, and it comes first in the game's memory"


LOST_CONTROL = "lost-control"  # evidence: it fell as the controls went and came back (T-1117)
PLAYED_ON = "played-on"  # evidence: it fell while the player could still play (T-1117)
PLAYED_ON_WORDS = "Fell while the player could still play."


def lost_control_words(back_after: int) -> str:
    """The words of a "lost control" line: when the controls came back after the fall."""
    return f"Fell as the controls went; they came back {back_after} steps after."


def control_rank(v: Variable) -> int:
    """What the game said of the controls at this guess's falls (T-1117): 0 where more
    of its falls came as the controls went and came back than while the player could
    still play, 2 where fewer, 1 where as many (none asked about included)."""
    lost = sum(e.kind == LOST_CONTROL for e in v.evidence)
    on = sum(e.kind == PLAYED_ON for e in v.evidence)
    return 0 if lost > on else (2 if on > lost else 1)


CONTROL_CLEAR = 3  # answers more one way than the other that make a clear verdict (T-1176)


def control_place(v: Variable) -> int:
    """What the game said of the controls at a lives guess's falls, read while lives
    are counted on one of the guesses compared (T-1176): 0 where the game clearly said
    more for it (``CONTROL_CLEAR`` more falls as the controls went than while the
    player could still play), 2 where it said more against it, 1 otherwise. For the
    guess counted on (``COUNTED_ON``) "against" must be as clear: it stays at 1 until
    then. :func:`control_rank` is the reading where nothing is counted on yet.

    The answers come one at a time, and one more or less is no finding. On Boss's PC
    Bomberman's life count gave way 12 times in six goes as a rival's answers went
    1 of 1, 1 of 2, 3 of 6 against its own 0 of 1 and 2 of 6, and came back each time;
    in three more games one answer moved the count to a guess dropped soon after.
    Each change throws away the go's count."""
    lost = sum(e.kind == LOST_CONTROL for e in v.evidence)
    on = sum(e.kind == PLAYED_ON for e in v.evidence)
    if lost - on >= CONTROL_CLEAR:
        return 0
    against = on - lost >= CONTROL_CLEAR if counted_on(v) else on > lost
    return 2 if against else 1


def rank_among(variables: Iterable[Variable]) -> Callable[[Variable], tuple[Any, ...]]:
    """:func:`belief_rank` as a sort key for these guesses together (T-1176): where
    lives are counted on one of them, the controls are read by clear verdicts only."""
    counting = any(v.kind is VariableKind.LIVES and counted_on(v) for v in variables)
    return lambda v: belief_rank(v, counting)


PLAYED = "played"  # evidence: the byte moved a few times in a go the AI played (T-870)
_PLAYED_LINE = re.compile(r"Moved (\d+) times in a go of (\d+) steps\.")


def played_words(moved: int, steps: int) -> str:
    """The words of a "played" line: how often the byte moved in a go of how many steps."""
    return f"Moved {moved} times in a go of {steps} steps."


def played_rate(v: Variable) -> float | None:
    """How often the guess moved a step in the goes it was credited for (T-1113);
    None if it never was. Only "played" lines in their own words are read."""
    moved = steps = 0
    for e in v.evidence:
        if e.kind != PLAYED:
            continue
        line = _PLAYED_LINE.fullmatch(e.detail)
        if line is None:
            continue
        moved += int(line.group(1))
        steps += int(line.group(2))
    return moved / steps if steps else None


def confidence_from_evidence(weights: Iterable[float]) -> Confidence:
    """Map accumulated evidence weight to a confidence level (never CONFIRMED)."""
    total = 0.0
    for w in weights:
        if w < 0:
            raise ConfigurationError("Evidence weight must not be negative.")
        total += w
    for needed, level in THRESHOLDS:
        if total >= needed:
            return level
    return Confidence.UNKNOWN


MAX_DIGITS = 8  # the most decimal digits a value holds (a score of 99,999,999)
MAX_BINARY = 4  # the most bytes a binary or packed-BCD value holds (the same number)


class Encoding(Enum):
    U8 = "u8"
    S8 = "s8"
    U16LE = "u16le"
    U16BE = "u16be"
    BCD = "bcd"  # one decimal digit per nibble, one byte
    FLAG = "flag"  # 0 / non-zero
    # Sized layouts (T-941): the variable's own ``length`` says how many bytes.
    UINT_LE = "uint_le"  # binary, low byte first
    UINT_BE = "uint_be"  # binary, high byte first
    BCD_LE = "bcd_le"  # packed decimal, two digits a byte, lowest pair first
    BCD_BE = "bcd_be"  # packed decimal, highest pair first
    DIGITS_LE = "digits_le"  # one decimal digit per byte, lowest digit first
    DIGITS_BE = "digits_be"  # one decimal digit per byte, highest first (as it reads on screen)

    @property
    def sized(self) -> bool:
        """Whether the variable's ``length`` sets how many bytes this takes (T-941)."""
        return self in _SIZED

    @property
    def width(self) -> int:
        """Bytes taken; 0 for a sized layout, whose variable says."""
        if self.sized:
            return 0
        return 2 if self in (Encoding.U16LE, Encoding.U16BE) else 1

    @property
    def max_length(self) -> int:
        if self in (Encoding.DIGITS_LE, Encoding.DIGITS_BE):
            return MAX_DIGITS
        return MAX_BINARY if self.sized else self.width

    def most(self, length: int = 0) -> int | None:
        """The most a value held this way can read (T-1053): every bit set for a binary
        layout, every digit a nine for a decimal one. ``length`` is the bytes (or digits)
        of a sized layout. None for a signed byte, which reads below nought as it is,
        and for a flag, which is no number."""
        if self in (Encoding.S8, Encoding.FLAG):
            return None
        n = self.width or length
        if self in (Encoding.DIGITS_LE, Encoding.DIGITS_BE):
            return int(10**n - 1)
        if self in (Encoding.BCD, Encoding.BCD_LE, Encoding.BCD_BE):
            return int(100**n - 1)
        return int(256**n - 1)

    def describe(self, length: int) -> str:
        """How a value is held, in plain words: "1 byte", "6 digits", "2 bytes, low first"."""
        if self in (Encoding.DIGITS_LE, Encoding.DIGITS_BE):
            order = "highest first" if self is Encoding.DIGITS_BE else "lowest first"
            return f"{length} digit{'s' if length != 1 else ''}, {order}"
        if self in (Encoding.BCD, Encoding.BCD_LE, Encoding.BCD_BE):
            n = 1 if self is Encoding.BCD else length
            text = f"packed decimal, {n} byte{'s' if n != 1 else ''}"
            if n > 1:
                text += ", high first" if self is Encoding.BCD_BE else ", low first"
            return text
        n = self.width or length
        if n == 1:
            return "1 byte" if self is not Encoding.FLAG else "1 byte (on or off)"
        order = "high first" if self in (Encoding.U16BE, Encoding.UINT_BE) else "low first"
        return f"{n} bytes, {order}"


# One decimal digit a byte, either way round (T-1147: such a score is seated first).
DIGIT_ENCODINGS = frozenset({Encoding.DIGITS_LE, Encoding.DIGITS_BE})

_SIZED = frozenset(
    {
        Encoding.UINT_LE,
        Encoding.UINT_BE,
        Encoding.BCD_LE,
        Encoding.BCD_BE,
        Encoding.DIGITS_LE,
        Encoding.DIGITS_BE,
    }
)


class VariableKind(Enum):
    UNKNOWN = "unknown"
    COUNTER = "counter"  # goes up as the game goes on (frame counter, timer)
    SCORE = "score"
    HEALTH = "health"
    LIVES = "lives"
    POSITION = "position"
    SPEED = "speed"
    PROGRESS = "progress"  # level, lap, checkpoint, quest step
    FLAG = "flag"  # game over, paused, in menu
    INPUT = "input"  # a mirror of the controller itself, not game state

    @property
    def label(self) -> str:
        return self.value.replace("_", " ").capitalize()


# The kinds lives lost are counted on, one guess of each (T-1174).
COUNTED_KINDS = (VariableKind.LIVES, VariableKind.HEALTH)


@dataclass(frozen=True, slots=True)
class Evidence:
    """One observation that supports (or weakens) a belief."""

    kind: str  # short machine tag, e.g. "monotonic", "input-linked", "user"
    detail: str  # plain words for the UI
    weight: float = 1.0
    frame: int | None = None

    def __post_init__(self) -> None:
        if not self.kind or not isinstance(self.kind, str):
            raise ConfigurationError("Evidence needs a kind.")
        if self.weight < 0:
            raise ConfigurationError("Evidence weight must not be negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "detail": self.detail,
            "weight": self.weight,
            "frame": self.frame,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Evidence:
        try:
            return cls(
                data["kind"], data.get("detail", ""), data.get("weight", 1.0), data.get("frame")
            )
        except (KeyError, TypeError) as exc:
            raise ConfigurationError(f"Bad evidence: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Variable:
    """A memory location the app believes means something."""

    id: str
    region: str
    offset: int
    encoding: Encoding = Encoding.U8
    kind: VariableKind = VariableKind.UNKNOWN
    name: str = ""
    evidence: tuple[Evidence, ...] = ()
    confirmed: bool = False  # set only by a person
    rejected: bool = False  # a person said "no, that's wrong"
    notes: str = ""
    judged: int = 0  # how many changes of the byte the classifier last judged it on (T-917)
    earlier: int = 0  # ... and in the last session that judged it, if this one hasn't (T-1259)
    length: int = 0  # bytes taken by a sized encoding (T-941); 0 means the encoding's own width
    # Worked out once from the fields above (T-841): the detector, the long look and
    # the suggestion rules read it for every variable on every snapshot.
    confidence: Confidence = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ConfigurationError("Variable needs an id.")
        if not self.region:
            raise ConfigurationError("Variable needs a region.")
        if isinstance(self.offset, bool) or not isinstance(self.offset, int) or self.offset < 0:
            raise ConfigurationError("Variable offset must be a non-negative integer.")
        if self.confirmed and self.rejected:
            raise ConfigurationError("A variable can't be both confirmed and rejected.")
        if isinstance(self.length, bool) or not isinstance(self.length, int) or self.length < 0:
            raise ConfigurationError("Variable length must be a non-negative integer.")
        if self.encoding.sized:
            if not 1 <= self.length <= self.encoding.max_length:
                raise ConfigurationError(
                    f"A {self.encoding.value} value takes 1 to {self.encoding.max_length} bytes, "
                    f"not {self.length}."
                )
        elif self.length not in (0, self.encoding.width):
            raise ConfigurationError(
                f"A {self.encoding.value} value takes {self.encoding.width} byte(s), "
                f"not {self.length}."
            )
        if self.rejected:
            confidence = Confidence.UNKNOWN
        elif self.confirmed:
            confidence = Confidence.CONFIRMED
        else:
            confidence = confidence_from_evidence(e.weight for e in self.evidence)
        object.__setattr__(self, "confidence", confidence)

    @property
    def width(self) -> int:
        return self.length if self.encoding.sized else self.encoding.width

    @property
    def most(self) -> int | None:
        """The most this value can read, None where its layout has none (T-1053)."""
        return self.encoding.most(self.length)

    @property
    def address(self) -> str:
        """Where it is: ``ram[12]``, or ``ram[2013..2018]`` over several bytes (T-941)."""
        return address_text(self.region, self.offset, self.width)

    @property
    def held_as(self) -> str:
        """How the bytes hold the number, in plain words (T-941)."""
        return self.encoding.describe(self.width)

    @property
    def display_name(self) -> str:
        return self.name or f"{self.kind.label} at {self.region}[{self.offset}]"

    def decode(self, snapshot: MemorySnapshot) -> int:
        """Read this variable's value out of a snapshot."""
        raw = snapshot.get(self.region, self.offset, self.width)
        return decode(raw, self.encoding)

    def with_evidence(self, *items: Evidence) -> Variable:
        return replace(self, evidence=self.evidence + tuple(items))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "region": self.region,
            "offset": self.offset,
            "encoding": self.encoding.value,
            "kind": self.kind.value,
            "name": self.name,
            "evidence": [e.to_dict() for e in self.evidence],
            "confirmed": self.confirmed,
            "rejected": self.rejected,
            "notes": self.notes,
            "judged": self.judged,
            "earlier": self.earlier,
            "length": self.length,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Variable:
        try:
            return cls(
                id=data["id"],
                region=data["region"],
                offset=data["offset"],
                encoding=Encoding(data.get("encoding", "u8")),
                kind=VariableKind(data.get("kind", "unknown")),
                name=data.get("name", ""),
                evidence=tuple(Evidence.from_dict(e) for e in data.get("evidence", [])),
                confirmed=bool(data.get("confirmed", False)),
                rejected=bool(data.get("rejected", False)),
                notes=data.get("notes", ""),
                judged=int(data.get("judged", 0)),
                earlier=int(data.get("earlier", 0)),
                length=int(data.get("length", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Bad variable: {exc}") from exc


def address_text(region: str, offset: int, width: int = 1, *, hex_form: bool = False) -> str:
    """``ram[12]`` or ``ram[2013..2018]``; in hex, ``0x000C`` or ``0x07DD..0x07E2`` (T-941)."""
    last = offset + max(1, width) - 1
    if hex_form:
        return f"0x{offset:04X}" if last == offset else f"0x{offset:04X}..0x{last:04X}"
    inside = f"{offset}" if last == offset else f"{offset}..{last}"
    return f"{region}[{inside}]"


def decode(raw: bytes, encoding: Encoding) -> int:
    if encoding.sized:
        if not 1 <= len(raw) <= encoding.max_length:
            raise ConfigurationError(
                f"{encoding.value} takes 1 to {encoding.max_length} bytes, got {len(raw)}."
            )
        return _decode_sized(raw, encoding)
    if len(raw) != encoding.width:
        raise ConfigurationError(
            f"{encoding.value} needs {encoding.width} byte(s), got {len(raw)}."
        )
    if encoding is Encoding.U8:
        return raw[0]
    if encoding is Encoding.S8:
        return raw[0] - 256 if raw[0] > 127 else raw[0]
    if encoding is Encoding.U16LE:
        return raw[0] | (raw[1] << 8)
    if encoding is Encoding.U16BE:
        return (raw[0] << 8) | raw[1]
    if encoding is Encoding.BCD:
        hi, lo = raw[0] >> 4, raw[0] & 0xF
        if hi > 9 or lo > 9:
            raise ConfigurationError(f"{raw[0]:#04x} is not a BCD byte.")
        return hi * 10 + lo
    return 1 if raw[0] else 0


def _decode_sized(raw: bytes, encoding: Encoding) -> int:
    """Read a value over several bytes (T-941); highest part first after the turn."""
    high_first = (
        raw if encoding in (Encoding.UINT_BE, Encoding.BCD_BE, Encoding.DIGITS_BE) else raw[::-1]
    )
    if encoding in (Encoding.UINT_LE, Encoding.UINT_BE):
        return int.from_bytes(high_first, "big")
    value = 0
    if encoding in (Encoding.BCD_LE, Encoding.BCD_BE):
        for b in high_first:
            hi, lo = b >> 4, b & 0xF
            if hi > 9 or lo > 9:
                raise ConfigurationError(f"{b:#04x} is not a BCD byte.")
            value = value * 100 + hi * 10 + lo
        return value
    for b in high_first:
        if b > 9:
            raise ConfigurationError(f"{b} is not a decimal digit.")
        value = value * 10 + b
    return value


@dataclass(frozen=True, slots=True)
class Relationship:
    """``cause`` tends to be followed by ``effect`` within a few frames.

    Keys are ``"<event kind>:<variable id or *>"`` strings so the model does
    not depend on the event module. ``support`` counts the times the pair
    was seen; ``cause_count`` / ``effect_count`` how often each side
    happened at all, so the rates say how reliable the link is.
    """

    cause: str
    effect: str
    support: int
    cause_count: int
    effect_count: int
    window: int
    confirmed: bool = False
    rejected: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.cause or not self.effect or self.cause == self.effect:
            raise ConfigurationError("A relationship needs two different event keys.")
        if min(self.support, self.cause_count, self.effect_count) < 0 or self.window < 0:
            raise ConfigurationError("Relationship counts must not be negative.")
        if self.support > min(self.cause_count, self.effect_count):
            raise ConfigurationError("support can't exceed either side's count.")
        if self.confirmed and self.rejected:
            raise ConfigurationError("A relationship can't be both confirmed and rejected.")

    @property
    def id(self) -> str:
        return f"{self.cause}->{self.effect}"

    @property
    def follow_rate(self) -> float:
        """How often the cause was followed by the effect."""
        return self.support / self.cause_count if self.cause_count else 0.0

    @property
    def precede_rate(self) -> float:
        """How often the effect was preceded by the cause."""
        return self.support / self.effect_count if self.effect_count else 0.0

    @property
    def confidence(self) -> Confidence:
        if self.rejected:
            return Confidence.UNKNOWN
        if self.confirmed:
            return Confidence.CONFIRMED
        rate = min(self.follow_rate, self.precede_rate)
        if self.support >= 10 and rate >= 0.9:
            return Confidence.HIGH
        if self.support >= 5 and rate >= 0.75:
            return Confidence.MEDIUM
        if self.support >= 2 and rate >= 0.6:
            return Confidence.LOW
        return Confidence.UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause": self.cause,
            "effect": self.effect,
            "support": self.support,
            "cause_count": self.cause_count,
            "effect_count": self.effect_count,
            "window": self.window,
            "confirmed": self.confirmed,
            "rejected": self.rejected,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Relationship:
        try:
            return cls(
                cause=data["cause"],
                effect=data["effect"],
                support=int(data["support"]),
                cause_count=int(data["cause_count"]),
                effect_count=int(data["effect_count"]),
                window=int(data.get("window", 0)),
                confirmed=bool(data.get("confirmed", False)),
                rejected=bool(data.get("rejected", False)),
                notes=data.get("notes", ""),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Bad relationship: {exc}") from exc


OFFERED_MANY_KINDS = frozenset({VariableKind.PROGRESS, VariableKind.FLAG})
# Evidence tags other modules read back (T-911): a position found by its own movement
# (an enemy, a platform) is "something moving" until a button is shown to move it.
INPUT_LINKED = "input-linked"
MOVER = "moves-both-ways"
MOVING_WORD = "Something moving"


def is_mover(v: Variable) -> bool:
    """A position believed from its movement alone, not from the controller (T-911)."""
    kinds = {e.kind for e in v.evidence}
    return v.kind is VariableKind.POSITION and MOVER in kinds and INPUT_LINKED not in kinds


AI = "the AI"  # who a guess the AI drops itself is "rejected by" (T-864, T-916)


def rejected_by_ai(v: Variable) -> bool:
    """Dropped by the AI's own doubts, not by a person; such a guess can be rethought (T-916)."""
    return v.rejected and any(
        e.kind == "user" and e.detail == f"Rejected by {AI}." for e in v.evidence
    )


ROLE_WORDS: dict[VariableKind, str] = {
    VariableKind.SCORE: "Your score",
    VariableKind.LIVES: "a life",
    VariableKind.HEALTH: "Health",
    VariableKind.PROGRESS: "Progress",
    VariableKind.POSITION: "Your position",
    VariableKind.SPEED: "Speed",
    VariableKind.COUNTER: "Timer",
    VariableKind.FLAG: "Something",
    VariableKind.INPUT: "The controller",
    VariableKind.UNKNOWN: "Something",
}
_ORDINALS = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th")


def plain_names(variables: Iterable[Variable]) -> dict[str, str]:
    """Names a kid can read, by variable id (T-858).

    A name a person typed is used as typed. An unnamed guess is called by its role
    ("Your score", "a life", "Progress"); when several unnamed guesses of one kind
    are given, the later ones say which guess they are ("Progress (2nd guess)").
    The order of ``variables`` is the order of the seats.
    """
    out: dict[str, str] = {}
    seen: dict[tuple[VariableKind, bool], int] = {}
    for v in variables:
        if v.name:
            out[v.id] = v.name
            continue
        mover = is_mover(v)
        seat = (v.kind, mover)
        n = seen.get(seat, 0) + 1
        seen[seat] = n
        word = MOVING_WORD if mover else ROLE_WORDS.get(v.kind, "Something")
        ordinal = _ORDINALS[n - 1] if n <= len(_ORDINALS) else f"{n}th"
        out[v.id] = word if n == 1 else f"{word} ({ordinal} guess)"
    return out


class Knowledge:
    """Everything learned about one game. Mutable; persisted as JSON."""

    def __init__(self, game_id: str, *, title: str = "") -> None:
        if not game_id or not isinstance(game_id, str):
            raise ConfigurationError("Knowledge needs a game id.")
        self.game_id = game_id
        self.title = title
        self._variables: dict[str, Variable] = {}
        # (region, offset) -> the ids of the variables that start there, in insertion
        # order (T-953): what `at` reads instead of walking every variable.
        self._at: dict[tuple[str, int], list[str]] = {}
        self._id_floor = 1  # the lowest ``vN`` that might be free (T-957)
        self._relationships: dict[str, Relationship] = {}
        # The relationships that are not rejected and at least LOW, with their level
        # and their place in insertion order (T-952): what the panel, the suggestions
        # and the goals read, kept by every write instead of found by a walk.
        self._confident: dict[str, tuple[Confidence, int, Relationship]] = {}
        self._places: dict[str, int] = {}  # relationship id -> its place in insertion order
        self._next_place = 0
        self._version = 0
        # The guesses `believed` chose, by its arguments, for the version they were
        # chosen at (T-1088): the rewards, the goals and the state ask for them over
        # and over between two writes, and each answer sorted every guess.
        self._believed_at = -1
        self._seated: dict[tuple[Confidence, frozenset[str] | None, int], tuple[Variable, ...]] = {}
        self._ranks: dict[
            tuple[Confidence, frozenset[str] | None], tuple[tuple[int, Variable], ...]
        ] = {}
        self._confident_version = 0  # a confident pair appeared, went or changed level (T-948)
        # Snapshots are observed on the play clock's worker and on the GUI thread
        # (T-818), so the finder may rewrite relationships while a handler on the
        # other thread walks them (T-847). Every walk and every edit takes this.
        self._lock = threading.RLock()
        # The button the AI found gets this game going when it stops listening
        # (a title screen, game over); worked out by experiment, never assumed (T-844).
        self.wake_button: str | None = None
        # Whether holding two directions together moves the player both ways at once,
        # as the game answered (T-1193, T-1194); None until it has.
        self.diagonals: bool | None = None
        # What the game answered about its buttons' shots (T-1213), as
        # ``training.shooting.FireAnswers.to_dict`` gives it; None before any is seen.
        self.fires: dict[str, Any] | None = None
        # Which thing on the screen is the player, found by pressing buttons and
        # watching what moves (T-974); None until the experiment has answered.
        self.player: PlayerFinding | None = None

    # ------------------------------------------------------------ access

    @property
    def version(self) -> int:
        """Goes up on every change to the variables (T-841).

        Anything that keeps a list derived from the variables (the event detector's
        watch list, the long look's) rebuilds it only when this moves. Relationship
        changes don't count: the finder rewrites pairs' rates on most events;
        :attr:`confident_relationships_version` is the number for those.
        """
        return self._version

    @property
    def confident_relationships_version(self) -> int:
        """Goes up when the confident relationships change (T-948).

        That is when a relationship becomes at least LOW or stops being, changes
        level, is confirmed, rejected or removed. A write that only moves a
        pair's counts within its level leaves it alone, so the suggestions can
        ask "did anything I read change?" in one comparison instead of walking
        every relationship twice a step, which cost the user 56 ms of each step.
        """
        return self._confident_version

    def __len__(self) -> int:
        return len(self._variables)

    def __iter__(self) -> Iterator[Variable]:
        with self._lock:
            return iter(tuple(self._variables.values()))

    def __contains__(self, var_id: str) -> bool:
        return var_id in self._variables

    def get(self, var_id: str) -> Variable:
        try:
            return self._variables[var_id]
        except KeyError:
            raise ConfigurationError(f"No variable {var_id!r} in the knowledge.") from None

    def at(self, region: str, offset: int) -> Variable | None:
        """The variable that starts at this location, if any.

        Read from the location index (T-953) rather than by a walk over every
        variable: the Research window asks for each of its 1,800 addresses at
        every go's end. Two variables share a start only when a rejected guess
        was replaced; the first in insertion order answers, as the walk did.
        """
        with self._lock:
            ids = self._at.get((region, offset))
            if not ids:
                return None
            if len(ids) == 1:
                return self._variables[ids[0]]
            wanted = set(ids)
            return next(v for v in self._variables.values() if v.id in wanted)

    def _index_add(self, variable: Variable) -> None:
        self._at.setdefault((variable.region, variable.offset), []).append(variable.id)

    def _index_remove(self, variable: Variable) -> None:
        where = (variable.region, variable.offset)
        ids = self._at[where]
        ids.remove(variable.id)
        if not ids:
            del self._at[where]

    def by_kind(self, kind: VariableKind) -> tuple[Variable, ...]:
        with self._lock:
            return tuple(v for v in self._variables.values() if v.kind is kind and not v.rejected)

    def best(self, kind: VariableKind) -> Variable | None:
        """The most trusted non-rejected variable of a kind: the first in the order the
        seats are given in (:func:`belief_rank`), so what a go counts lives on and what
        the rewards penalise are the same value (T-1113)."""
        candidates = self.by_kind(kind)
        if not candidates:
            return None
        return min(candidates, key=rank_among(candidates))

    def confident(self, at_least: Confidence = Confidence.MEDIUM) -> tuple[Variable, ...]:
        with self._lock:
            return tuple(
                v for v in self._variables.values() if not v.rejected and at_least <= v.confidence
            )

    def believed(
        self,
        at_least: Confidence = Confidence.LOW,
        *,
        regions: Iterable[str] | None = None,
        per_kind: int = BELIEVED_PER_KIND,
    ) -> tuple[Variable, ...]:
        """The guesses the AI acts on: the strongest few of each kind (T-850).

        A game has one lives counter, a score, a handful of progress values and a
        few flags. On the user's Super Mario Bros. the knowledge held 1,600 guesses,
        nearly all wrong, and watching, rewarding, pairing and learning from all of
        them cost most of every step and left the agent never seeing the same state
        twice. Every guess stays in the knowledge; this is the subset that the
        detector, the long look, the rewards, the goals and the state read.
        Seats go to confirmed variables first, then by confidence, then by evidence
        weight, then by address; with ``regions`` only variables in those regions
        compete (memory the emulator no longer shares must not take a seat). The
        result keeps the knowledge's own order.
        """
        if per_kind < 1:
            raise ConfigurationError("per_kind must be at least 1.")
        wanted = None if regions is None else frozenset(regions)
        with self._lock:
            if self._believed_at != self._version:
                self._believed_at = self._version
                self._seated.clear()
                self._ranks.clear()
            known = self._seated.get((at_least, wanted, per_kind))
            if known is not None:
                return known
            candidates = self._ranks.get((at_least, wanted))
            if candidates is None:
                # The guesses in seating order, kept for the other seat counts (T-1088).
                candidates = self._ranked(at_least, wanted)
                self._ranks[(at_least, wanted)] = candidates
            answer = self._seat(candidates, per_kind)
            self._seated[(at_least, wanted, per_kind)] = answer
            return answer

    def _ranked(
        self, at_least: Confidence, wanted: frozenset[str] | None
    ) -> tuple[tuple[int, Variable], ...]:
        """The guesses that may take a seat, with their place, most trusted first."""
        with self._lock:
            candidates = [
                (i, v)
                for i, v in enumerate(self._variables.values())
                if not v.rejected
                and at_least <= v.confidence
                and (wanted is None or v.region in wanted)
            ]
        rank = rank_among([v for _, v in candidates])
        candidates.sort(key=lambda item: rank(item[1]))
        return tuple(candidates)

    @staticmethod
    def _seat(candidates: tuple[tuple[int, Variable], ...], per_kind: int) -> tuple[Variable, ...]:
        # A moving thing is a role of its own (T-928): on the user's game sixteen plain
        # positions outranked every enemy sprite, and nothing moving was ever believed.
        seats: dict[tuple[VariableKind, bool], int] = {}
        chosen: list[tuple[int, Variable]] = []
        for item in candidates:
            role = (item[1].kind, is_mover(item[1]))
            taken = seats.get(role, 0)
            if taken < per_kind:
                seats[role] = taken + 1
                chosen.append(item)
        chosen.sort()
        return tuple(v for _, v in chosen)

    def offered(self, at_least: Confidence = Confidence.LOW) -> tuple[Variable, ...]:
        """The best guess of each role, the ones rewards and steps are offered for (T-858).

        A kid reading the Rewards panel should see one score, one lives counter and
        a few progress values in plain words, not seven look-alike rows by address.
        Seats are given as :meth:`believed` gives them (confirmed first, then by
        confidence and evidence), one per kind, three for progress and flags.
        """
        few = self.believed(at_least, per_kind=OFFERED_MANY)
        one = {v.id for v in self.believed(at_least, per_kind=OFFERED_PER_KIND)}
        # Nobody puts a reward on "Something moving" (T-928): the offers are the roles.
        return tuple(
            v for v in few if (v.kind in OFFERED_MANY_KINDS or v.id in one) and not is_mover(v)
        )

    def needs_help(self) -> tuple[Variable, ...]:
        """Beliefs that are worth asking a person about (DESIGN.md §3.4)."""
        with self._lock:
            return tuple(
                v
                for v in self._variables.values()
                if not v.rejected
                and not v.confirmed
                and v.confidence in (Confidence.LOW, Confidence.MEDIUM)
            )

    # ----------------------------------------------------------- editing

    def add(self, variable: Variable) -> Variable:
        with self._lock:
            if variable.id in self._variables:
                raise ConfigurationError(f"Variable {variable.id!r} already exists.")
            clash = self.at(variable.region, variable.offset)
            if clash is not None and not clash.rejected:
                raise ConfigurationError(
                    f"{variable.region}[{variable.offset}] is already {clash.id!r}; "
                    "update it instead."
                )
            self._variables[variable.id] = variable
            self._index_add(variable)
            while f"v{self._id_floor}" in self._variables:
                self._id_floor += 1
            self._version += 1
        return variable

    def new_id(self) -> str:
        """The lowest free ``vN`` id (nothing is reserved until ``add`` succeeds).

        Scans up from a floor every ``add`` raises and every ``remove`` may lower
        (T-957), not from ``v1``: a review proposing 252 guesses over 1,500 ids
        spent 34 ms, a quarter of its time, on that walk.
        """
        n = self._id_floor
        while f"v{n}" in self._variables:
            n += 1
        self._id_floor = n
        return f"v{n}"

    def propose(
        self,
        region: str,
        offset: int,
        *,
        encoding: Encoding = Encoding.U8,
        kind: VariableKind = VariableKind.UNKNOWN,
        name: str = "",
        evidence: Iterable[Evidence] = (),
        judged: int = 0,
        length: int = 0,
    ) -> Variable:
        """Add a new belief with a fresh id (what the discovery engine calls)."""
        return self.add(
            Variable(
                self.new_id(),
                region,
                offset,
                encoding,
                kind,
                name,
                tuple(evidence),
                judged=judged,
                length=length,
            )
        )

    def update(self, var_id: str, **changes: Any) -> Variable:
        with self._lock:
            current = self.get(var_id)
            if "id" in changes:
                raise ConfigurationError("A variable's id can't change.")
            updated = replace(current, **changes)
            self._variables[var_id] = updated
            if (updated.region, updated.offset) != (current.region, current.offset):
                self._index_remove(current)
                self._index_add(updated)
            self._version += 1
        return updated

    def forget_judged(self) -> int:
        """Set every guess's ``judged`` count to zero, kept as ``earlier``; returns how
        many had one.

        The count says how many changes of its byte a guess was last judged on
        (T-917), and those changes are a run's: the tracker starts from zero at
        every connection, so a count saved from an earlier run could never be
        reached again and nothing was rethought (T-926). It says what the guess stands
        on, though, and is kept for that (T-1259): a guess of an earlier session is
        judged again once this one has seen as much.
        """
        with self._lock:
            stale = [v for v in self._variables.values() if v.judged]
            for v in stale:
                self._variables[v.id] = replace(v, judged=0, earlier=v.judged)
            if stale:
                self._version += 1
            return len(stale)

    def support(self, var_id: str, *evidence: Evidence) -> Variable:
        with self._lock:
            return self.update(var_id, evidence=self.get(var_id).evidence + tuple(evidence))

    def count_on(self, var_id: str) -> Variable:
        """Mark this guess as the one of its kind that lives lost are counted on, and
        take the mark from the others (T-1174); a life count and a health guess are
        each marked. Changes nothing, the version included, where it alone has it."""
        with self._lock:
            chosen = self.get(var_id)
            other = tuple(k for k in COUNTED_KINDS if k is not chosen.kind)
            for v in tuple(self._variables.values()):
                marked = any(e.kind == COUNTED_ON for e in v.evidence)
                if v.id == var_id:
                    if not marked:
                        self.support(var_id, Evidence(COUNTED_ON, COUNTED_ON_WORDS, 0.0))
                elif marked and v.kind not in other:
                    self.update(v.id, evidence=tuple(e for e in v.evidence if e.kind != COUNTED_ON))
            return self.get(var_id)

    def confirm(self, var_id: str, *, by: str = "user") -> Variable:
        """A person says the belief is right."""
        proof = Evidence("user", f"Confirmed by {by}.", weight=0.0)
        current = self.get(var_id)
        return self.update(
            var_id, confirmed=True, rejected=False, evidence=(*current.evidence, proof)
        )

    def correct(
        self,
        var_id: str,
        *,
        name: str | None = None,
        kind: VariableKind | None = None,
        encoding: Encoding | None = None,
        length: int | None = None,
        by: str = "user",
    ) -> Variable:
        """A person fixes what the belief means; the fix counts as confirmation."""
        changes: dict[str, Any] = {}
        if name is not None:
            changes["name"] = name
        if kind is not None:
            changes["kind"] = kind
        if encoding is not None:
            changes["encoding"] = encoding
        if length is not None:
            changes["length"] = length
        if not changes:
            raise ConfigurationError("correct() needs something to change.")
        self.update(var_id, **changes)
        return self.confirm(var_id, by=by)

    def reject(self, var_id: str, *, by: str = "user") -> Variable:
        """A person says the belief is wrong; it stays as a record so it is not re-proposed."""
        proof = Evidence("user", f"Rejected by {by}.", weight=0.0)
        current = self.get(var_id)
        return self.update(
            var_id, rejected=True, confirmed=False, evidence=(*current.evidence, proof)
        )

    def remove(self, var_id: str) -> None:
        with self._lock:
            self._index_remove(self.get(var_id))
            del self._variables[var_id]
            if var_id.startswith("v") and var_id[1:].isdigit():
                self._id_floor = min(self._id_floor, max(int(var_id[1:]), 1))
            self._version += 1

    # ----------------------------------------------------- relationships

    def relationships(self) -> tuple[Relationship, ...]:
        with self._lock:
            return tuple(self._relationships.values())

    def relationship(self, rel_id: str) -> Relationship:
        try:
            return self._relationships[rel_id]
        except KeyError:
            raise ConfigurationError(f"No relationship {rel_id!r} in the knowledge.") from None

    def set_relationship(self, rel: Relationship) -> Relationship:
        """Add or replace the counts of a relationship, keeping a person's verdict."""
        with self._lock:
            current = self._relationships.get(rel.id)
            if current is not None and (current.confirmed or current.rejected):
                rel = replace(
                    rel, confirmed=current.confirmed, rejected=current.rejected, notes=current.notes
                )
            self._relationships[rel.id] = rel
            if current is None:
                self._places[rel.id] = self._next_place
                self._next_place += 1
            self._note_confident(rel.id, current, rel)
        return rel

    def confirm_relationship(self, rel_id: str) -> Relationship:
        with self._lock:
            current = self.relationship(rel_id)
            rel = replace(current, confirmed=True, rejected=False)
            self._relationships[rel_id] = rel
            self._note_confident(rel_id, current, rel)
        return rel

    def reject_relationship(self, rel_id: str) -> Relationship:
        with self._lock:
            current = self.relationship(rel_id)
            rel = replace(current, rejected=True, confirmed=False)
            self._relationships[rel_id] = rel
            self._note_confident(rel_id, current, rel)
        return rel

    def remove_relationship(self, rel_id: str) -> None:
        with self._lock:
            current = self.relationship(rel_id)
            del self._relationships[rel_id]
            del self._places[rel_id]
            self._note_confident(rel_id, current, None)

    @staticmethod
    def _confident_level(rel: Relationship | None) -> Confidence | None:
        """The level the suggestions read, or None when they would not see the pair."""
        if rel is None or rel.rejected:
            return None
        level = rel.confidence
        return level if level >= Confidence.LOW else None

    def _note_confident(
        self, rel_id: str, before: Relationship | None, after: Relationship | None
    ) -> None:
        """Keep the confident index (T-952) and its version (T-948) in step with a write."""
        level = self._confident_level(after)
        if level is None or after is None:
            self._confident.pop(rel_id, None)
        else:
            self._confident[rel_id] = (level, self._places[rel_id], after)
        if self._confident_level(before) != level:
            self._confident_version += 1

    def confident_relationships(
        self, at_least: Confidence = Confidence.LOW
    ) -> tuple[Relationship, ...]:
        """The relationships that are not rejected and at least ``at_least``, in insertion order.

        Read from the index every write keeps (T-952) rather than by walking every
        relationship and computing its confidence: the user's panel refresh spent
        41 of its 47 ms in that walk over 20,000 relationships for the 3,000 it wanted.
        """
        with self._lock:
            picked = sorted(
                (entry for entry in self._confident.values() if at_least <= entry[0]),
                key=lambda entry: entry[1],
            )
        return tuple(entry[2] for entry in picked)

    # ------------------------------------------------------ serialisation

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": SCHEMA_VERSION,
                "game_id": self.game_id,
                "title": self.title,
                "variables": [v.to_dict() for v in self._variables.values()],
                "relationships": [r.to_dict() for r in self._relationships.values()],
                "wake_button": self.wake_button,
                "diagonals": self.diagonals,
                "diagonals_check": DIAGONALS_CHECK,
                "fires": self.fires,
                "player": self.player.to_dict() if self.player is not None else None,
            }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Knowledge:
        try:
            schema = int(data.get("schema", SCHEMA_VERSION))
            if schema > SCHEMA_VERSION:
                raise ConfigurationError(
                    f"This knowledge file is from a newer version (schema {schema})."
                )
            k = cls(data["game_id"], title=data.get("title", ""))
            for item in data.get("variables", []):
                k.add(Variable.from_dict(item))
            for item in data.get("relationships", []):
                k.set_relationship(Relationship.from_dict(item))
            wake = data.get("wake_button")
            if wake is not None and (not isinstance(wake, str) or not wake):
                raise ConfigurationError("wake_button must be a button name or null.")
            k.wake_button = wake
            diagonals = data.get("diagonals")
            if diagonals is not None and not isinstance(diagonals, bool):
                raise ConfigurationError("diagonals must be true, false or null.")
            if diagonals is False and data.get("diagonals_check") != DIAGONALS_CHECK:
                diagonals = None  # an older check's "no": asked again (T-1206)
            k.diagonals = diagonals
            fires = data.get("fires")
            if fires is not None and not isinstance(fires, dict):
                raise ConfigurationError("fires must be a record or null.")
            k.fires = fires
            player = data.get("player")
            if player is not None:
                from retro_ai_lab.understanding.player import PlayerFinding

                k.player = PlayerFinding.from_dict(player)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ConfigurationError(f"Bad knowledge data: {exc}") from exc
        return k


__all__ = [
    "AI",
    "BELIEVED_PER_KIND",
    "CONTROL_CLEAR",
    "DIAGONALS_CHECK",
    "DIGIT_ENCODINGS",
    "FELL_AT_ONCE",
    "INPUT_LINKED",
    "JUMPS_SAY",
    "LOST_CONTROL",
    "MAX_BINARY",
    "MAX_DIGITS",
    "MOVER",
    "MOVING_WORD",
    "OFFERED_MANY",
    "OFFERED_PER_KIND",
    "PLAYED",
    "PLAYED_ON",
    "PLAYED_ON_WORDS",
    "ROLE_WORDS",
    "SCHEMA_VERSION",
    "THRESHOLDS",
    "Confidence",
    "Encoding",
    "Evidence",
    "Knowledge",
    "Relationship",
    "Variable",
    "VariableKind",
    "address_text",
    "belief_rank",
    "confidence_from_evidence",
    "control_place",
    "control_rank",
    "counted_on",
    "decode",
    "fell_at_once_words",
    "is_mover",
    "lost_control_words",
    "plain_names",
    "played_rate",
    "played_words",
    "rank_among",
    "rejected_by_ai",
    "why_ahead",
]
