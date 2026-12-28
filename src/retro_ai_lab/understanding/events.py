"""Event detection: turn variable changes into things that happened.

Once the knowledge holds a few believed variables, the stream of memory
snapshots can be read as a story: the lap counter went up (progress), a
life was lost (setback), the game-over flag came on, everything jumped back
to its starting values (reset). Events are what rewards (Phase 4) and
relationships (T-305) are built on, so they are plain, timestamped data.

The detector only uses variables the knowledge is at least a little
confident about and never invents a variable itself.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.observation.digits import ROUND, in_a_run
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding.knowledge import (
    Confidence,
    Encoding,
    Knowledge,
    Variable,
    VariableKind,
)

RESET_NEEDS = 2  # values back at their starting values together, for a reset
RESET_SURE = Confidence.MEDIUM  # and at least one of them this sure (T-838)
RESET_SHARE = 0.5  # and at least this share of every value that has moved (T-846)
"""A restart is most of the game going home, not a few bytes (T-846).

With 1,600 believed values on the user's Super Mario Bros., some handful of
them was back at its first value on nearly every step while hundreds of
others were not, and every go ended within eight frames as a "reset" blaming
a different handful each time. The game starting over puts most of what has
moved back where it began, so the values going home together must be at
least half of all the values that have moved since the detector saw them.
"""
HOME_OFTEN = 3  # times a value came to its first value in mid-play: a home-goer
HOMES_KEPT = 64  # different values of one variable whose comings are counted
"""Values that come home in the middle of play cannot make a restart by themselves
(T-1021).

After a jump the fall speed is back at nothing and "on the ground" is back on,
together, and one of them is a number that went down. Early in a go, before much
else has moved, that was the whole rule for a restart, and goes ended at their
first landing, three to six in a row. By then the AI had seen both values come to
those very values dozens of times while nearly everything else it follows did not
so much as change.

That is what the detector counts. A snapshot in which fewer than ``RESET_SHARE``
of the values that have moved changed at all is the game playing on: whatever the
game starting over does, it changes most of what has moved. For every value that
changed in such a snapshot, the value it came to is counted. A watched value whose
first value has been come to ``HOME_OFTEN`` times that way is a home-goer, and a
restart needs at least one value going home that is not one. A snapshot the app
made itself by loading a saved state is not counted.

Counted by the value come to, not by the variable: a switch has two resting
places, and which of them a watch calls its first value changes whenever the AI
learns something about the switch and the watch is made anew. A life count that
is watched from 1 comes to 1 in play and to 3 only when the game starts over: at 1
it is a home-goer, at 3 it is the sign of a restart that it should be. Only the
first ``HOMES_KEPT`` different values of a variable are counted; what a roaming
number comes to after that stays a sign of a restart, which is the safe side.

Three other ways of counting were built first and dropped. (1) Every return at
which no restart was called: a restart that goes uncalled for any other reason is
then a return "in play" for all it sends home, and the life count and the score
were home-goers after three. (2) A return within sixty snapshots of leaving: on
the racing game a whole game is shorter than that while the AI is still looking
about, the "game over" switch and the life count were home-goers before the first
go, no restart was called any more and the training ran aground (the first
demonstration's test failed). (3) A return with fewer than half of what had moved
going home with it: no better there, because at a restart nearly everything
changes but little of it lands on what its watch calls its first value. So the
measure is what changed, not what came home.

A home-goer still counts with the others. Leaving such values out altogether was
tried before any of this and dropped: on the racing game the next checkpoint goes
home every lap and also when the game starts over, and with it left out the game
starting over was no longer seen.
"""
"""Where a value started (T-1022).

A watch takes the value of the moment it is made for the value's first, and a watch
is made anew whenever the AI learns something about the value. So the life count
was "first" at 1 and the score at 92 or 487, the game starting over never sent them
there, and most real restarts went uncalled (on the practice game all nine measured;
on the racing game 26 of 42).

The AI never sees a start being set, but it knows which way its numbers run. What
it takes for a score or for progress counts up from its start, so the lowest it has
been seen at stands for the start; what it takes for lives or health is at its
most there. A value is at a start where its watch began, as before, or back at that
lowest or highest: back, so a number that goes lower than ever before is not at a
start, and the first time a game starts over under the AI's eyes may go uncalled.
Both are kept by place, like the counts above, so they outlive a watch made anew,
and whether such a return is too common to count is judged by how often the value
has come to the value it now came to.

It leans on the guess's kind: a countdown taken for progress starts at its top and
is "at a start" at its bottom, and a life count that has been above its starting
value (an extra life) is not back at a restart. Six ways were tried before this
one; the task's section tells them (keeping the watch, the last or the most
frequent landing in a busy snapshot, the extremes alone).

A life lost is not the game starting over. The game putting the player back at the
level's start lands the place in the level and the switches where a restart lands
them, and it was what most called "restarts" were. What tells the two apart is the
life count: it goes down there, and when the game starts over it comes back. So no
restart is called in a snapshot in which a life count went down (though health be
filled up again in it, as games do for the next life), nor in one in which health
went down and no life or health value went up.
"""
"""Shaky values going home together are not a restart (T-838).

On the user's Super Mario Bros. the 6502's stack page and other scratch
bytes in RAM bounce between a few values and land back on their first ones
together with no restart, and at LOW confidence two of them were enough to
end every go after a few steps. One of the values must be at least MEDIUM.
"""


class EventKind(Enum):
    PROGRESS = "progress"  # a progress value stepped up
    SCORE_GAIN = "score_gain"  # score jumped by much more than usual
    SETBACK = "setback"  # lives or health went down
    RECOVERY = "recovery"  # health or lives went up
    FLAG_ON = "flag_on"  # a flag switched on (game over, menu, pause)
    FLAG_OFF = "flag_off"
    RESET = "reset"  # several values jumped back to their starting values
    UP = "up"  # a value a person asked about went up, by any amount (T-860)
    DOWN = "down"  # ... or down
    PRESS = "press"  # a button was held this step; variable_id is the button's name (T-874)
    REPEAT = "repeat"  # ... and was held the step before as well
    NEW_GROUND = "new_ground"  # a step of new ground, measured off the screen (T-993)

    @property
    def label(self) -> str:
        return self.value.replace("_", " ").capitalize()


@dataclass(frozen=True, slots=True)
class GameEvent:
    kind: EventKind
    frame: int
    variable_id: str | None
    detail: str
    before: int | None = None
    after: int | None = None
    variables: tuple[str, ...] = ()  # a reset: the values that went back to their start

    @property
    def delta(self) -> int | None:
        if self.before is None or self.after is None:
            return None
        return self.after - self.before


# Evidence kind on a value the AI found returning to its first value every few
# frames (T-845): its return is not the game starting over.
CYCLES = "cycles"

TRACKED_KINDS = frozenset(
    {
        VariableKind.PROGRESS,
        VariableKind.SCORE,
        VariableKind.LIVES,
        VariableKind.HEALTH,
        VariableKind.FLAG,
    }
)


def _cycles(var: Variable) -> bool:
    return any(e.kind == CYCLES for e in var.evidence)


# Where a value is held and how it is read (T-1021): what was seen of a value is kept
# by this and not by its id, which the next guess takes over when a guess is removed.
_Place = tuple[str, int, Encoding, int]
_T = TypeVar("_T")


def _place(var: Variable) -> _Place:
    return (var.region, var.offset, var.encoding, var.length)


def _carry(kept: dict[_Place, _T], old: _Place, new: _Place) -> None:
    """What was kept by the place ``old`` is kept by ``new`` from now on."""
    if old in kept:
        kept[new] = kept.pop(old)


def _grew(old: Variable, new: Variable) -> bool:
    """``new`` is the guess ``old`` read with the byte above it: a score of one byte
    that grew into two (T-1163), the same guess of the same kind at the same place.
    Not where a person said how the value is read: that is another value (T-1021)."""
    return (
        old.id == new.id
        and not new.confirmed
        and old.kind is new.kind
        and (old.region, old.offset) == (new.region, new.offset)
        and old.encoding is Encoding.U8
        and new.encoding is Encoding.U16LE
    )


# The kinds whose start is the lowest, and the highest, they have been seen at (T-1022).
_STARTS_LOW = frozenset({VariableKind.SCORE, VariableKind.PROGRESS})
_STARTS_HIGH = frozenset({VariableKind.LIVES, VariableKind.HEALTH})


@dataclass(slots=True)
class _Watch:
    variable: Variable
    first: int
    last: int
    typical_gain: float = 0.0  # running average of upward steps (scores)
    moved: bool = False  # has ever left its first value (T-846)


class EventDetector:
    """Feed snapshots in order; get the events each one implies."""

    def __init__(
        self,
        knowledge: Knowledge,
        *,
        at_least: Confidence = Confidence.LOW,
        gain_factor: float = 3.0,
    ) -> None:
        if gain_factor <= 1:
            raise ConfigurationError("gain_factor must be greater than 1.")
        self._knowledge = knowledge
        self._at_least = at_least
        self._gain_factor = gain_factor
        self._watches: dict[str, _Watch] = {}
        self._observed = 0
        self._moved = 0  # watches that have moved at least once (T-846)
        # The watch list, kept until the knowledge or the snapshot's regions change
        # (T-841): rebuilding it from 1,600 variables on every snapshot cost more than
        # the step itself, and a variable whose region the snapshot does not carry is
        # left out here instead of failing to decode every time.
        self._tracked_for: tuple[int, tuple[str, ...], frozenset[str]] | None = None
        self._tracked_list: list[Variable] = []
        self._asked: frozenset[str] = frozenset()  # values a person wants UP/DOWN for (T-860)
        # The values each variable has come to while most of what had moved did not
        # stir, and how often (T-1021); and the variables that have just come to
        # their first value often enough. Kept across goes: it is what the AI has
        # seen of the game.
        self._homes: dict[_Place, dict[int, int]] = {}  # by place, then by the value come to
        self._said: set[_Place] = set()  # the places given out as home-goers
        self._home_goers: list[str] = []
        # The lowest and the highest each number that has a start there has been
        # seen at, by place (T-1022). Kept across goes and across watches made anew.
        self._low: dict[_Place, int] = {}
        self._high: dict[_Place, int] = {}
        # The places whose value has been seen to fall by exactly one: they count down,
        # and one of them leaving nought for the most it can hold fell below nought
        # (T-1053). Kept as the lowest and highest are.
        self._counts_down: set[_Place] = set()
        # How often each score rose, and how often it did so straight after rising in
        # the snapshot before, by place (T-1089): one that rises step after step counts
        # the time or the way gone; one that rises in separate jumps marks what the
        # player did. Kept as the lowest and highest are; ``_rose_last`` is, of the
        # places that rose in the last snapshot, how many snapshots running each has
        # risen. Only the rises of a run longer than a sum written in parts count as
        # straight after another (T-1154, ``in_a_run``).
        self._rises: dict[_Place, tuple[int, int]] = {}
        self._rose_last: dict[_Place, int] = {}
        # The rises over steps nobody looked at (T-1281), which tell neither. In a light
        # go of practice one step in eight is looked at (T-1265), and a score that goes
        # up every few steps has gone up at nearly every look: on Boss's PC Smash T.V.'s
        # own was taken for a clock so, and paid no more.
        self._rises_apart: dict[_Place, int] = {}
        # How often each score fell in play, by place (T-1157): a real score does not
        # fall but at a new game; a count of things, a timer or an animation byte
        # taken for one falls again and again. Not across a put-back or a new go; nor
        # the first time in a go that it falls to where it starts: a press after the
        # last life begins a new game while the go is still on (T-1228).
        self._falls: dict[_Place, int] = {}
        self._began_anew: set[_Place] = set()  # the scores that did so in this go
        # A game costs lives (T-1271): where a count of them has been seen to fall, that
        # first time is held for a fall until a count of lives moves in the same go.
        self._lost_there: set[_Place] = set()  # the counts of lives that have fallen
        self._lives_moved = False  # in this go
        self._unpaid: set[_Place] = set()  # the scores whose new game cost no life so far
        # How often each score rose by a sum that is no multiple of ``ROUND``, by
        # place (T-1159): points come in round sums; a timer or a count of things
        # taken for a score rises by ones, twos and fives. Kept as the rises are.
        self._odd_rises: dict[_Place, int] = {}

    @property
    def observed(self) -> int:
        return self._observed

    @property
    def watching(self) -> tuple[str, ...]:
        return tuple(self._watches)

    @property
    def moved(self) -> int:
        """How many watched values have ever left their first value."""
        return self._moved

    @property
    def asked(self) -> frozenset[str]:
        return self._asked

    def homes(self, variable_id: str) -> int:
        """How often this value has come to the first value its watch has now, in
        snapshots in which most of what had moved did not change (T-1021)."""
        watch = self._watches.get(variable_id)
        return 0 if watch is None else self._times_home(watch)

    def rises(self, variable_id: str) -> tuple[int, int]:
        """How often the score at this value's place rose while it was watched as a
        score, and how many of those rises came straight after one in the snapshot
        before (T-1089)."""
        if variable_id not in self._knowledge:
            return (0, 0)
        return self._rises.get(_place(self._knowledge.get(variable_id)), (0, 0))

    def rises_apart(self, variable_id: str) -> int:
        """How often the score at this value's place had risen over steps that nobody
        looked at (T-1281): not among :meth:`rises`."""
        if variable_id not in self._knowledge:
            return 0
        return self._rises_apart.get(_place(self._knowledge.get(variable_id)), 0)

    def falls(self, variable_id: str) -> int:
        """How often the score at this value's place fell in play while it was watched
        as a score (T-1157), a new game begun in the go left out (T-1228)."""
        if variable_id not in self._knowledge:
            return 0
        return self._falls.get(_place(self._knowledge.get(variable_id)), 0)

    def odd_rises(self, variable_id: str) -> int:
        """How many rises of the score at this value's place, while it was watched as
        a score, were no multiple of ``ROUND`` (T-1159)."""
        if variable_id not in self._knowledge:
            return 0
        return self._odd_rises.get(_place(self._knowledge.get(variable_id)), 0)

    def take_home_goers(self) -> tuple[str, ...]:
        """The values found to be home-goers since last asked, each given once
        (T-1021)."""
        out, self._home_goers = tuple(self._home_goers), []
        return out

    def ask(self, var_ids: Iterable[str]) -> None:
        """Report every move of these values as UP or DOWN, whatever their kind (T-860)."""
        self._asked = frozenset(str(i) for i in var_ids)

    def begin_go(self) -> None:
        """A go starts: a new game begun in it is no fall of the score, once (T-1228),
        if it cost a life (T-1271)."""
        self._began_anew.clear()
        self._unpaid.clear()
        self._lives_moved = False

    def reset(self) -> None:
        self.begin_go()
        self._watches.clear()
        self._rose_last = {}
        self._observed = 0
        self._moved = 0

    def _tracked(self, regions: tuple[str, ...]) -> list[Variable]:
        key = (self._knowledge.version, regions, self._asked)
        if key != self._tracked_for:
            self._tracked_list = [
                v
                for v in self._knowledge.believed(self._at_least, regions=regions)
                if v.kind in TRACKED_KINDS or v.id in self._asked
            ]
            seen = {v.id for v in self._tracked_list}
            for var_id in sorted(self._asked - seen):
                if var_id not in self._knowledge:
                    continue
                var = self._knowledge.get(var_id)
                if not var.rejected and var.region in regions:
                    self._tracked_list.append(var)
            self._tracked_for = key
            # A value that lost its seat (T-850) or its belief is no longer watched.
            keep = {v.id for v in self._tracked_list}
            for var_id in [i for i in self._watches if i not in keep]:
                if self._watches.pop(var_id).moved:
                    self._moved -= 1
            # ... and what was seen at a place the knowledge holds nothing at any more
            # is dropped (T-1021).
            for place in [p for p in self._homes if self._knowledge.at(p[0], p[1]) is None]:
                del self._homes[place]
            self._said = {p for p in self._said if self._knowledge.at(p[0], p[1]) is not None}
            for ends in (self._low, self._high):
                for place in [p for p in ends if self._knowledge.at(p[0], p[1]) is None]:
                    del ends[place]
            for counts in (self._rises, self._rises_apart, self._falls, self._odd_rises):
                for place in [p for p in counts if self._knowledge.at(p[0], p[1]) is None]:
                    del counts[place]
        return self._tracked_list

    def rebase(self, snapshot: MemorySnapshot) -> None:
        """Take the values as they are in ``snapshot`` without judging how they moved.

        For a snapshot that follows the app putting the game back to an earlier
        moment of a go (T-1004): the life that came back, the progress that went
        down and the values that are at their first value again are the app's doing,
        not the game's. No event is raised and nothing is counted; each value's first
        value, its usual gain and whether it ever moved are kept, so what the game
        does next is judged from here as it would have been from there.
        """
        if not isinstance(snapshot, MemorySnapshot):
            raise ConfigurationError("EventDetector.rebase needs a MemorySnapshot.")
        self._rose_last = {}  # a rise after this follows no rise of play
        for var in self._tracked(snapshot.region_names):
            try:
                value = var.decode(snapshot)
            except ConfigurationError:
                continue  # snapshot does not cover this variable
            watch = self._watches.get(var.id)
            if watch is not None and watch.variable != var and _grew(watch.variable, var):
                self._keep_watch(watch, var)  # the same number, read whole (T-1163)
            if watch is None or watch.variable != var:
                if watch is not None and watch.moved:
                    self._moved -= 1
                self._watches[var.id] = _Watch(var, value, value)
            else:
                watch.last = value

    def observe(
        self, snapshot: MemorySnapshot, *, put_back: bool = False, unseen: bool = False
    ) -> tuple[GameEvent, ...]:
        """The events ``snapshot`` implies. ``put_back`` says it is the first snapshot
        since the app loaded a saved state (T-1021): its events are as ever, but a
        value at its first value again in it was put there, and is not counted as
        having come home in play. ``unseen`` says that steps went by since the snapshot
        before that nobody looked at (T-1281)."""
        if not isinstance(snapshot, MemorySnapshot):
            raise ConfigurationError("EventDetector.observe needs a MemorySnapshot.")
        if not isinstance(put_back, bool):
            raise ConfigurationError("put_back must be true or false.")
        self._observed += 1
        events: list[GameEvent] = []
        returned_home: list[_Watch] = []
        dropped = False
        stirred: list[_Watch] = []  # the values that changed at all (T-1021)
        score_rose: list[_Place] = []  # the scores that rose (T-1089)
        life_gone = hurt = given_back = False  # what lives and health did (T-1022)
        for var in self._tracked(snapshot.region_names):
            try:
                value = var.decode(snapshot)
            except ConfigurationError:
                continue  # snapshot does not cover this variable
            watch = self._watches.get(var.id)
            if watch is not None and watch.variable != var and _grew(watch.variable, var):
                # A score of one byte now read with the byte above it (T-1163): the
                # same number. Its watch is kept, and this look, the first to read it
                # whole, is judged no more than the first look of a new watch is.
                self._keep_watch(watch, var)
                watch.last = value
                continue
            if watch is None or watch.variable != var:
                # New (or changed) variable: start watching, no event yet.
                if watch is not None and watch.moved:
                    self._moved -= 1
                self._watches[var.id] = _Watch(var, value, value)
                self._seen_at(var, value)
                continue
            if var.kind is VariableKind.SCORE and value > watch.last:
                score_rose.append(_place(var))
                if (value - watch.last) % ROUND:
                    place = _place(var)
                    self._odd_rises[place] = self._odd_rises.get(place, 0) + 1
            elif var.kind is VariableKind.SCORE and value < watch.last:
                place = _place(var)
                if put_back:
                    pass  # the app's doing (T-1228)
                elif place not in self._began_anew and self._at_a_start(watch, value):
                    self._began_anew.add(place)  # a new game, begun in the go (T-1228)
                    if self._lives_known():  # taken back below where one has moved
                        self._unpaid.add(place)
                        self._falls[place] = self._falls.get(place, 0) + 1
                else:
                    self._falls[place] = self._falls.get(place, 0) + 1
            if value != watch.last:
                stirred.append(watch)
                if not watch.moved:
                    watch.moved = True
                    self._moved += 1
                events.extend(self._judge(watch, value, snapshot.frame))
                if var.kind is VariableKind.LIVES and not put_back:
                    self._lives_moved = True
                    if value < watch.last:
                        self._lost_there.add(_place(var))
                if var.kind in _STARTS_HIGH:
                    if value > watch.last:
                        given_back = True
                    elif var.kind is VariableKind.LIVES:
                        life_gone = True
                    else:
                        hurt = True
                if self._at_a_start(watch, value) and not _cycles(var):
                    returned_home.append(watch)
                    # A flag switching back is what flags do; a restart is a number
                    # (score, lives, progress) going back down to its start (T-867).
                    if value < watch.last and var.kind is not VariableKind.FLAG:
                        dropped = True
                # Judged first, noted after: a value is back at its lowest only if
                # it has been there before (T-1022).
                self._seen_at(var, value)
            watch.last = value
        if self._lives_moved:
            for place in self._unpaid & self._falls.keys():  # a new game after all: no fall
                self._falls[place] -= 1
            self._unpaid.clear()
        for place in score_rose:
            if unseen:
                self._rises_apart[place] = self._rises_apart.get(place, 0) + 1
                continue
            rises, in_a_row = self._rises.get(place, (0, 0))
            running = self._rose_last.get(place, 0)
            self._rises[place] = (rises + 1, in_a_row + in_a_run(running))
        self._rose_last = (
            {} if unseen else {place: self._rose_last.get(place, 0) + 1 for place in score_rose}
        )
        sure = any(w.variable.confidence >= RESET_SURE for w in returned_home)
        most = len(returned_home) >= RESET_SHARE * self._moved
        # ... and one of them is no home-goer: it does not come home in mid-play (T-1021).
        # Counted at the value come to, which may be a lowest or highest and not the
        # watch's first (T-1022).
        rare = any(self._times_at(w, w.last) < HOME_OFTEN for w in returned_home)
        # A life count went down, or health did and nothing was given back: a life
        # lost, with or without the player put back, and not the game starting over
        # (T-1022).
        life_lost = life_gone or (hurt and not given_back)
        would = len(returned_home) >= RESET_NEEDS and most and dropped and sure and not life_lost
        if would and rare:
            names = ", ".join(w.variable.display_name for w in returned_home)
            events.append(
                GameEvent(
                    EventKind.RESET,
                    snapshot.frame,
                    None,
                    f"{names} all went back to their starting values.",
                    variables=tuple(w.variable.id for w in returned_home),
                )
            )
        elif would:
            # Home-goers and nothing else: no restart. Any of them not yet given out
            # (its watch was made anew at a value already counted) is given out now.
            for watch in returned_home:
                if _place(watch.variable) not in self._said:
                    self._said.add(_place(watch.variable))
                    self._home_goers.append(watch.variable.id)
        elif len(stirred) < RESET_SHARE * self._moved and not put_back:
            # Most of what has moved did not stir: the game is playing on, and where
            # each value that changed has come to is somewhere it comes to in play.
            for watch in stirred:
                if _cycles(watch.variable):
                    continue
                place = _place(watch.variable)
                come_to = self._homes.setdefault(place, {})
                if watch.last not in come_to and len(come_to) >= HOMES_KEPT:
                    continue  # a number that roams: no more of its values are kept
                seen = come_to.get(watch.last, 0) + 1
                come_to[watch.last] = seen
                if seen == HOME_OFTEN and watch.last == watch.first and place not in self._said:
                    self._said.add(place)
                    self._home_goers.append(watch.variable.id)
        return tuple(events)

    def _keep_watch(self, watch: _Watch, var: Variable) -> None:
        """``watch`` follows ``var`` from now on: the guess it watched, grown into two
        bytes (T-1163). Where the watch began, whether it ever moved and its usual
        gain stay as they were. T-1131 left growing out because a watch made anew in
        mid-play took the score there for the score's start, and on the practice
        hopper every level's end then read as the game starting over. What was seen
        of the value is kept by place, and the place is read another way now: it all
        moves with it, so the rises the score row asks for are not counted afresh.
        A run of rises is not carried: this look counts none."""
        old, new = _place(watch.variable), _place(var)
        watch.variable = var
        _carry(self._homes, old, new)
        _carry(self._rises, old, new)
        for count in (self._low, self._high, self._rises_apart, self._falls, self._odd_rises):
            _carry(count, old, new)
        for places in (self._said, self._counts_down, self._began_anew, self._unpaid):
            if old in places:
                places.discard(old)
                places.add(new)
        self._rose_last.pop(old, None)

    def _times_home(self, watch: _Watch) -> int:
        """How often this value has come to its watch's first value in mid-play."""
        return self._times_at(watch, watch.first)

    def _times_at(self, watch: _Watch, value: int) -> int:
        """How often this value has come to ``value`` in mid-play."""
        return self._homes.get(_place(watch.variable), {}).get(value, 0)

    def _seen_at(self, var: Variable, value: int) -> None:
        """Keep the lowest, or the highest, a number with such a start was seen at."""
        if var.kind in _STARTS_LOW:
            place = _place(var)
            if value < self._low.get(place, value + 1):
                self._low[place] = value
        elif var.kind in _STARTS_HIGH:
            place = _place(var)
            if value > self._high.get(place, value - 1):
                self._high[place] = value

    def _lives_known(self) -> bool:
        """Is there a count of lives, still taken for one, that has been seen to fall?"""
        return any(
            v.kind is VariableKind.LIVES and _place(v) in self._lost_there
            for v in self._tracked_list
        )

    def _at_a_start(self, watch: _Watch, value: int) -> bool:
        """Is ``value`` where this value starts: where its watch began, or, for a
        number that counts up from its start, the lowest it had been seen at before
        now, and for lives and health the highest (T-1022)."""
        if value == watch.first:
            return True
        kind = watch.variable.kind
        if kind in _STARTS_LOW:
            return value == self._low.get(_place(watch.variable))
        if kind in _STARTS_HIGH:
            return value == self._high.get(_place(watch.variable))
        return False

    def _fell_below(self, var: Variable, before: int, value: int) -> bool:
        """Did this change take a count below nought (T-1053)?

        A count kept without a sign cannot read below nought: one taken from nought
        it reads the most its layout can hold (0 to 255 in a byte, 0 to 99 in a packed
        decimal one). No count gains that much in one step, so on a value that counts
        down (it has been seen to fall by exactly one) that change is a fall. Health is
        left out: it is filled up in play. A value that never fell by one is no count
        (a byte that switches between 0 and 255).
        """
        if before != 0 or var.kind is VariableKind.HEALTH:
            return False
        return value == var.most and _place(var) in self._counts_down

    def _judge(self, watch: _Watch, value: int, frame: int) -> list[GameEvent]:
        var = watch.variable
        before = watch.last
        name = var.display_name
        kind = var.kind
        out: list[GameEvent] = []
        below = self._fell_below(var, before, value)
        if value == before - 1:
            self._counts_down.add(_place(var))
        if var.id in self._asked:
            up = value > before and not below
            out.append(
                GameEvent(
                    EventKind.UP if up else EventKind.DOWN,
                    frame,
                    var.id,
                    f"{name} went down below nought (it reads {value})."
                    if below
                    else f"{name} went {'up' if up else 'down'} to {value}.",
                    before,
                    value,
                )
            )
        if kind not in TRACKED_KINDS:
            return out
        if kind is VariableKind.PROGRESS and value > before:
            out.append(
                GameEvent(
                    EventKind.PROGRESS, frame, var.id, f"{name} went up to {value}.", before, value
                )
            )
        elif kind is VariableKind.SCORE and value > before:
            gain = value - before
            if watch.typical_gain == 0.0:
                watch.typical_gain = float(gain)
            elif gain >= self._gain_factor * watch.typical_gain:
                out.append(
                    GameEvent(
                        EventKind.SCORE_GAIN,
                        frame,
                        var.id,
                        f"{name} jumped by {gain}.",
                        before,
                        value,
                    )
                )
            # Learn what an ordinary step looks like (big jumps pull it up slowly).
            watch.typical_gain += (min(gain, 4 * watch.typical_gain) - watch.typical_gain) * 0.2
        elif kind in (VariableKind.LIVES, VariableKind.HEALTH):
            if below:
                # The last life going, on a count of those in reserve: not one gained.
                out.append(
                    GameEvent(
                        EventKind.SETBACK,
                        frame,
                        var.id,
                        f"{name} fell below nought (it reads {value}).",
                        before,
                        value,
                    )
                )
            elif value < before:
                out.append(
                    GameEvent(
                        EventKind.SETBACK,
                        frame,
                        var.id,
                        f"{name} dropped to {value}.",
                        before,
                        value,
                    )
                )
            else:
                out.append(
                    GameEvent(
                        EventKind.RECOVERY, frame, var.id, f"{name} rose to {value}.", before, value
                    )
                )
        elif kind is VariableKind.FLAG:
            on = value != 0
            out.append(
                GameEvent(
                    EventKind.FLAG_ON if on else EventKind.FLAG_OFF,
                    frame,
                    var.id,
                    f"{name} switched {'on' if on else 'off'}.",
                    before,
                    value,
                )
            )
        return out


class EventLog:
    """The most recent events, newest last."""

    def __init__(self, capacity: int = 1000) -> None:
        if capacity < 1:
            raise ConfigurationError("capacity must be positive.")
        self._items: deque[GameEvent] = deque(maxlen=capacity)
        self._total = 0

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[GameEvent]:
        return iter(self._items)

    @property
    def total(self) -> int:
        """Events ever recorded, including ones that have scrolled off."""
        return self._total

    def extend(self, events: tuple[GameEvent, ...]) -> None:
        for e in events:
            self._items.append(e)
        self._total += len(events)

    def recent(self, n: int) -> tuple[GameEvent, ...]:
        if n < 0:
            raise ConfigurationError("n must not be negative.")
        return tuple(list(self._items)[-n:]) if n else ()

    def count(self, kind: EventKind) -> int:
        return sum(1 for e in self._items if e.kind is kind)

    def since(self, frame: int) -> tuple[GameEvent, ...]:
        return tuple(e for e in self._items if e.frame >= frame)

    def clear(self) -> None:
        self._items.clear()
        self._total = 0


__all__ = [
    "CYCLES",
    "HOMES_KEPT",
    "HOME_OFTEN",
    "RESET_NEEDS",
    "RESET_SHARE",
    "RESET_SURE",
    "EventDetector",
    "EventKind",
    "EventLog",
    "GameEvent",
]
