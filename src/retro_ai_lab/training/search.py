"""Trying the small changes to what it did until one gets past (T-1006).

When the AI loses a life, the go has a save from a little earlier and the list
of moves made since (:mod:`retro_ai_lab.training.moments`). :func:`find_way`
plays that list again from the save with one small change at a time
(:mod:`retro_ai_lab.training.ways`), off the record
(:mod:`retro_ai_lab.training.trial`), until one stays alive and reaches ground
the go had not been on. Where the screen has stood still for a good while there
is no such ground to reach, and one that stays alive is the way (T-1058).

A try is played blind first: no screenshot, one read of the life values a step.
Most tries lose the life again, and that is all there is to know about them.
One that stays alive is played once more with a screen watch, because alive is
not enough (standing still stays alive): it is the way only if the watch counts
new ground. Every play, blind or looked at, counts against the budget, so a
search always ends.

The prototype found a way in 9 to 142 tries where there was one, all of them a
move one button from the one made, held 4 to 16 steps.

What it did is not always worth changing (T-1012). A learner that wandered
about before the life went (back a little, a jump too early, a button that
does nothing) leaves a list no single small change gets across with: a third
of the searches on the practice game found nothing, nearly all of them that
way. So a search that is given a plain move, the one that has paid best,
tries the plain way first: that move held from the save, and where that loses
the life, the same small changes to it. Measured on 179 searches it finds a
way in 86% against 70% and sooner (median try 19 and 43 against 42 and 54);
the two together find one in 97%. The plain way has half the tries at most,
and what it did has the rest: it is what gets past where an earlier jump has
to stay in, and where the plain way only walks into a wall.

Some places want two changes (T-1059): a jump onto something and another off
it, or one gap close behind another. Every single change loses the life there
and the blind play throws it out with the rest. A search says when it has
come to the end of its list of changes to what it did (:attr:`Search.lapped`),
and one told that this has happened about here (``deeper``) also goes on from
a change that got further: lost all the same, but later than waiting as long
as the change lasts could have put it off, and, looked at once, on new ground.
The small changes after it are tried on the moves that try made, and the
first that gets past is the way, with both changes.

Where even that finds nothing (three gaps close together), the change that
got furthest is not thrown away (T-1060): the search hands it back as a part
of the way (:attr:`Search.part`), to be played up to before its own loss was
settled and searched on from where the life then goes.

"Ground the go had not been on" is, since T-1062, ground the life had not been on
(:attr:`~retro_ai_lab.training.trial.Outcome.ground`): the same ground until the
game first puts the player back at a place's door, and after that the only kind
there is within reach. Nothing else of a search is changed by it.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.training.trial import PAST, Outcome, play
from retro_ai_lab.training.vision import DEFAULT_LOOK_EVERY, ScreenWatch
from retro_ai_lab.training.ways import HOLDS, Change, carry, changes
from retro_ai_lab.understanding.knowledge import Variable

log = logging.getLogger(__name__)

BUDGET = 120  # plays a search may make
CARRY_ON = 20  # steps a try runs on past where the life went
# Of the budget: the most the plain way may use (T-1012). And of the time a search
# after a life lost may take: the plain way's changes start no play after it (T-1043).
PLAIN_SHARE = 0.5
# Waiting for an opening (T-1086): the steps it lets go of everything for, shortest
# first; how long the move after that is held; and of the budget and of the time a
# search may take, the most that list may use.
WAITS = (2, 4, 6, 8, 10, 12, 14, 16)
WAIT_HOLD = 16
WAIT_SHARE = 0.5

# Where in one of its lists of changes a search begins, and where it stopped (T-1042):
# the number of the hold in ``HOLDS``, and how many steps before the last step a change
# may be placed at. The two mean the same in the list of another go, whose saved moment
# lies elsewhere and whose trace is another length; a count of changes does not.
Spot = tuple[int, int]
TOP: tuple[Spot, Spot] = ((0, 0), (0, 0))  # both lists from their start


@dataclass(frozen=True, slots=True)
class Way:
    """A change that got past."""

    moves: tuple[int, ...]  # what to play from the save: the changed trace and on
    change: Change
    tries: int  # plays the search had made when it was found, its own two included
    ground: int  # steps of new ground the watch counted along it
    # The plain way (T-1012): the move held all the way, when the change is to that and
    # not to what it did, and the step holding it lost the life at. With no life lost
    # there is nothing to change: the change is then that move, held from the start.
    # At a standstill (T-1018) no life is lost either, and the change is to the plain
    # way where holding it stood still too.
    plain: int | None = None
    lost_at: int | None = None
    # A way of two changes (T-1059): the change this one comes after, where no single
    # change got past and one that lost the life later and further on was searched on
    # from. ``change`` is then placed in the moves that one made.
    first: Change | None = None


@dataclass(frozen=True, slots=True)
class Known:
    """A change that got past about here in an earlier search (T-1072), told from the
    loss it was made before: the move, the steps it was held, and how many steps
    before the life went (or would have gone) it began.

    A search places its changes by the step the loss was settled at, and that step is
    asked of the game anew at every loss: the same place can give it a step apart
    from one go to the next, and a list of changes two steps apart then never comes
    to the change that got past the last time. The loss itself is where the danger
    is, so that is what the change is told from. ``plain`` is the move that was held
    in place of what the AI did (the plain way) where the change was made to that,
    and the loss is then the one holding it comes to."""

    move: int
    hold: int
    before: int
    plain: int | None = None


@dataclass(frozen=True, slots=True)
class Tally:
    """What the changes a search played came to, where it found no way (T-1073).

    Each change it played is counted once, by what became of it: it lost the life no
    later than the life went (or would have gone) without it, or later; it kept the
    life, was looked at and got nowhere new; or it kept the life and was not looked at,
    the tries or the time being up. A change played again (one that got past before,
    T-1072, which the lists come to as well) is counted each time. ``latest`` is how
    many steps later than without it the latest loss came, and ``ground`` the most new
    ground the watch counted on a change that kept the life (:data:`PAST` is getting
    past). A search that gets nowhere for want of new ground tells a different story
    from one where every change runs into the same loss."""

    sooner: int = 0
    later: int = 0
    latest: int = 0
    nowhere: int = 0
    ground: int = 0
    unseen: int = 0

    @property
    def changes(self) -> int:
        return self.sooner + self.later + self.nowhere + self.unseen


@dataclass(frozen=True, slots=True)
class Search:
    """What a search came to."""

    way: Way | None
    tries: int  # plays made, blind and looked at
    # How long it took (T-1008). Not part of what was found: two searches that
    # find the same in the same tries are the same search.
    seconds: float = field(default=0.0, compare=False)
    out_of_time: bool = False  # it stopped because its time was up, not its tries
    # Where it stopped in the plain way's list and in the list of changes to what it
    # did (T-1042): the change it would have played next, or the one that got past. A
    # list gone through whole, or not gone into, is where the search began in it. Like
    # the time, not part of what was found.
    stopped_at: tuple[Spot, Spot] = field(default=TOP, compare=False)
    # The list of changes to what it did was gone through to its end (T-1059): begun
    # at the top and finished, or begun further down and come round. With the searches
    # before it about there, every one of those changes has then been tried once.
    lapped: bool = field(default=False, compare=False)
    # Where it stopped in a list of second changes (T-1059), for the plain way's list
    # and for the other: the change it would have played next after the first change
    # ``stopped_at`` names. The top where it stopped in none.
    deeper_at: tuple[Spot, Spot] = field(default=TOP, compare=False)
    # A part of the way (T-1060), where the search went deeper and found none: the
    # change that lost the life later and furthest on, with its moves up to before its
    # own loss was settled. Played, the life goes further on, and a search there may
    # find the rest. None where no such change was looked at, and with a way.
    part: Way | None = field(default=None, compare=False)
    # The way is the change that got past about here before (T-1072, ``known``), and
    # not one from the lists. Like the time, not part of what was found.
    again: bool = field(default=False, compare=False)
    # The way is one that got past another place (T-1085, ``elsewhere``), played as
    # it was there. Like the time, not part of what was found.
    borrowed: bool = field(default=False, compare=False)
    # The way waited for an opening (T-1086, ``wait``): it let go of everything for a
    # while and then held a move near the plain one. Like the time, not part of what
    # was found.
    waited: bool = field(default=False, compare=False)
    # What the changes it played came to (T-1073), where it found no way. Like the
    # time, not part of what was found.
    tally: Tally | None = field(default=None, compare=False)


def tell(search: Search) -> None:
    """Say in the log what the changes of a search for nothing came to (T-1073), on
    this module's logger: a line after the one the runner says of the search."""
    t = search.tally
    if search.way is not None or t is None:
        return
    if t.changes == 0:
        log.info("It played no change: there was nothing of what it did to change.")
        return
    log.info(
        "The %d change%s it played came to this: %d lost the life no later than it went, "
        "%d lost it later (the latest %d step%s later), %d kept it and got nowhere new "
        "(at most %d step%s of new ground, where %d is getting past), and %d kept it and "
        "%s not looked at, the tries or the time being up.",
        t.changes,
        "" if t.changes == 1 else "s",
        t.sooner,
        t.later,
        t.latest,
        "" if t.latest == 1 else "s",
        t.nowhere,
        t.ground,
        "" if t.ground == 1 else "s",
        PAST,
        t.unseen,
        "was" if t.unseen == 1 else "were",
    )


class _Got(NamedTuple):
    """A change that got past, as a part of a search hands it on."""

    change: Change
    moves: tuple[int, ...]
    ground: int
    first: Change | None = None  # the change it comes after, in a way of two (T-1059)


def _whole(value: object, what: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ConfigurationError(f"{what} must be a whole number, {least} or more.")
    return value


def _spots(value: object, what: str = "begin_at") -> tuple[Spot, Spot]:
    def whole(number: object) -> bool:
        return isinstance(number, int) and not isinstance(number, bool) and number >= 0

    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(not isinstance(spot, tuple) or len(spot) != 2 for spot in value)
        or any(not whole(number) for spot in value for number in spot)
    ):
        raise ConfigurationError(
            f"{what} is two pairs, for the plain way's list and for the list of changes "
            "to what it did: the number of the hold, and the steps before the last step "
            "a change may be placed at, both whole numbers from 0."
        )
    return value


def find_way(
    connection: ConnectionService,
    slot: str,
    trace: Sequence[int],
    space: ActionSpace,
    *,
    frames_per_step: int,
    lives: Sequence[Variable],
    watch: Callable[[], ScreenWatch],
    budget: int = BUDGET,
    carry_on: int = CARRY_ON,
    look_every: int = DEFAULT_LOOK_EVERY,
    seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    plain: int | None = None,
    stood: bool = False,
    enough: Callable[[Outcome], bool] | None = None,
    live: int | None = None,
    begin_at: tuple[Spot, Spot] = TOP,
    still: bool = False,
    deeper: bool = False,
    deeper_at: tuple[Spot, Spot] = TOP,
    known: Known | None = None,
    elsewhere: Sequence[tuple[Known, ...]] = (),
    wait: bool = False,
) -> Search:
    """Look for a small change to ``trace``, played from the save in ``slot``, that
    stays alive and reaches new ground.

    ``trace`` is what the AI did from the save to the step the life went.
    ``lives`` are the values whose going down is a life lost; ``watch`` gives a
    fresh screen watch for one try each time it is called (the go's
    :meth:`ScreenWatch.trial`). The game is left wherever the last try ended:
    putting it back is the caller's, and so is an emulator error.

    On a real emulator a try costs real time. With ``seconds``, no play is started
    once that long has passed on ``clock`` since the search began (T-1008); a play
    in flight is finished. After a life lost, no change to the plain way is started
    once ``PLAIN_SHARE`` of that time has passed (T-1043): the changes to ``trace``
    have what is left.

    With ``plain``, a move, the plain way is tried first (T-1012): that move held
    for as long as the trace and the carry-on. Alive and on new ground, it is the
    way. Where it loses a life, the small changes are tried on the plain moves up
    to that step, with at most ``PLAIN_SHARE`` of the budget; after that, and at
    once where the plain way stays alive and gets nowhere new, the changes to
    ``trace``. Moves played once are not played again and cost no try.

    With ``stood`` the search is for a way on from where the AI stood still with no
    life lost (T-1018), and ``trace`` is what it did up to shortly after it came to
    the spot. Where the plain way stays alive and gets nowhere new (a wall), the
    small changes to the plain way are tried before the changes to ``trace``, and
    both from the start forwards: the earliest that gets on has the least standing
    in it. At a
    wall nearly every change stays alive, so the blind play weeds out next to
    nothing and every try would cost a play under the watch, some twenty times a
    blind one. So the blind play of a change also takes the screen it ends on, and a
    change that ends on the very screen a play that got nowhere ended on (holding
    the plain move, or an earlier change that was looked at) has got nowhere
    either: it is not looked at.

    ``enough`` is asked of every try that stayed alive and counted new ground, and
    False says it is no way all the same. After a life lost nobody asks: past the
    place is enough. At a standstill the caller asks that the try ended out of the
    spot it stood about: a hop of two steps and standing again is no way on.

    ``live`` is how many steps of ``trace`` come before the loss was settled
    (:func:`retro_ai_lab.training.chance.last_chance`, T-1031): a game plays a loss
    out for a while before its counter drops, and nothing pressed in that while
    changes anything. The changes to ``trace`` are then placed before that step
    only, and the changes to the plain way as many steps before the step it loses
    the life at as that step lies before the end of ``trace``: the game takes as
    long over that loss. With 0 there is nothing of what it did to change, and the
    plain way is played the once.

    A search has tries, and with ``seconds`` time, for part of its lists only, and
    one that begins each list at the top makes the same tries at a place go after
    go (T-1042). ``begin_at`` is where an earlier search for nothing at the place
    stopped (its :attr:`Search.stopped_at`): each list is begun at the first
    change at or past its spot, comes round to its start at its end, and stops
    where it began. Not for a search at a standstill.

    ``still`` says the screen has not scrolled for a good while (T-1058,
    :attr:`~retro_ai_lab.observation.ground.Ground.still`): a game of one screen, or
    a room that stands still. There is no new ground to reach there, so no try could
    ever be the way. A life is not lost there for want of ground but to something
    that came at the player, so the first play that keeps the life to its end is the
    way: the plain way held, or the first small
    change. It is not played again under a watch, none is asked for, and its ground
    is 0. Not for a search at a standstill, where no life was lost and staying alive
    tells nothing.

    ``deeper`` says the single changes have been gone through about here for nothing
    (T-1059, :attr:`Search.lapped` of an earlier search): the place wants two, a jump
    onto something and another off it, or one gap close behind another. A change that
    loses the life all the same is then a step on the way where it lost it later than
    waiting as long as it lasts could have put it off, and, played once more under a
    watch, on ground the go had not been on. The search goes on from it: the small
    changes to the moves that try made, placed after the change and before its own
    loss was settled, and the first of them that gets past is the way, with the two
    changes (:attr:`Way.first`). ``deeper_at`` is where an earlier search stopped in
    such a list (its :attr:`Search.deeper_at`), for the first change it stopped at.
    Not at a standstill; and where ``still`` says there is no new ground, no step on
    can be told and none is looked for.

    A search that went deeper and found no way hands back a part of one (T-1060,
    :attr:`Search.part`): of the steps on it looked at, the one that got furthest (the
    earlier one where two got as far), with its moves up to before its own loss was
    settled, which is as far before that loss as ``live`` is before the end of
    ``trace``. Played, the life goes further on, and a search from there may find the
    rest: a place that wants three changes or more is got past a part at a time. No
    play is made for it. None without ``live``, and none where the change itself would
    not be over by then.

    ``known`` is the change that got past about here in an earlier search (T-1072),
    told from the loss it was made before. It is tried before the lists: one made to
    what the AI did before anything else, and one made to the plain way as soon as
    the plain way has been played and has lost the life (to the same plain move
    only). It is placed by its loss and not by ``live``, which can lie a step apart
    from one go to the next. Where it gets past again it is the way
    (:attr:`Search.again`), and the lists are left where they were. Where it does
    not, the search goes on as it would have without it: a try that lost the life
    is not held against the lists, which may come to the same change and go on from
    it. Not at a standstill.

    ``elsewhere`` are ways that got past other places (T-1085), each one change or
    two (:attr:`Way.first` and then :attr:`Way.change`), each change told from the
    loss its way was made before, as ``known`` is (the second of two can begin after
    it: less than one step before). They are tried in the order given,
    after ``known`` and before the plain way and the lists: each is placed on the
    trace and the carry-on, and one whose first change would begin before the trace
    or where the loss is settled (``live``) is passed over unplayed, as are moves
    already played. One that keeps the life and reaches new ground is the way
    (:attr:`Search.borrowed`). Each play counts against the tries and the time, and
    one that lost the life is not held against the lists, as with ``known``. Not at a
    standstill.

    ``wait`` asks the search to wait for an opening (T-1086) after those and before
    the plain way: something that moves (a walker pacing where the AI lands) has to
    be let by, timed to a step or two, which no single change does. The list: let go
    of everything (the move that holds no button) for each of ``WAITS`` steps, then
    hold a move near the plain one (one button more, :meth:`ActionSpace.near`; near
    the move the trace mostly made where there is no plain move) for ``WAIT_HOLD``
    steps, and carry on as every try does. It is placed at each step of the trace
    from the last before the loss was settled (``live``) back to the first; at each
    place the waits shortest first, and at each wait the near moves in their order.
    Each try is played blind and, where it keeps the life, under a watch; one that
    reaches new ground is the way, of two changes (the letting go is
    :attr:`Way.first`), and :attr:`Search.waited`. The list makes at most
    ``WAIT_SHARE`` of the budget's plays, and starts none once that share of the
    time has passed; moves already played are not played again, and a try that lost
    the life is not held against the lists. Controls with no move that holds nothing,
    or none near the plain one, have no such list. Not at a standstill, and not where
    ``still`` says there is no new ground to reach.
    """
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("A search needs the name of the save to start from.")
    if not trace:
        raise ConfigurationError("There is nothing it did to change.")
    if not lives:
        raise ConfigurationError(
            "A search needs a life or health value: without one nothing is seen to be lost."
        )
    if not callable(watch):
        raise ConfigurationError("watch must give a screen watch for a try when called.")
    _whole(budget, "The budget of tries", 1)
    _whole(carry_on, "carry_on", 0)
    _whole(frames_per_step, "frames_per_step", 1)
    _whole(look_every, "look_every", 1)
    if seconds is not None and (
        isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not seconds > 0
    ):
        raise ConfigurationError("The time a search may take must be a number above 0.")
    if not callable(clock):
        raise ConfigurationError("clock must give the time when called.")
    if not isinstance(stood, bool):
        raise ConfigurationError("stood must be true or false.")
    if enough is not None and not callable(enough):
        raise ConfigurationError("enough must say of a try whether it is a way, when called.")
    if live is not None:
        if isinstance(live, bool) or not isinstance(live, int) or not 0 <= live <= len(trace):
            raise ConfigurationError(
                "live must be a whole number from 0 to the number of steps it did."
            )
        if stood:
            raise ConfigurationError(
                "live is for a search after a life lost: at a standstill none was."
            )
    if not isinstance(still, bool):
        raise ConfigurationError("still must be true or false.")
    if still and stood:
        raise ConfigurationError(
            "still is for a search after a life lost: at a standstill none was, and "
            "staying alive tells nothing."
        )
    if not isinstance(deeper, bool):
        raise ConfigurationError("deeper must be true or false.")
    if deeper and stood:
        raise ConfigurationError(
            "deeper is for a search after a life lost: at a standstill none was."
        )
    if _spots(deeper_at, "deeper_at") != TOP and not deeper:
        raise ConfigurationError("deeper_at is for a search that goes deeper.")
    if _spots(begin_at) != TOP and stood:
        raise ConfigurationError(
            "begin_at is for a search after a life lost: one at a standstill begins at the top."
        )
    if known is not None:
        if not isinstance(known, Known):
            raise ConfigurationError("known is a change that got past before, or nothing.")
        if stood:
            raise ConfigurationError(
                "known is for a search after a life lost: at a standstill none was."
            )
        space[known.move]
        if known.plain is not None:
            space[known.plain]
        _whole(known.hold, "A known change's hold", 1)
        _whole(known.before, "A known change's steps before the loss", 1)
    if isinstance(elsewhere, (str, bytes)) or not isinstance(elsewhere, Sequence):
        raise ConfigurationError("elsewhere is a list of ways that got past other places.")
    if elsewhere and stood:
        raise ConfigurationError(
            "elsewhere is for a search after a life lost: at a standstill none is tried."
        )
    for other in elsewhere:
        if (
            not isinstance(other, tuple)
            or not 1 <= len(other) <= 2
            or not all(isinstance(c, Known) and c.plain is None for c in other)
        ):
            raise ConfigurationError(
                "Each way from elsewhere is one change or two that got past, made to what "
                "the AI did."
            )
        for n, c in enumerate(other):
            space[c.move]
            _whole(c.hold, "A change's hold", 1)
            if n == 0:
                _whole(c.before, "A change's steps before the loss", 1)
            elif isinstance(c.before, bool) or not isinstance(c.before, int):
                # The second change of two can begin after the loss the way was made
                # before: the first put that loss off (T-1059).
                raise ConfigurationError("A change's steps before the loss must be a whole number.")
    if not isinstance(wait, bool):
        raise ConfigurationError("wait must be true or false.")
    if wait and stood:
        raise ConfigurationError(
            "wait is for a search after a life lost: at a standstill none was."
        )
    if wait and still:
        raise ConfigurationError(
            "wait is for a search with new ground to reach: where the screen stands "
            "still the life kept is the way."
        )
    for move in trace:
        space[move]  # refuses a move the controls don't have, before anything is played
    if plain is not None:
        space[plain]
    began = clock()
    tries, late = 0, False

    def taken() -> float:
        return max(0.0, clock() - began)

    def may_play(until: float | None = None) -> bool:
        """Whether another play may start; says so when it is the time that is up.
        With ``until``, a list's own time (T-1043): not once that long has passed,
        which is not the search's time up. The clock is read once."""
        nonlocal late
        if tries >= budget:
            return False
        now = taken()
        late = seconds is not None and now >= seconds
        return not late and (until is None or now < until)

    played: set[tuple[int, ...]] = set()
    # The screens that plays which got nowhere new ended on (``stood``), as digests.
    nowhere: set[bytes] = set()

    def got_on(seen: Outcome) -> bool:
        """Alive and on ground the go had not been on, and ``enough`` where it is asked."""
        return seen.past and (enough is None or bool(enough(seen)))

    def ended_on(outcome: Outcome) -> bytes | None:
        if outcome.screen is None:
            return None
        return hashlib.blake2b(outcome.screen, digest_size=16).digest()

    deep = deeper and not still
    lapped = False
    # What the changes played came to (T-1073): lost no later, lost later, the most
    # steps later, kept and nowhere new, the most new ground, kept and not looked at.
    count = [0, 0, 0, 0, 0, 0]

    def lost(outcome: Outcome, end: int) -> None:
        """A change that lost the life, against ``end``, the step its base lost it at."""
        later = outcome.steps - end
        if later > 0:
            count[1] += 1
            count[2] = max(count[2], later)
        else:
            count[0] += 1

    def nowhere_new(seen: Outcome | None) -> None:
        """A change that kept the life and got nowhere new (``seen``: its look)."""
        count[3] += 1
        if seen is not None:
            count[4] = max(count[4], seen.ground)

    def unseen() -> None:
        count[5] += 1

    # The step on that got furthest (T-1060), cut before its own loss was settled, and
    # for one from the plain way's list the step the plain way lost the life at.
    kept: tuple[_Got, int | None] | None = None

    def again(base: Sequence[int]) -> _Got | None:
        """What got past about here before (T-1072), made to ``base``, which ends
        with the loss: the same change as many steps before that loss, if it gets
        past again. Two plays at most."""
        nonlocal tries
        assert known is not None
        at = len(base) - known.before
        if at < 0 or not may_play():
            return None
        change = Change(at, known.move, known.hold)
        moves = change.apply(base, carry_on)
        tries += 1
        blind = play(connection, slot, moves, space, frames_per_step=frames_per_step, lives=lives)
        if blind.lost:
            lost(blind, len(base))
            return None  # the lists may come to it, and go on from it (T-1059)
        if still:
            return _Got(change, moves, 0)
        if not may_play():
            unseen()
            return None
        played.add(moves)  # settled: the lists do not play it again
        tries += 1
        seen = play(
            connection,
            slot,
            moves,
            space,
            frames_per_step=frames_per_step,
            lives=lives,
            watch=watch(),
            look_every=look_every,
        )
        if got_on(seen):
            return _Got(change, moves, seen.ground)
        nowhere_new(seen)
        return None

    borrowed_moves: set[tuple[int, ...]] = set()  # played from ``elsewhere``

    def from_elsewhere(other: tuple[Known, ...]) -> _Got | None:
        """A way that got past another place (T-1085), placed on ``trace`` by the
        loss: what it gets here, if it gets past. Two plays at most, none where it
        does not fit or its moves were played."""
        nonlocal tries
        moves_on = [*trace, *([carry(trace)] * carry_on)]
        placed: list[Change] = []
        for c in other:
            at = len(trace) - c.before
            if at < 0 or (not placed and live is not None and at >= live):
                return None  # it would begin before the trace, or once nothing changes it
            if at >= len(moves_on):
                return None  # a second change past the end of the carry-on
            moves_on[at : at + c.hold] = [c.move] * c.hold
            placed.append(Change(at, c.move, c.hold))
        moves = tuple(moves_on[: len(trace) + carry_on])
        if moves in played or moves in borrowed_moves:
            return None
        borrowed_moves.add(moves)
        tries += 1
        blind = play(connection, slot, moves, space, frames_per_step=frames_per_step, lives=lives)
        if blind.lost:
            lost(blind, len(trace))
            return None
        first = placed[0] if len(placed) == 2 else None
        if still:
            played.add(moves)
            return _Got(placed[-1], moves, 0, first)
        if not may_play():
            unseen()
            return None
        played.add(moves)
        tries += 1
        seen = play(
            connection,
            slot,
            moves,
            space,
            frames_per_step=frames_per_step,
            lives=lives,
            watch=watch(),
            look_every=look_every,
        )
        if got_on(seen):
            return _Got(placed[-1], moves, seen.ground, first)
        nowhere_new(seen)
        return None

    def waited(until: float | None) -> _Got | None:
        """The first try of the list of waits (T-1086) that gets past, if one does
        within its share of the tries and of the time (``until``)."""
        nonlocal tries
        try:
            idle = space.index_of(())
        except ConfigurationError:
            return None  # no move that holds nothing: nothing to wait with
        presses = space.near(plain if plain is not None else carry(trace))
        limit = int(budget * WAIT_SHARE)
        if not presses or limit < 1:
            return None
        made = 0
        tried: set[tuple[int, ...]] = set()
        total = len(trace) + carry_on
        tail = carry(trace)
        for at in range((len(trace) if live is None else live) - 1, -1, -1):
            for wait_for in WAITS:
                for press in presses:
                    stretch = [*trace[:at], *([idle] * wait_for), *([press] * WAIT_HOLD)]
                    moves = (*stretch, *([tail] * (total - len(stretch))))
                    if moves in played or moves in tried:
                        continue
                    if made >= limit or not may_play(until):
                        return None
                    tried.add(moves)
                    made += 1
                    tries += 1
                    blind = play(
                        connection,
                        slot,
                        moves,
                        space,
                        frames_per_step=frames_per_step,
                        lives=lives,
                    )
                    if blind.lost:
                        lost(blind, len(trace))
                        continue
                    if made >= limit or not may_play(until):
                        unseen()
                        return None
                    played.add(moves)  # kept the life: settled, the lists do not play it
                    made += 1
                    tries += 1
                    seen = play(
                        connection,
                        slot,
                        moves,
                        space,
                        frames_per_step=frames_per_step,
                        lives=lives,
                        watch=watch(),
                        look_every=look_every,
                    )
                    if got_on(seen):
                        first = Change(at, idle, wait_for)
                        return _Got(
                            Change(at + wait_for, press, WAIT_HOLD), moves, seen.ground, first
                        )
                    nowhere_new(seen)
        return None

    def from_spot(listed: list[Change], spot: Callable[[Change], Spot], begin: Spot) -> int:
        """The first change at or past where a list is to begin; past its end is its
        start."""
        return next((i for i, change in enumerate(listed) if spot(change) >= begin), 0)

    def seek(
        base: Sequence[int],
        limit: int,
        upto: int | None = None,
        begin: Spot = (0, 0),
        until: float | None = None,
        begin2: Spot = (0, 0),
    ) -> tuple[_Got | None, Spot, Spot, bool]:
        """The first small change to ``base`` that gets past, with its moves and the
        new ground counted, while the tries stay under ``limit``; where in the list it
        stopped; where in a list of second changes (T-1059); and whether the list was
        gone through to its end. With ``upto`` the changes are placed before that step
        of ``base`` only (T-1031). The list is begun at ``begin`` (T-1042), and the
        second changes after the change there at ``begin2``. With ``until`` no play is
        started once the search has taken that long (T-1043): this list's time is up,
        which is not the search's."""
        nonlocal tries

        def go_on() -> bool:
            return tries < limit and may_play(until)

        def watched(moves: tuple[int, ...]) -> Outcome:
            return play(
                connection,
                slot,
                moves,
                space,
                frames_per_step=frames_per_step,
                lives=lives,
                watch=watch(),
                look_every=look_every,
            )

        def step_on(
            first: Change, moves: tuple[int, ...], begin: Spot
        ) -> tuple[_Got | None, Spot | None]:
            """A change that lost the life later than waiting could have put it off
            (T-1059): whether it is a step on the way, and the first small change after
            it that gets past. Or where in that list the tries or the time ran out."""
            nonlocal tries, kept
            if not go_on():
                return None, begin
            tries += 1
            seen = watched(moves)
            if not seen.lost or seen.ground < PAST:
                return None, None  # the same loss, a little later: no step on
            stone = moves[: seen.steps]
            # Its loss takes as long to play out as the one at the end of ``base``.
            upto2 = None if upto is None else seen.steps - (len(base) - upto)
            after = first.at + first.hold
            # Should no way be found, the one of these that got furthest is a part of
            # it (T-1060): its moves up to where its own loss was settled, as long as
            # the whole change comes before that.
            more = kept is None or seen.ground > kept[0].ground
            if upto2 is not None and upto2 >= after and more:
                kept = (
                    _Got(first, stone[:upto2], seen.ground),
                    None if base is trace else len(base),
                )
            listed = [c for c in changes(stone, space, upto=upto2) if c.at >= after]
            # The move that got it a step on is tried first to get it on from there (a
            # jump after a jump), and then the others.
            listed.sort(key=lambda c: c.move != first.move)
            last = (len(stone) if upto2 is None else min(len(stone), upto2)) - 1

            def spot(change: Change) -> Spot:
                other = len(HOLDS) if change.move != first.move else 0
                return other + HOLDS.index(change.hold), last - change.at

            start = from_spot(listed, spot, begin)
            for change in listed[start:] + listed[:start]:
                further = change.apply(stone, carry_on)
                if not go_on():
                    return None, spot(change)
                tries += 1
                blind = play(
                    connection, slot, further, space, frames_per_step=frames_per_step, lives=lives
                )
                if blind.lost:
                    lost(blind, len(stone))
                    continue
                if not go_on():
                    unseen()
                    return None, spot(change)
                tries += 1
                on = watched(further)
                if got_on(on):
                    return _Got(change, further, on.ground, first), None
                nowhere_new(on)
            return None, None

        if upto is not None and upto < 1:
            # The loss was settled before the first step: nothing to change.
            return None, begin, (0, 0), False
        # At a standstill the earliest change that gets on is tried first: it is the
        # one with the least standing in it (T-1018). And a hold is played out whole:
        # the trace ends where it came to stand, with no room in it for a long one.
        listed = list(changes(base, space, early=stood, whole=stood, upto=upto))
        last = (len(base) if upto is None else min(len(base), upto)) - 1

        def spot(change: Change) -> Spot:
            return HOLDS.index(change.hold), last - change.at

        # The first change at or past where it is to begin; past the list's end is
        # its start. Then round the list once.
        start = from_spot(listed, spot, begin)
        ended = False
        for number, change in enumerate(listed[start:] + listed[:start]):
            if number == len(listed) - start:
                ended = True  # the changes from the top on come round again
            moves = change.apply(base, carry_on, whole=stood)
            if moves in played:
                continue  # the other part of the search has been here
            if not go_on():
                return None, spot(change), (0, 0), ended
            tries += 1
            blind = play(
                connection,
                slot,
                moves,
                space,
                frames_per_step=frames_per_step,
                lives=lives,
                end=stood,
            )
            if blind.lost or ended_on(blind) in nowhere:
                played.add(moves)  # lost, or where getting nowhere ended up (T-1018)
                if blind.lost:
                    lost(blind, len(base))
                else:
                    nowhere_new(None)
                # Lost, but later than waiting as long as the change lasts could have
                # put it off: where single changes got nowhere, searched on from. (Not
                # at a standstill, so it is here for the life lost.)
                if deep and blind.steps - len(base) > change.hold:
                    second = begin2 if spot(change) == begin else (0, 0)
                    got, cut = step_on(change, moves, second)
                    if got is not None:
                        return got, spot(change), (0, 0), ended
                    if cut is not None:
                        return None, spot(change), cut, ended
                continue
            if still:
                # No new ground to reach on a screen that never scrolls: the life
                # kept is the whole of getting past (T-1058).
                played.add(moves)
                return _Got(change, moves, 0), spot(change), (0, 0), ended
            if not go_on():
                # Alive and not looked at yet: not settled, so not marked as played.
                unseen()
                return None, spot(change), (0, 0), ended
            played.add(moves)
            tries += 1
            seen = watched(moves)
            if got_on(seen):
                return _Got(change, moves, seen.ground), spot(change), (0, 0), ended
            nowhere_new(seen)
            end = ended_on(blind)
            if end is not None:
                nowhere.add(end)
        # The whole list, for nothing: the next begins where this did.
        return None, begin, (0, 0), True

    share = int(budget * PLAIN_SHARE)
    plain_at, trace_at = begin_at
    plain_on, trace_on = deeper_at
    if known is not None and known.plain is None:
        once = again(trace)
        if once is not None:
            way = Way(once.moves, once.change, tries, once.ground)
            return Search(way, tries, taken(), stopped_at=begin_at, again=True)
    for other in elsewhere:
        if not may_play():
            break
        borrowed = from_elsewhere(other)
        if borrowed is not None:
            way = Way(borrowed.moves, borrowed.change, tries, borrowed.ground, first=borrowed.first)
            return Search(way, tries, taken(), stopped_at=begin_at, borrowed=True)
    if wait and may_play():
        got = waited(None if seconds is None else seconds * WAIT_SHARE)
        if got is not None:
            way = Way(got.moves, got.change, tries, got.ground, first=got.first)
            return Search(way, tries, taken(), stopped_at=begin_at, waited=True)
    if plain is not None and share >= 1 and may_play():
        held = (plain,) * (len(trace) + carry_on)
        tries += 1
        first = play(
            connection,
            slot,
            held,
            space,
            frames_per_step=frames_per_step,
            lives=lives,
            end=stood,
        )
        if first.lost:
            lost(first, len(trace))
            base = (plain,) * first.steps
            if known is not None and known.plain == plain:
                once = again(base)
                if once is not None:
                    way = Way(
                        once.moves,
                        once.change,
                        tries,
                        once.ground,
                        plain=plain,
                        lost_at=first.steps,
                    )
                    return Search(way, tries, taken(), stopped_at=begin_at, again=True)
            # Its loss takes as long to play out as the one at the end of the trace.
            upto = None if live is None else first.steps - (len(trace) - live)
            # Half the tries, and half the time (T-1043): on a real emulator the time
            # is up long before the tries, and the plain way's half of the tries was
            # then the whole search.
            its_time = None if seconds is None else seconds * PLAIN_SHARE
            got, plain_at, plain_on, _ = seek(base, share, upto, plain_at, its_time, plain_on)
            if got is not None:
                way = Way(
                    got.moves,
                    got.change,
                    tries,
                    got.ground,
                    plain=plain,
                    lost_at=first.steps,
                    first=got.first,
                )
                return Search(way, tries, taken(), stopped_at=(plain_at, trace_at))
        elif still:
            way = Way(held, Change(0, plain, len(trace)), tries, 0, plain=plain)
            return Search(way, tries, taken(), stopped_at=begin_at)
        elif tries < share and may_play():
            tries += 1
            seen = play(
                connection,
                slot,
                held,
                space,
                frames_per_step=frames_per_step,
                lives=lives,
                watch=watch(),
                look_every=look_every,
            )
            if got_on(seen):
                way = Way(held, Change(0, plain, len(trace)), tries, seen.ground, plain=plain)
                return Search(way, tries, taken(), stopped_at=begin_at)
            nowhere_new(seen)
            if stood:
                # It stood still and holding the plain move stands still too (a wall):
                # the small changes to the plain way, a jump at some step of it. The
                # screen this ended on is what getting nowhere looks like.
                played.add(held)
                end = ended_on(first)
                if end is not None:
                    nowhere.add(end)
                got, _, _, _ = seek((plain,) * len(trace), share)
                if got is not None:
                    way = Way(got.moves, got.change, tries, got.ground, plain=plain)
                    return Search(way, tries, taken())
        else:
            unseen()
    if not late:
        got, trace_at, trace_on, lapped = seek(trace, budget, live, trace_at, None, trace_on)
        if got is not None:
            way = Way(got.moves, got.change, tries, got.ground, first=got.first)
            return Search(way, tries, taken(), stopped_at=(plain_at, trace_at))
    part: Way | None = None
    if kept is not None:
        got, lost_at = kept
        part = Way(
            got.moves,
            got.change,
            tries,
            got.ground,
            plain=None if lost_at is None else plain,
            lost_at=lost_at,
        )
    stopped, stopped_on = (plain_at, trace_at), (plain_on, trace_on)
    tally = Tally(*count)
    return Search(None, tries, taken(), late, stopped, lapped, stopped_on, part, tally=tally)


__all__ = [
    "BUDGET",
    "CARRY_ON",
    "PLAIN_SHARE",
    "TOP",
    "WAITS",
    "WAIT_HOLD",
    "WAIT_SHARE",
    "Known",
    "Search",
    "Spot",
    "Tally",
    "Way",
    "find_way",
    "tell",
]
