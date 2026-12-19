"""The best way played so far, to begin the next go with (T-1014, T-1015).

A go that loses a life goes back and finds a way past (T-1007), three times a
go at most. Nothing of that helped the next go: it met the same places and
spent its three searches on them again, so however long a go might last it
never got past the first few. A person who has found the way through the
start of a level does not look for it again each time: they play what they
know and practise where it ends.

So the runner keeps the moves of the go that was paid the most, up to the step
at which it had been paid the most, and the next go, which starts from the same
saved spot, begins by playing them. What a go is paid is the person's rewards
added up (T-1015; it was the new ground counted off the screen, and on a game
whose point is not getting far the AI replayed a way to nowhere): a way is only
remembered for what the person pays for, and with nothing paid above zero there
is no way. Played again from the same save a
game does the same again, so the go arrives at the end of what it knows alive
and with its searches unused. The moves go through the ordinary step each
time: they are practice for the learner too.

This module is the bookkeeping and nothing else: no emulator, no game and no
button is named here.

- The *way* is what is remembered: moves from the start, and what the go had
  been paid after each.
- The *story* is the go being played: the same, so far.

Only moves the AI made itself can be played again. A step somebody else drove,
or a button pressed to get a stuck game going, ends the story where it is.

A way is worth what it is paid now (T-1026). What a go is paid changes under it:
the AI drops a guess a reward went by, a goal is reached once and for all. A way
remembered with such pay in it kept the old figure, and no later go could match
it: on one practice level nine goes in a row got further than the way and were
turned down. So while a go plays the way it began with, the route notes what the
go has been paid after each step of it, and a go that played all of it and was
paid less for it than the way was remembered for makes the way again: that go's
figures, up to the step at which it had been paid the most. A way paid as much
at its end as it was remembered for, or more, is left as it is: played again a
way is often paid more (the go that found it went back, and ground walked again
is not paid twice), and that says nothing against it.

For the same reason pay can go without a replay showing it, so each step's pay
is kept by what paid it (T-1027): the reward rows it came from and each one's
share. When a row goes (:meth:`Route.gone`), what it paid is taken out of the
way's figures, of the story's and of the notes above, step by step, and a way
that lost something ends where what is left pays the most.

A place that keeps costing a life is come at from further back (T-1029). A go
that loses a life and finds no way past ends its story a lead before the loss,
and the way with it, so the next go arrives short of the place, alive. It
arrives with as little room as the go before, though, and what failed there
fails again: on one practice level the way stayed within twenty steps of the
same length for eight goes.
So the route notes the step of the story at which each such loss stood
(:meth:`Route.loss_stands`), and every earlier one at about the same place
doubles the lead, three times at most: the AI's own play starts from further
back each time, and arrives at the place differently. A place is told by how
many steps in it lies, which is all the route knows of it: that holds while
the go arrives by the way it remembers.

A way the AI no longer plays to its end is not held against it for ever (T-1167).
A go that leaves the way before its end (it saw a life going and went back into
it) is measured against what the way was remembered for, and no go that plays
all of it comes to put that figure right. Where nothing differs from go to go
that never ends: on one game twelve goes running began with the same 299 steps,
left them at the same step and were paid the same, less than the way's old
figure. So the route notes where such a go left the way, how long its story was
and the most it was paid, and when the next go ends the same the steps of the way
it does not play are dropped. What is left is paid what this go was paid for it,
and the story is measured against that.

A cut for a lost life is a trial (T-1168). The way ends a lead before a loss no
way past was found for, and before a life that went while it was being played,
so that the next go comes at the place from further back. The steps cut were
gone whether or not that go did any better, and cut after cut the way wore
away: on nine games it rose for a few goes and then shrank, and the play with
it. So the way as it was is kept aside when it is cut (:attr:`Route.aside`),
with what it is paid now as far as the go has shown, and when the go after ends,
whatever is remembered then is held against it: paid less, the way kept aside
is the way again; paid as much or more, it is dropped.

A way played whole for the same result is left earlier (T-1177). Where what
follows the way's end never pays more (it runs into the last life, or the AI's
own play from there is the same each time), every go is the same go: on one
game six goes running played 1,534 remembered steps and 600 more for nothing.
So the route notes a go that played the whole way, at least 32 steps more, and
did no better, by the length of its story, and the next such go as long cuts the end of the way as
such a trial, twice as far for each cut since the way was last bettered: the
next go plays on from an earlier moment. And T-1167's pair of goes that leave the
way at the same step need no longer be paid the same: what a go is paid drifts
from go to go as rewards come and go, and where it left and how long it was say
that the rest of the way is not played.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable
from typing import Any

from retro_ai_lab.core import ConfigurationError


def _whole(value: object, what: str, least: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ConfigurationError(f"{what} must be a whole number, {least} or more.")
    return value


def _amount(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{what} must be a number.")
    return float(value)


# A press that got a screen that stood still going (T-1123): no learner's move. The way
# holds it at its step, and :meth:`Route.woke` is how it gets there; :meth:`Route.did`
# takes the learner's moves only, and the way is written down with the steps it was at
# under "woke".
WAKE = -1


SAME_PLACE = 2  # leads either side of a loss within which another was at the same place
DOUBLINGS = 3  # the most the lead is doubled: eight times as far at the fourth loss
AGAIN_LEAD = 32  # steps off the end of a way played whole for the same result (T-1177)
BACKS_MOST = 3  # times running a way kept aside is taken back; then the trial stands (T-1178)
# Goes ended without the way getting better, after which it is stale (T-1184).
STALE_AFTER = 3

Part = tuple[str, float]  # a reward row's id, and what it paid at one step
Parts = tuple[Part, ...]


def _parts(value: object) -> Parts:
    wrong = "What paid for a step is a list of (reward row, amount)."
    if not isinstance(value, Iterable):
        raise ConfigurationError(wrong)
    out: list[Part] = []
    for part in value:
        if not isinstance(part, tuple) or len(part) != 2 or not isinstance(part[0], str):
            raise ConfigurationError(wrong)
        out.append((part[0], _amount(part[1], "What a reward row paid")))
    return tuple(out)


def _woke_written(value: object, steps: int) -> list[int]:
    """The steps of a way written down that are wake presses (T-1123)."""
    if not isinstance(value, list):
        raise ConfigurationError("A way written down has a list of the steps it woke at.")
    woke = [_whole(at, "The step a wake press was at") for at in value]
    if any(at >= steps for at in woke) or len(set(woke)) != len(woke):
        raise ConfigurationError("A way written down woke at steps of its own, once each.")
    return woke


def _parts_written(value: object) -> Parts:
    """What paid for a step, as :meth:`Route.to_dict` wrote it: pairs as lists."""
    wrong = "What paid for a step is written as a list of [reward row, amount]."
    if not isinstance(value, list):
        raise ConfigurationError(wrong)
    if any(not isinstance(part, list) for part in value):
        raise ConfigurationError(wrong)
    return _parts(tuple(part) for part in value)


def _take_out(paid: list[float], by: list[Parts], rows: frozenset[str]) -> set[str]:
    """Take what ``rows`` paid out of ``paid`` (a running total, step by step) and out
    of ``by`` (what paid each step). Returns the rows that had paid for something."""
    found: set[str] = set()
    off = 0.0
    for at, parts in enumerate(by):
        off += sum(amount for row, amount in parts if row in rows)
        found.update(row for row, _ in parts if row in rows)
        by[at] = tuple(part for part in parts if part[0] not in rows)
        paid[at] -= off
    return found


class Route:
    """The remembered way, and the story of the go being played."""

    def __init__(self) -> None:
        self._unbettered = 0  # goes ended since the way last got better (T-1184)
        self._start: Hashable | None = None  # where the remembered way starts from
        self._moves: list[int] = []
        self._paid: list[float] = []  # what the go had been paid after each move of the way
        self._by: list[Parts] = []  # and what paid for each (T-1027)
        self._story: list[int] = []
        self._story_paid: list[float] = []
        self._story_by: list[Parts] = []
        self._live = False  # the story can still be added to
        self._playing = 0  # steps of the way this go began with
        # What this go had been paid after each step of the way, noted for as long as
        # it has played nothing but the way (T-1026).
        self._again: list[float] = []
        self._again_by: list[Parts] = []
        self._on_way = False
        self._shortened = 0
        # The steps of the story at which a loss stood, go after go from this start
        # (T-1029).
        self._stood: list[int] = []
        # The steps of the story at which a life went that nothing tried from the go's
        # start kept, and the way was kept through it (T-1120). Not written down.
        self._passed: list[int] = []
        # The steps of the story at which a loss stood whose cut left nothing of the
        # story: the go after came at the place from its first step (T-1127). Not
        # written down.
        self._bare: list[int] = []
        # Where the last go left the way it began with and how long its story was, if
        # it left it and did no better (T-1167; what it was paid is no part of it since
        # T-1177). Not written down.
        self._left: tuple[int, int] | None = None
        self._unplayed = 0
        # The way as it was before it was cut for a lost life (its moves, pay and
        # what paid), until the go after has shown whether it does better (T-1168).
        # Not written down.
        self._aside: tuple[list[int], list[float], list[Parts]] | None = None
        self._trial = False  # this go began with a way cut for a lost life
        self._restored = 0
        # The length of the story of the last go that played the whole way and did no
        # better, how often the way's end was cut for that since it was last bettered,
        # and the steps the last go's end cut so (T-1177). Not written down.
        self._same: int | None = None
        self._same_way = 0  # how long the way was when that go was noted
        self._same_cuts = 0
        self._again_cut = 0
        self._backs = 0  # times running a way kept aside was taken back (T-1178)
        self._let_stand = 0
        self._earlier = False  # the way kept aside was cut so, not for a lost life
        self._over = True  # no go is being played: end() has nothing to note

    # ------------------------------------------------------------ what is remembered

    @property
    def moves(self) -> tuple[int, ...]:
        """The remembered way: the moves to play from the start."""
        return tuple(self._moves)

    @property
    def paid(self) -> float:
        """What the go the remembered way came from had been paid at its end."""
        return self._paid[-1] if self._paid else 0.0

    @property
    def counted(self) -> float:
        """What the story has been paid so far: steps gone back over are not in it."""
        return self._story_paid[-1] if self._story_paid else 0.0

    @property
    def story(self) -> tuple[int, ...]:
        """The moves of the go being played that could be played again."""
        return tuple(self._story)

    @property
    def playing(self) -> int:
        """How many steps of the remembered way this go began with."""
        return self._playing

    @property
    def paid_by(self) -> tuple[Parts, ...]:
        """What paid for each step of the remembered way: the reward rows and what
        each gave (T-1027). Pay nobody put a row's name to is in none of them."""
        return tuple(self._by)

    @property
    def shortened(self) -> int:
        """How many steps the way lost when the last go ended, because played again
        they were paid nothing more (T-1026). 0 from the next go's beginning."""
        return self._shortened

    @property
    def unplayed(self) -> int:
        """How many steps the way lost when the last go ended, because two goes running
        left it at the same step for the same result and never played them (T-1167).
        0 from the next go's beginning."""
        return self._unplayed

    @property
    def aside(self) -> tuple[int, ...]:
        """The way as it was before it was cut for a lost life, kept until the go
        after the cut is over (T-1168). Empty when none is kept."""
        return tuple(self._aside[0]) if self._aside is not None else ()

    @property
    def aside_paid(self) -> float:
        """What the way kept aside is paid now, as far as a go has shown. 0 with none."""
        return self._aside[1][-1] if self._aside is not None else 0.0

    @property
    def restored(self) -> int:
        """The length of the way taken back when the last go ended: it had been cut
        for a lost life, and the go that came at the place from further back left
        nothing remembered that is paid as much (T-1168). 0 from the next go's
        beginning."""
        return self._restored

    @property
    def again_cut(self) -> int:
        """How many steps the way lost when the last go ended, because two goes running
        played all of it, did no better and were as long (T-1177). 0 from the next
        go's beginning."""
        return self._again_cut

    @property
    def let_stand(self) -> int:
        """How many steps the way has that the last go's end let stand though it is paid
        less than the way kept aside: that one had been taken back ``BACKS_MOST``
        times running and no go after did better (T-1178). 0 from the next go's
        beginning."""
        return self._let_stand

    @property
    def earlier(self) -> bool:
        """Whether the way kept aside, or the one just taken back, had its end cut
        because it was played whole for the same result (T-1177), not for a lost
        life."""
        return self._earlier

    @property
    def start(self) -> Hashable | None:
        """The saved spot the remembered way starts from. None before any go began
        from one, and after :meth:`forget`."""
        return self._start

    def to_dict(self) -> dict[str, Any]:
        """What is remembered, as plain data to write down (T-1064): the moves, what
        the go had been paid after each, what paid for each, and the steps at which a
        loss stood. The story of a go being played is not in it, and neither is the
        start: a saved spot is only a count while the app runs."""
        written: dict[str, Any] = {
            "moves": [0 if move == WAKE else move for move in self._moves],
            "paid": list(self._paid),
            "by": [[[row, amount] for row, amount in parts] for parts in self._by],
            "stood": list(self._stood),
        }
        woke = [at for at, move in enumerate(self._moves) if move == WAKE]
        if woke:  # the steps that are wake presses (T-1123), written only where there are
            written["woke"] = woke
        return written

    @classmethod
    def from_dict(cls, data: object, start: Hashable) -> Route:
        """A route that remembers the way :meth:`to_dict` wrote, from ``start``: the
        saved spot the caller has made sure is the one the way was played from."""
        if start is None:
            raise ConfigurationError("A way written down starts from a saved spot.")
        if not isinstance(data, dict):
            raise ConfigurationError("A way written down is a dictionary.")
        lists = []
        for name in ("moves", "paid", "by", "stood"):
            value = data.get(name)
            if not isinstance(value, list):
                raise ConfigurationError(f"A way written down has a list of {name!r}.")
            lists.append(value)
        moves, paid, by, stood = lists
        if not len(moves) == len(paid) == len(by):
            raise ConfigurationError("A way written down has pay for each of its moves.")
        route = cls()
        route._moves = [_whole(move, "A move") for move in moves]
        for at in _woke_written(data.get("woke", []), len(moves)):
            route._moves[at] = WAKE
        route._paid = [_amount(amount, "What the go had been paid") for amount in paid]
        route._by = [_parts_written(parts) for parts in by]
        route._stood = [_whole(at, "The step a loss stood at") for at in stood]
        route._start = start
        return route

    def take_up(self, data: object, start: Hashable) -> None:
        """Remember the way :meth:`to_dict` wrote, from ``start``, in place of whatever
        is remembered (T-1065): for a route a runner already holds. Between goes only:
        the story of a go, if there is one, is dropped. Where ``data`` is not a way the
        route is left as it was."""
        other = Route.from_dict(data, start)
        self._cut_story(0)
        self._live = False
        self._playing = 0  # and with it what the go noted of the way it began with
        self._shortened = 0
        self._left = None
        self._unplayed = 0
        self._aside = None
        self._restored = 0
        self._same, self._same_cuts, self._again_cut = None, 0, 0
        self._backs = self._let_stand = 0
        self._unbettered = 0
        self._start = other._start
        self._moves, self._paid, self._by = other._moves, other._paid, other._by
        self._stood = other._stood
        self._passed = []
        self._bare = []

    def forget(self) -> None:
        """Drop the remembered way: it no longer leads anywhere. Nor do the places
        noted along it, where a loss stood."""
        self._cut_way(0)
        self._aside = None
        self._start = None
        self._unbettered = 0
        self._stood.clear()
        self._passed.clear()
        self._bare.clear()

    # ------------------------------------------------------------ a go

    def begin(self, start: Hashable | None) -> tuple[int, ...]:
        """A go begins from ``start``, the saved spot it was put back to. Returns the
        moves to play first.

        ``None`` is a go that was not put back to a saved spot: nothing can be
        played again from wherever the game happens to be, and nothing of such a
        go is remembered. A way remembered from another start is forgotten.
        """
        self._cut_story(0)
        self._live = start is not None
        self._playing = 0
        self._again.clear()
        self._again_by.clear()
        self._on_way = True
        self._shortened = 0
        self._unplayed = 0
        self._restored = 0
        self._again_cut = 0
        self._let_stand = 0
        self._over = False
        self._trial = False
        if start is None:
            self._aside = None  # the go after the cut is not one from the way's start
            return ()
        if start != self._start:
            self.forget()
            self._start = start
        self._trial = self._aside is not None
        self._playing = len(self._moves)
        return tuple(self._moves)

    def did(self, move: int | None, paid: float, by: Iterable[Part] = ()) -> None:
        """One step of the go was played with ``move``; ``paid`` is what the story has
        been paid so far, this step included (:attr:`counted` plus this step's pay),
        and ``by`` is what paid this step: each reward row's id and what it gave
        (T-1027). Pay that comes with no row's name is nobody's and stays for good.

        ``None`` is a step that cannot be played again: the story ends before it.
        """
        paid = _amount(paid, "What the go has been paid")
        parts = _parts(by)
        if not self._live:
            return
        if move is None:
            self._live = False
            return
        self._add(_whole(move, "A move"), paid, parts)

    def woke(self, paid: float, by: Iterable[Part] = ()) -> None:
        """One step of the go was a press that got a screen that stood still going
        (T-1123): the story keeps it as :data:`WAKE`, to be played again by pressing the
        buttons that do so then. ``paid`` and ``by`` are as for :meth:`did`."""
        paid = _amount(paid, "What the go has been paid")
        parts = _parts(by)
        if self._live:
            self._add(WAKE, paid, parts)

    def _add(self, move: int, paid: float, parts: Parts) -> None:
        self._story.append(move)
        self._story_paid.append(paid)
        self._story_by.append(parts)
        at = len(self._story) - 1
        if (
            self._on_way
            and at == len(self._again)  # no step has been gone back over
            and at < len(self._moves)
            and self._moves[at] == move
        ):
            self._again.append(paid)
            self._again_by.append(parts)
        else:
            self._on_way = False  # it has played something else: no longer the way's pay

    def went_back(self, steps: int) -> None:
        """The game was put back ``steps`` steps: they are no longer the story."""
        _whole(steps, "The steps gone back")
        if not self._live:
            return
        if steps > len(self._story):
            raise ConfigurationError("The story is not that long.")
        self._cut_story(len(self._story) - steps)

    def lost(self, lead: int) -> None:
        """A life was lost and the loss stands: the story ends ``lead`` steps before
        it, so that playing it again arrives short of the place, alive."""
        _whole(lead, "The lead")
        if not self._live:
            return
        if lead >= len(self._story):
            self._bare.append(len(self._story))
        self._cut_story(max(0, len(self._story) - lead))
        self._live = False

    def loss_stands(self, lead: int) -> int:
        """A life was lost on the step just played and no way past was found: the loss
        stands. Returns the lead to end the story and the way with (:meth:`failed`,
        :meth:`lost`), and notes the place.

        That is ``lead`` the first time at a place, and twice as far for each earlier
        loss that stood at about the same place (within ``SAME_PLACE`` leads of this
        one, counted in steps of the story), ``DOUBLINGS`` times at most (T-1029). The
        notes last for as long as goes start from the same spot.

        While the story is over it no longer says where the go is: the answer is
        ``lead``, and nothing is noted.
        """
        doubled = self.lead_here(lead)
        if self._live:
            self._stood.append(len(self._story))
        return doubled

    def lead_here(self, lead: int) -> int:
        """The lead :meth:`loss_stands` would give for a loss on the step just played,
        nothing noted (T-1127): ``lead`` doubled for each loss that stood at about this
        place before, ``DOUBLINGS`` times at most. ``lead`` while the story is over."""
        _whole(lead, "The lead")
        if not self._live:
            return lead
        at = len(self._story)
        near = sum(1 for was in self._stood if abs(was - at) <= SAME_PLACE * lead)
        return lead << min(near, DOUBLINGS)

    def nothing_further_back(self, lead: int, pause: int = 0) -> bool:
        """Whether a loss on the step just played could only be come at from further
        back by remembering nothing (T-1127): a loss stood at about this place before
        (within ``SAME_PLACE`` leads of ``lead``) and its cut left nothing of the story,
        so the go after came at the place from its first step; and the lead this loss
        would stand with, ``pause`` steps added, leaves nothing again. Nothing is
        noted. False while the story is over."""
        _whole(pause, "The pause")
        if not self._live:
            return False
        at = len(self._story)
        if not any(abs(was - at) <= SAME_PLACE * lead for was in self._bare):
            return False
        return self.lead_here(lead) + pause >= at

    def stood_about_here(self, lead: int) -> bool:
        """Whether a loss stood at about the place the story is at now, in this go or
        an earlier one from the same spot: within ``SAME_PLACE`` leads, as
        :meth:`loss_stands` counts them (T-1120). Nothing is noted. False while the
        story is over."""
        _whole(lead, "The lead")
        if not self._live:
            return False
        at = len(self._story)
        return any(abs(was - at) <= SAME_PLACE * lead for was in self._stood)

    def passed(self) -> None:
        """A life was lost on the step just played, nothing tried from the go's start
        kept it, and the story goes on through it (T-1120). The step is noted, so that
        a way played again through it is not cut there (:meth:`passed_here`). Nothing
        while the story is over."""
        at = len(self._story)
        if self._live and at not in self._passed:
            self._passed.append(at)

    def passed_here(self) -> bool:
        """Whether the step just played is one :meth:`passed` noted, from the same
        start. False while the story is over."""
        return self._live and len(self._story) in self._passed

    def failed(self, lead: int) -> bool:
        """A life was lost on the step just played (the last one of the story), and the
        remembered way does not hold there: it was being played, or it ends within
        ``lead`` steps before the loss and no way past was found. The way is cut
        ``lead`` steps before the loss. True when something was cut.

        Nothing is cut when the way ends earlier than that, when the go had left the
        way before there (it went back and played something else), or when the story
        is over and no longer says where the go is.

        Nor does the way end part of the way through getting a still screen going
        (T-1123): where a wake press comes after the last step that paid something
        before the cut, the way is cut before that press, and the go wakes the game as
        it finds it. A way that ended between the presses left the next goes in a menu,
        every go the same.
        """
        _whole(lead, "The lead")
        if not self._live:
            return False
        keep = max(0, len(self._story) - lead)
        if keep >= len(self._moves) or self._story[:keep] != self._moves[:keep]:
            return False
        if self._aside is None:
            self._aside = self._as_paid_now()
            self._earlier = False
        self._cut_way(self._woken_whole(keep))
        return True

    def dead_end(self, lead: int) -> bool:
        """The game has stood dead since ``lead`` steps ago and no press got it going
        (T-1169): the story ends there, as after :meth:`lost`, and a way that led there
        ends there too, as after :meth:`failed`. True when the way was cut.

        This cut is no trial (T-1168): nothing is kept aside, and a way kept aside
        that begins with the steps the story has left leads onto the same screen and
        is dropped. What is paid on a dead screen is worth nothing. Nothing while the
        story is over.
        """
        _whole(lead, "The lead")
        if not self._live:
            return False
        keep = max(0, len(self._story) - lead)
        cut = keep < len(self._moves) and self._story[:keep] == self._moves[:keep]
        if cut:
            self._cut_way(self._woken_whole(keep))
        if self._aside is not None and self._aside[0][:keep] == self._story[:keep]:
            self._aside = None
        self._cut_story(keep)
        self._live = False
        return cut

    def _as_paid_now(self) -> tuple[list[int], list[float], list[Parts]] | None:
        """The way as it is, to keep aside while a cut is tried (T-1168), with what it
        is paid now as far as this go has shown. Where the go played all of it and
        was paid less for it than it was remembered for, this go's figures, ended
        where they pay the most (T-1026's rule); where it played the first part and
        was paid less for that, that part's figures are this go's and the shortfall
        comes off the rest. None where nothing of it is paid above zero."""
        moves, paid, by = list(self._moves), list(self._paid), list(self._by)
        played = min(len(self._again), len(moves))
        if self._playing == len(moves) and played and self._again[played - 1] < paid[played - 1]:
            off = paid[played - 1] - self._again[played - 1]
            paid = self._again[:played] + [amount - off for amount in paid[played:]]
            by = self._again_by[:played] + by[played:]
            if played == len(moves):
                most = max(paid)
                keep = paid.index(most) + 1 if most > 0 else 0
                moves, paid, by = moves[:keep], paid[:keep], by[:keep]
        if not moves or paid[-1] <= 0:
            return None
        return moves, paid, by

    def whole_up_to(self, keep: int) -> int:
        """How many of the way's first ``keep`` steps can be played with no wake press
        left half done (T-1183): ``keep`` itself, or the step of the first wake press
        after the last step that was paid for among them."""
        return self._woken_whole(min(max(keep, 0), len(self._moves)))

    def _woken_whole(self, keep: int) -> int:
        """Where to cut the way to keep ``keep`` steps of it, no wake press after the
        last step that was paid for kept."""
        before = 0.0
        paid_at = -1
        for at, paid in enumerate(self._paid[:keep]):
            if paid > before:
                paid_at = at
            before = paid
        for at in range(paid_at + 1, keep):
            if self._moves[at] == WAKE:
                return at
        return keep

    def gone(self, ids: Iterable[str]) -> frozenset[str]:
        """The reward rows ``ids`` pay no longer (the AI dropped the guess one went by,
        a person removed one): what they paid is taken out of the way's figures, of
        the story's and of the notes of this go, step by step (T-1027). A way that
        lost something ends at the first step at which what is left pays the most,
        and is no way with nothing above zero. Returns the rows that had paid for
        something in the way: none, and the way is as it was.
        """
        if isinstance(ids, str) or not isinstance(ids, Iterable):
            raise ConfigurationError("The rows that went are a list of their ids.")
        rows = frozenset(ids)
        if any(not isinstance(row, str) for row in rows):
            raise ConfigurationError("A reward row's id is text.")
        _take_out(self._story_paid, self._story_by, rows)
        _take_out(self._again, self._again_by, rows)
        if self._aside is not None:
            moves, paid, by = self._aside
            if _take_out(paid, by, rows):
                most = max(paid)
                keep = paid.index(most) + 1 if most > 0 else 0
                self._aside = (moves[:keep], paid[:keep], by[:keep]) if keep else None
        found = frozenset(_take_out(self._paid, self._by, rows))
        if found:
            most = max(self._paid)
            self._cut_way(self._paid.index(most) + 1 if most > 0 else 0)
        return found

    def _cut_story(self, keep: int) -> None:
        del self._story[keep:]
        del self._story_paid[keep:]
        del self._story_by[keep:]

    def _cut_way(self, keep: int) -> None:
        del self._moves[keep:]
        del self._paid[keep:]
        del self._by[keep:]

    def end(self) -> bool:
        """The go is over: :meth:`_end` settles it, and the goes since the way last got
        better are counted (T-1184): none after a better go, one more after any other."""
        better = self._end()
        self._unbettered = 0 if better else self._unbettered + 1
        return better

    @property
    def unbettered(self) -> int:
        """Goes ended since the way was last made better, was forgotten or was taken up
        (T-1184). Not written down."""
        return self._unbettered

    @property
    def stale(self) -> bool:
        """A way of some steps that ``STALE_AFTER`` goes or more have not made better."""
        return bool(self._moves) and self._unbettered >= STALE_AFTER

    def _end(self) -> bool:
        """The go is over: :meth:`_end_go` settles what is remembered, and then a way
        kept aside is settled (T-1168). Where this go began with a way cut for a lost
        life, what is remembered now is held against the way as it was before the
        cut: paid less, that way is the way again (:attr:`restored`) and the answer
        is False; paid as much or more, the way kept aside is dropped.

        A way is taken back ``BACKS_MOST`` times running at most (T-1178): after
        that no go has done better with it, and the trial stands whatever it was
        paid (:attr:`let_stand`), with the note of the same go again begun anew. The
        count begins again there, when a trial stands on its pay and when a go with
        nothing kept aside does better. Taking the way back puts that note and its
        count back as they were before the go: a trial paid more than the cut way
        and less than the whole is no better go."""
        note = (self._same, self._same_way, self._same_cuts)
        better = self._end_go()
        if not self._trial or self._aside is None:
            if better and self._aside is None:
                self._backs = 0
            return better
        moves, paid, by = self._aside
        self._aside = None
        if self.paid >= paid[-1]:
            self._backs = 0
            return better
        if self._backs >= BACKS_MOST:
            self._backs = 0
            self._let_stand = len(self._moves)
            self._same, self._same_cuts = None, 0
            return better
        self._backs += 1
        self._same, self._same_way, self._same_cuts = note
        self._moves, self._paid, self._by = moves, paid, by
        self._restored = len(moves)
        self._shortened = self._unplayed = 0
        self._left = None
        return False

    def _end_go(self) -> bool:
        """The go is over. Its story, up to the step at which it had been paid the most,
        becomes the remembered way if that is more than the way was paid. True when
        it did.

        A story that began by playing the whole way is measured against what the way
        was paid in this go, not in the go it came from: a reward paid once only (a
        goal reached for the first time) would otherwise leave a way no later go can
        match.

        Before that, a way this go played whole and was paid less for than it was
        remembered for is made again from this go (T-1026, :meth:`_paid_now`).

        A go that left the way before its end and did no better is noted, and the
        second such go running that ends the same drops the steps of the way it does
        not play (T-1167, :meth:`_left_twice`): its story is then measured against
        what is left.
        """
        story, paid = self._story, self._story_paid
        self._live = False
        again, again_by = self._again, self._again_by
        self._again, self._again_by = [], []  # a second end() has nothing to go by
        first, self._over = not self._over, True
        self._paid_now(again, again_by)
        if not paid or self._start is None:
            if first:
                self._left = None
            return False
        best = max(paid)
        upto = paid.index(best) + 1
        better = self._better(best, upto)
        if first and not better and self._left_twice():
            better = self._better(best, upto)
        elif first and better:
            self._left = None
        if first:
            self._same_again(better, upto)
        if not better:
            return False
        self._moves = story[:upto]
        self._paid = paid[:upto]
        self._by = self._story_by[:upto]
        self._shortened = 0  # whatever was dropped above, this is another way
        return True

    def _better(self, best: float, upto: int) -> bool:
        """Whether the story, paid ``best`` at most and that after ``upto`` steps, is
        to be the way in place of the one remembered."""
        had = len(self._moves)
        if had and self._story[:had] == self._moves:
            return upto > had and best > self._story_paid[had - 1]
        return best > self.paid

    def _same_again(self, better: bool, upto: int) -> None:
        """The go is over. Where it played the whole way it began with and did no
        better, the length of its story is noted; when the go before was noted as
        long, nothing that follows the way's end pays more and the next go would be
        the same again. The way then loses its last ``AGAIN_LEAD`` steps, twice as
        many for each such cut since it was last bettered (down to the whole way:
        T-1178), no wake press left half done; the way as it was is kept aside, a trial
        as for a lost life (T-1168), so :meth:`end` after the next go takes it back
        if that go leaves nothing paid as much (T-1177).

        A better go drops the note and the count, unless it ended as the go noted:
        its story as long and the most paid after as many steps (``upto``) as the way
        noted had. That is the same go again, bettered by what the pay drifted, and
        the note and count stay (T-1178). The go that tries the cut is
        neither noted nor counted, so a way taken back and played whole for the same
        length again is cut at once, further back. A go that did not play the whole
        way (it left it, the way was cut or made again in it, its story was cut
        short), or played fewer than ``AGAIN_LEAD`` steps on after it (somebody
        stopped it there), drops the note.
        """
        if better:
            if self._same != len(self._story) or self._same_way != upto:
                self._same, self._same_cuts = None, 0
            return
        if self._trial:
            return
        had = len(self._moves)
        if not had or had != self._playing or self._story[:had] != self._moves:
            self._same = None
            return
        if len(self._story) - had < AGAIN_LEAD:
            self._same = None  # it hardly played on: that says nothing of what follows
            return
        if self._same != len(self._story):
            self._same, self._same_way = len(self._story), had
            return
        keep = self._woken_whole(
            max(0, had - (AGAIN_LEAD << min(self._same_cuts, had.bit_length())))
        )
        if self._aside is None:
            self._aside = (list(self._moves), list(self._paid), list(self._by))
            self._earlier = True
        self._again_cut = had - keep
        self._same_cuts += 1
        self._cut_way(keep)

    def _left_twice(self) -> bool:
        """The go is over and did no better than the way. Where it began with the
        whole way and left it before its end,
        that is noted: the step it left at and how long its story was. When the go
        before was noted with the same two, the steps of the way after that one are
        never played, whatever the two goes were paid (T-1177: what a go is paid
        drifts as rewards come and go, and on one game three goes running left a way
        of 374 steps at step 140 for stories of 740 steps, paid 157, 88 and 163 at
        most, and nothing was dropped): they are dropped,
        the steps kept take this go's figures and end where those pay the most (no
        way with nothing above zero), and the answer is True (T-1167).

        A go that played the whole way, one whose way was cut in it (for a lost life,
        for a reward row gone) or made again (T-1026), and one that differs from the
        go before in either is no second of a pair. Nor is the first go
        after a better one, or after one of which no story was left: those drop the
        note, and so every way that is not this one has.
        """
        had = len(self._moves)
        at = 0
        while at < min(had, len(self._story)) and self._story[at] == self._moves[at]:
            at += 1
        if not had or had != self._playing or at == had:
            self._left = None
            return False
        left = (at, len(self._story))
        if left != self._left:
            self._left = left
            return False
        self._left = None
        most = max(self._story_paid[:at], default=0.0)
        keep = self._story_paid.index(most) + 1 if most > 0 else 0
        self._unplayed = had - keep
        self._moves = self._moves[:keep]
        self._paid = self._story_paid[:keep]
        self._by = self._story_by[:keep]
        return True

    def _paid_now(self, again: list[float], again_by: list[Parts]) -> None:
        """The go is over, and ``again`` is what it had been paid after each step of the
        way while it played nothing else. If that is the whole way the go began with
        (a way cut for a lost life in this go ends where the loss says, and is left)
        and the go was paid less at its end than the way was remembered for, the way
        becomes what this go says of it: its moves up to the first step at which the
        go had been paid the most, with this go's figures. With nothing paid above
        zero there is no way.

        A way paid as much at its end, or more, is left as it is remembered.
        """
        was = len(self._moves)
        if not was or len(again) != was or was != self._playing:
            return
        if again[-1] >= self._paid[-1]:
            return
        most = max(again)
        keep = again.index(most) + 1 if most > 0 else 0
        self._shortened = was - keep
        self._moves = self._moves[:keep]
        self._paid = again[:keep]
        self._by = again_by[:keep]


__all__ = ["AGAIN_LEAD", "BACKS_MOST", "DOUBLINGS", "SAME_PLACE", "WAKE", "Part", "Parts", "Route"]
