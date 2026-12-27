"""The learner's menu of controller actions (DESIGN.md Phase 5).

Built from whatever buttons the connected emulator reports: "do nothing",
every single button, and every direction + one other button combo (so a
racer can steer while accelerating and a platformer can run and jump).
Opposite directions are never pressed together, and pause/menu buttons
are left out by default so the AI can't pause the game on itself.

Some buttons a game wants pressed again and again: a shot is fired once a press,
so holding fire fires once. The space can be told which (T-1110); a move that
holds one of them then presses it on a step after one that did not and lets it
go on the next. Which buttons is the game's to say, not the menu's: no move is
added or taken away, and a brain saved with the space still fits it.

Other buttons do nothing in a game, and every move that holds one is a copy of the
move without it. The space can be told which (T-1230): those moves stay in the menu,
but only the others (``live``) are picked, and each stands for the one it copies.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from random import Random
from typing import Any

from retro_ai_lab.core import Button, ConfigurationError

DIRECTIONS: tuple[str, ...] = ("up", "down", "left", "right")
VERTICAL: tuple[str, ...] = ("up", "down")
HORIZONTAL: tuple[str, ...] = ("left", "right")
OPPOSITES: frozenset[frozenset[str]] = frozenset(
    {frozenset({"up", "down"}), frozenset({"left", "right"})}
)
DEFAULT_EXCLUDE: tuple[str, ...] = ("start", "select")
NOTHING = "do nothing"
NEAR_SHARE = 0.5  # of the moves it tries, how many are one button from its own (T-998)


@dataclass(frozen=True, slots=True)
class Action:
    index: int
    buttons: frozenset[str]

    @property
    def label(self) -> str:
        if not self.buttons:
            return NOTHING
        return " + ".join(sorted(self.buttons, key=_order))


def _order(name: str) -> tuple[int, str]:
    return (DIRECTIONS.index(name) if name in DIRECTIONS else len(DIRECTIONS), name)


class ActionSpace:
    def __init__(self, actions: Iterable[frozenset[str] | Iterable[str]]) -> None:
        items: list[Action] = []
        seen: set[frozenset[str]] = set()
        for raw in actions:
            buttons = frozenset(raw)
            if not all(isinstance(b, str) and b for b in buttons):
                raise ConfigurationError("Action buttons must be non-empty names.")
            if buttons in seen:
                raise ConfigurationError(f"Duplicate action {sorted(buttons)}.")
            seen.add(buttons)
            items.append(Action(len(items), buttons))
        if not items:
            raise ConfigurationError("An action space needs at least one action.")
        self._actions = tuple(items)
        self._by_buttons = {a.buttons: a for a in items}
        self._near: dict[int, tuple[int, ...]] = {}  # the moves one button away, as asked
        self._buttons = frozenset(b for a in items for b in a.buttons)
        self._tapped: frozenset[str] = frozenset()  # pressed again and again (T-1110)
        self._idle: frozenset[str] = frozenset()  # that do nothing in this game (T-1230)
        self._live = tuple(range(len(items)))  # the moves that differ
        self._stands = self._live  # for each move, the one it comes to

    @classmethod
    def from_buttons(
        cls,
        buttons: Sequence[Button] | Sequence[str],
        *,
        combos: bool = True,
        exclude: Iterable[str] = DEFAULT_EXCLUDE,
    ) -> ActionSpace:
        names = [b.name if isinstance(b, Button) else b for b in buttons]
        if len(set(names)) != len(names):
            raise ConfigurationError("Buttons must be unique.")
        left_out = set(exclude)
        usable = [n for n in names if n not in left_out]
        directions = [n for n in usable if n in DIRECTIONS]
        others = [n for n in usable if n not in DIRECTIONS]
        menu: list[frozenset[str]] = [frozenset()]
        menu.extend(frozenset({n}) for n in usable)
        if combos:
            menu.extend(frozenset({d, o}) for d in directions for o in others)
        return cls(menu)

    # ------------------------------------------------------------ diagonals

    @property
    def has_diagonals(self) -> bool:
        """Whether a move holds an up-or-down and a left-or-right direction together."""
        return any(
            a.buttons.intersection(VERTICAL) and a.buttons.intersection(HORIZONTAL)
            for a in self._actions
        )

    def with_diagonals(self) -> ActionSpace:
        """These moves, then the diagonals (T-1194): each up-or-down direction the moves
        hold with each left-or-right one (up before down, left before right), alone and
        then with each other button the moves hold on its own, in the moves' order.
        The old moves keep their numbers; the tapped and the idle buttons are kept.
        Where there is nothing to add, this space itself."""
        alone = [next(iter(a.buttons)) for a in self._actions if len(a.buttons) == 1]
        ups = [d for d in VERTICAL if d in alone]
        acrosses = [d for d in HORIZONTAL if d in alone]
        others = [b for b in alone if b not in DIRECTIONS]
        pairs = [frozenset({v, h}) for v in ups for h in acrosses]
        added = pairs + [p | {o} for p in pairs for o in others]
        new = [m for m in added if m not in self._by_buttons]
        if not new:
            return self
        wider = ActionSpace([a.buttons for a in self._actions] + new)
        wider._tapped = self._tapped
        wider.rest(self._idle)
        return wider

    def grown_from(self, before: ActionSpace) -> tuple[tuple[int, ...], ...] | None:
        """For each move added to those of ``before`` the old ones it is made of (T-1267):
        with the most buttons among those it holds all of, or every one where it holds
        none. None where the moves of ``before`` are not the first of these."""
        old = [a.buttons for a in before]
        if [a.buttons for a in self._actions[: len(old)]] != old:
            return None
        out = []
        for action in self._actions[len(old) :]:
            held = [(len(b), i) for i, b in enumerate(old) if b <= action.buttons]
            most = max(held)[0] if held else None
            out.append(tuple(i for n, i in held if n == most) or tuple(range(len(old))))
        return tuple(out)

    # ------------------------------------------------------------ mirror images

    def mirrored(self) -> tuple[int, ...] | None:
        """For each move the one that holds left for its right and right for its left
        (T-1257). None where some move has none among these, and where no move holds
        either, so that every move would be its own."""
        swap = dict(zip(HORIZONTAL, reversed(HORIZONTAL), strict=True))
        turned = [
            self._by_buttons.get(frozenset(swap.get(b, b) for b in a.buttons))
            for a in self._actions
        ]
        if self._buttons.isdisjoint(HORIZONTAL):
            return None
        found = tuple(a.index for a in turned if a is not None)
        return found if len(found) == len(self) else None

    # ------------------------------------------------------------ container

    def __len__(self) -> int:
        return len(self._actions)

    def __iter__(self) -> Iterator[Action]:
        return iter(self._actions)

    def __getitem__(self, index: int) -> Action:
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self):
            raise ConfigurationError(f"No action {index!r}.")
        return self._actions[index]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(a.label for a in self._actions)

    def buttons_for(self, index: int) -> frozenset[str]:
        return self[index].buttons

    # ------------------------------------------------- pressed again and again

    @property
    def tapped(self) -> frozenset[str]:
        """The buttons pressed again and again rather than held (T-1110)."""
        return self._tapped

    def tap(self, buttons: Iterable[str]) -> None:
        """From now on press these buttons again and again rather than hold them.

        Replaces what was told before; buttons the moves never hold are refused.
        It is not part of what makes two spaces the same, and is not written down:
        it is the game's, found out afresh.
        """
        self._tapped = self._named(buttons)

    def _named(self, buttons: Iterable[str]) -> frozenset[str]:
        if isinstance(buttons, str):
            raise ConfigurationError("Name the buttons one by one, not as one string.")
        told = frozenset(buttons)
        if not all(isinstance(b, str) for b in told):
            raise ConfigurationError("Buttons are named by their names.")
        unknown = sorted(told - self._buttons)
        if unknown:
            raise ConfigurationError(f"No move holds {unknown}.")
        return told

    def pressed(self, index: int, before: Iterable[str] = ()) -> frozenset[str]:
        """What move ``index`` holds on a step after one that held ``before``.

        Its buttons, less those pressed again and again that ``before`` held: one of
        them is pressed on a step after one that did not hold it and let go on the
        next, for as long as the move is made.
        """
        buttons = self[index].buttons
        if not self._tapped:
            return buttons
        if isinstance(before, str):
            raise ConfigurationError("Name the buttons held before one by one.")
        return buttons - (self._tapped & frozenset(before))

    def presses(self, moves: Iterable[int]) -> list[frozenset[str]]:
        """What each of ``moves`` holds, played one a step with nothing held before
        the first: the same list presses the same wherever it is played from."""
        out: list[frozenset[str]] = []
        before: frozenset[str] = frozenset()
        for move in moves:
            before = self.pressed(move, before)
            out.append(before)
        return out

    # ------------------------------------------------- that do nothing

    @property
    def idle(self) -> frozenset[str]:
        """The buttons that do nothing in this game (T-1230)."""
        return self._idle

    def rest(self, buttons: Iterable[str]) -> None:
        """From now on leave out the moves that hold these buttons, which do nothing.

        Replaces what was told before; a direction and buttons the moves never hold
        are refused. Like :meth:`tap` it is the game's: it is not part of what makes
        two spaces the same, and is not written down. A move whose buttons without
        the idle ones are no move of this space is a move like any other.
        """
        told = self._named(buttons)
        if told.intersection(DIRECTIONS):
            raise ConfigurationError("A direction is never idle.")
        self._idle = told
        self._stands = tuple(self._by_buttons.get(a.buttons - told, a).index for a in self._actions)
        self._live = tuple(i for i, stands in enumerate(self._stands) if i == stands)
        self._near.clear()

    @property
    def live(self) -> tuple[int, ...]:
        """The moves that differ from each other, as far as the idle buttons go."""
        return self._live

    def stands_for(self, index: int) -> int:
        """The live move that move ``index`` comes to, its idle buttons left out."""
        return self._stands[self[index].index]

    def index_of(self, buttons: Iterable[str]) -> int:
        key = frozenset(buttons)
        try:
            return self._by_buttons[key].index
        except KeyError:
            raise ConfigurationError(f"No action for {sorted(key)}.") from None

    def matches(self, buttons: Iterable[str]) -> Action:
        """The exact action for a button set, else the largest action it contains."""
        key = frozenset(buttons)
        exact = self._by_buttons.get(key)
        if exact is not None:
            return exact
        best = self._actions[0]
        for a in self._actions:
            if a.buttons <= key and len(a.buttons) > len(best.buttons):
                best = a
        return best

    def sample(self, rng: Random) -> int:
        return self._live[rng.randrange(len(self._live))]

    def near(self, index: int) -> tuple[int, ...]:
        """The moves one button away from this one that keep a button it holds.

        One button more, or one of two let go. Letting go of everything is
        stopping, not a small change, and from holding nothing every button is
        one away, so neither counts: controls with no combinations have no
        near moves at all. Moves with an idle button are left out (T-1230), and a
        move that holds one is taken for the move it stands for (T-1232).
        """
        index = self.stands_for(index)
        buttons = self[index].buttons
        found = self._near.get(index)
        if found is None:
            found = self._near[index] = tuple(
                i
                for i in self._live
                if len(self[i].buttons ^ buttons) == 1 and self[i].buttons & buttons
            )
        return found

    def others(self, index: int) -> tuple[int, ...]:
        """Every live move that plays unlike this one, the near ones first (T-1232)."""
        near, same = self.near(index), self.stands_for(index)
        return (*near, *(i for i in self._live if i != same and i not in near))

    def sample_near(self, rng: Random, index: int) -> int:
        """A move to try around ``index``, the move that would otherwise be made (T-998).

        ``NEAR_SHARE`` of the time one of the moves one button away from it, each
        as likely as the next; otherwise any move at all, so nothing is out of
        reach and a brain that knows nothing yet still tries everything. Getting
        over a gap is "what I was doing, plus one button", held: a pick from
        every combination hardly ever keeps the run-up. Where no move is near
        it is the plain pick, with the same single draw.
        """
        near = self.near(index)
        if near and rng.random() < NEAR_SHARE:
            return rng.choice(near)
        return self.sample(rng)

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict[str, Any]:
        return {"actions": [sorted(a.buttons) for a in self._actions]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionSpace:
        try:
            return cls(frozenset(item) for item in data["actions"])
        except (KeyError, TypeError) as exc:
            raise ConfigurationError(f"Bad action space: {exc}") from exc

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ActionSpace) and self._actions == other._actions

    def __hash__(self) -> int:
        return hash(self._actions)


__all__ = ["DEFAULT_EXCLUDE", "DIRECTIONS", "NOTHING", "Action", "ActionSpace"]
