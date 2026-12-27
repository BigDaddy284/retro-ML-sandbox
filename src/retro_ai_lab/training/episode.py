"""One episode of play-and-learn (DESIGN.md Phase 5).

Each step the agent looks at the game (a :class:`State` from the believed
variables), picks an action, presses it as the AI, lets a few frames pass,
and learns from the points the reward and goal services announced in the
meantime. An episode ends when the game starts over (a reset event), after
``max_steps``, or if the emulator link drops; with ``gain_within``, also once it
has been paid nothing for that many steps (T-1044). With save states, every
episode can start from the same checkpoint (DESIGN.md §9).
"""

from __future__ import annotations

import itertools
import logging
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, TypeVar

from retro_ai_lab.core import (
    Button,
    ConfigurationError,
    EmulatorError,
    Frame,
    UnsupportedCapabilityError,
)
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.core.worklog import app_work
from retro_ai_lab.learning.actions import DIRECTIONS, ActionSpace
from retro_ai_lab.learning.learner import Learner
from retro_ai_lab.learning.picture import NO_MOVE, Sight, shrink
from retro_ai_lab.learning.qlearning import Settings
from retro_ai_lab.learning.replay import Transition
from retro_ai_lab.learning.state import State, StateEncoder
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.services.discovery import DiscoveryUpdated
from retro_ai_lab.services.experiments import ExperimentHarness
from retro_ai_lab.services.goals import ObjectiveCompleted, ObjectiveSetback
from retro_ai_lab.services.observer import ButtonsHeld, GroundCovered, ObservationService
from retro_ai_lab.services.rewards import (
    GoStarted,
    MomentSaved,
    PaidAgain,
    RewardEarned,
    RewardProfileChanged,
    WentBack,
)
from retro_ai_lab.training.before_play import BeforePlay
from retro_ai_lab.training.chance import WALK, last_chance
from retro_ai_lab.training.dead_screens import DeadScreens
from retro_ai_lab.training.deaths import DeathWatch
from retro_ai_lab.training.diagonals import Diagonals, crossed
from retro_ai_lab.training.earned import (
    CONTROL_BEFORE,
    STILL_WAITS,
    Still,
    as_at_start,
    control_at_fall,
    fell_anyway,
    moves_here,
    rose_anyway,
    same_answer,
    still_screen,
)
from retro_ai_lab.training.held import Held, Holding, held
from retro_ai_lab.training.idle import QUIET, Idle, shows
from retro_ai_lab.training.keep import keep_life
from retro_ai_lab.training.lessons import lesson
from retro_ai_lab.training.moments import LEAD, Moment, Moments
from retro_ai_lab.training.practice import Practice
from retro_ai_lab.training.route import BACKS_MOST, WAKE, Route
from retro_ai_lab.training.search import BUDGET, TOP, Known, Spot, Way, find_way, tell
from retro_ai_lab.training.shooting import FireAnswers, buttons_that_fire, fired
from retro_ai_lab.training.shots import WAYS
from retro_ai_lab.training.taught import Taught
from retro_ai_lab.training.trial import Outcome, play
from retro_ai_lab.training.vision import DEFAULT_LOOK_EVERY, Mark, ScreenWatch
from retro_ai_lab.training.way_out import CAMERA_QUIET, WayOut, find_way_out
from retro_ai_lab.training.ways import carry
from retro_ai_lab.training.whereabouts import Whereabouts, opposites, whereabouts
from retro_ai_lab.understanding.events import EventKind
from retro_ai_lab.understanding.knowledge import (
    Knowledge,
    Variable,
    VariableKind,
    decode,
    why_ahead,
)

log = logging.getLogger(__name__)

_Kept = TypeVar("_Kept", "_Sought", "_Past")


def control_buttons(space: ActionSpace) -> tuple[str, ...]:
    """The buttons the controls are asked about at a fall (T-1118): the directions
    the moves hold, where there are two or more, else every button they hold.

    The directions move the player in nearly every game and do nothing while a
    life is being lost. A pad's other buttons may be read into memory whatever
    the game is doing: on the real-game bench (Airstriker) the mode button changed
    memory in every dying pause, and every fall read "still playing".
    """
    held = {n for action in space for n in action.buttons}
    directions = tuple(d for d in DIRECTIONS if d in held)
    return directions if len(directions) >= 2 else tuple(sorted(held))


def _about(kept: Sequence[_Kept], where: tuple[int, tuple[int, int], int]) -> _Kept | None:
    """Of the places kept, the one about ``where``: in the same place of the go and as
    near as it says, the nearest (the one kept longer of two as near)."""
    place, (x, y), near = where
    found: tuple[int, _Kept] | None = None
    for one in kept:
        if one.place != place:
            continue
        far = max(abs(one.spot[0] - x), abs(one.spot[1] - y))
        if far <= near and (found is None or far < found[0]):
            found = far, one
    return None if found is None else found[1]


DEFAULT_FRAMES_PER_STEP = 4
DEFAULT_MAX_STEPS = 600
DEFAULT_UNSTICK_AFTER = 25  # steps with nothing changing before the go counts as stuck
# No button is assumed (T-844): the training service hands the runner the wake
# button it found by experiment, and a stuck go with none known ends "stuck".
DEFAULT_UNSTICK_BUTTONS: tuple[str, ...] = ()
FINGERPRINT_STEPS = 64  # state keys a go remembers, for spotting two identical goes
# Each step is learned from the rewards of this many steps added up (discounted) and
# the situation after them, so a penalty reaches its cause this many steps a pass
# instead of one (n-step returns, T-963). Half a second at four frames a step.
LOOKAHEAD_STEPS = 8
DEFAULT_SETTLE_FRAMES = 5  # the understanding engine's event window
# A rise is asked about from the newest saved moment this many steps before it or
# more (T-1036: from about ten steps before, the fewest wrong answers), and not from
# further back than RISE_MOST.
RISE_BACK = 8
RISE_MOST = 40
KEEP_ON = 20  # steps a try without a watch runs on past where the life went (T-1099)
KEEP_BACK = 3  # saved moments such a search tries from, the newest first
# Steps a question whether a life went whatever was played (T-1109) plays past the
# step it was asked on: room for the value to fall twice, as a clock does and a life
# count need not. Three seconds at four frames a step.
FALL_ON = 45
# The step of a go on which it asks the game which buttons want pressing again and
# again (T-1112): far enough in for the game to be in play, early in every go.
HELD_AT = 60
WHOLE_EVERY = 8  # in a light go of practice one step in so many is a whole one (T-1265)
# Once each button is settled, a go looks in on the idle ones once, at one of so many steps
# in turn, each twice as far in as the one before (T-1231): 60, 120, 240, 480.
IDLE_STEPS = 4
FIRE_EVERY = 60  # steps between two questions about what the buttons fire (T-1213)
# The most steps a go waits between two of them: after one that saw no shot, in a game
# that fires, it waits twice as long as before it (T-1220).
FIRE_WAIT_MOST = 960
# The steps of a go at which it looks for the AI on the screen, while the service asks
# (T-1124): the goes start where nothing moves with the AI's buttons, a title or a
# menu, and play begins somewhere on from there. Closer together early, where a menu
# gives way to play; further apart later, where a long intro may still be playing.
LOOK_FOR_PLAY_AT = frozenset((20, 40, 60, 80, 120, 160, 240, 320, 480))
# Past the last of them, the go looks this often until it ends (T-1153): on Boss's PC a
# game's intro ran past 240 steps, and at 480 its player stood between waves.
LOOK_FOR_PLAY_EVERY = 160


def looks_for_play_at(step: int) -> bool:
    """Does a go that looks for play as it goes look at ``step`` (T-1124, T-1153)?"""
    last = max(LOOK_FOR_PLAY_AT)
    return step in LOOK_FOR_PLAY_AT or (step > last and (step - last) % LOOK_FOR_PLAY_EVERY == 0)


NOW_SLOT = "back_now"  # where the present is saved while a search plays its tries (T-1007)
# Steps a search wants before the step a loss was settled at (T-1031): what going back
# ``LEAD`` steps from the counter leaves on the practice game, where the fall and the
# pause take about half of them. With fewer it goes to an older moment.
ROOM = LEAD // 2
STAND_AFTER = 60  # steps about one spot, no life lost, before a way on is sought (T-1018)
STAND_WITHIN = 64  # pixels either way that are still "about one spot": dithering, a jump
# A search at a standstill may make this many times the plays of one after a life
# lost. There most changes lose the life again and cost one blind play; here nearly
# all stay alive, and each that ends on a new screen costs a second, under the watch.
STAND_TRIES = 2
STAND_NEAR = 8  # pixels: it "came to the spot" at the first look this near where it now is
STAND_REACH = 4  # steps past that look which the way tried from before it still covers
REST_GOES = 4  # goes it leaves going back alone for, where going back has worked (T-1039)
MOST_REST = 32  # and the most, however often its searches came to nothing again
# Ways that got past other places, kept to be tried first at the next loss (T-1085).
ELSEWHERE = 8
# Wake presses one after another, on a screen the game says is dead and with nothing
# the AI sees changing between them, after which the go ends (T-1169).
DEAD_PRESSES = 3
# Times running a standstill is asked about and the game answers, but not as it does
# in play, after which the go ends (T-1170).
NOT_PLAY_ASKS = 3
# With a sign of the game being over put off (T-1171), the game is asked what its
# buttons move every so many steps, whether or not anything stands still (T-1175): a
# title's cycle and a demo keep what the AI sees changing. This many answers running
# that are not as where the go began say the game is over after all: at 4 frames a
# step that is 8 seconds of no play, more than a card between levels takes. And no
# more questions than this for one go's signs.
OVER_ASK_EVERY = 40
OVER_NOES = 3
OVER_ASKS_MOST = 8
# Times the same question is tried out in the middle of play for each place the goes
# start from (T-1275): one "not as at the start" there, and it is not gone by.
PLAY_ASKS = 3
# Steps running that every look shows a screen from before play (T-1216), after which
# the go ends: at 4 frames a step 4 seconds, by which a card that comes and goes in play
# has gone.
BACK_FOR = 60
MOST_SOUGHT = 32  # places remembered where a search after a life lost found nothing (T-1042)
# The AI walks about where it has been seen in so many places, so many pixels apart, since
# the screen was found dead (T-1252): the screen is dead no more.
WALKS = 4
APART = 8
PRESS_FOR = 16  # steps a go that was paid nothing holds its best-paid button for (T-1011)
# When a thing of a kind that has cost a life comes near, what the AI is about to do is
# played off the record this many steps ahead, and the dying pause it remembers on top
# (T-1052): tried out, a thing first seen in reach is touched within some ten to thirty.
AHEAD = 40
AHEAD_EVERY = 10  # steps of the go between one look ahead and the next, at the least
# Steps a life seen going in the game's pause over it is waited for past the step it was
# seen to go on (T-1066): a console need not play the pause out to the very frame again.
LATE = 4
# Own steps after a step aimed along a line with an enemy on it, within which a score
# rise is counted as following it (T-1199): a shot crosses the screen in about that.
KILL_SOON = 12
# Steps from one asking where the player is to the next (T-1240): until enough moments told,
# after that, and at most after some that told nothing.
WHERE_EVERY = 60
WHERE_LATER = 600
WHERE_WAIT_MOST = 960


@dataclass(frozen=True, slots=True)
class Earning:
    """What one behaviour (or goal step) earned over a go (T-857)."""

    id: str
    name: str
    count: int
    amount: float

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "count": self.count, "amount": self.amount}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Earning:
        try:
            return cls(
                str(data["id"]), str(data["name"]), int(data["count"]), float(data["amount"])
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Bad earning: {exc}") from exc


def describe_earned(earned: Iterable[Earning], most: int | None = 3) -> str:
    """Word the top earners: "Score +2,500.0 (120 times), Lap +40.0 (once), and 2 more".

    ``most=None`` words every earner (the log wants the whole breakdown, T-877).
    """
    if most is not None and most < 1:
        raise ConfigurationError("most must be positive.")
    items = list(earned)
    words = [
        f"{e.name} {e.amount:+,.1f} ({'once' if e.count == 1 else f'{e.count} times'})"
        for e in (items if most is None else items[:most])
    ]
    rest = len(items) - len(words)
    if rest > 0:
        words.append(f"and {rest} more")
    return ", ".join(words)


def _found(found: int, sought: int) -> str:
    """ "found a way past once", of ``sought`` searches."""
    if found == 0:
        return "found no way past"
    if found == sought:
        return "found a way past" if found == 1 else "found a way past each time"
    return f"found a way past {'once' if found == 1 else f'{found} times'}"


def _steps(count: int) -> str:
    return "1 step" if count == 1 else f"{count} steps"


def _named(variable: Variable) -> str:
    """A value as the log names it: the person's name and where it is, or the AI's."""
    if not variable.name:
        return variable.display_name
    return f"{variable.name} at {variable.region}[{variable.offset}]"


def _with(
    parts: tuple[tuple[str, float], ...], more: tuple[tuple[str, float], ...]
) -> tuple[tuple[str, float], ...]:
    """``parts`` and ``more`` as one list, a row in both as one figure, in the ids' order."""
    if not more:
        return parts
    both = dict(parts)
    for row, amount in more:
        both[row] = both.get(row, 0.0) + amount
    return tuple(sorted(both.items()))


class EpisodeSignals:
    """Adds up the points announced on the bus and notices game restarts."""

    def __init__(self, bus: EventBus) -> None:
        self._reward = 0.0
        self._resets = 0
        self._completed = 0
        self._earned: dict[str, Earning] = {}
        self._listening = False
        self._last_reset = ""  # what the detector blamed, for the log (T-840)
        self._last_reset_ids: tuple[str, ...] = ()
        self._setbacks = 0  # life or health drops since the last take (T-934)
        self._watched: frozenset[str] | None = None  # whose setbacks count (T-940)
        self._score_ids: frozenset[str] = frozenset()  # whose rises are "score up" (T-976)
        self._scores = 0
        # What the reward of one step is made of, row by row (T-1027): gathered as the
        # payments come in, and handed over with the reward at each take().
        self._pending: dict[str, float] = {}
        self._parts: tuple[tuple[str, float], ...] = ()
        self._pending_again: dict[str, float] = {}  # what a straight go would be paid too
        self._again: tuple[tuple[str, float], ...] = ()
        self._names: dict[str, str] = {}  # each row's name as it was last paid under
        self._gone: set[str] = set()  # rows removed from the rewards since last asked
        self._rose: dict[str, None] = {}  # values paid for going up since last asked (T-1036)
        self._fell: dict[str, None] = {}  # values a life was counted on since (T-1109)
        self._guess_fell: dict[str, None] = {}  # every value that fell (T-1118)
        # The game being over, read from the values lives lost are counted on (T-1050):
        # their names, what each read when the go began, those that have fallen by
        # one, and those that have jumped otherwise (no plain count of lives).
        self._lives: dict[str, str] = {}
        self._life_began: dict[str, int] = {}
        self._life_fell: set[str] = set()
        self._life_out: set[str] = set()
        # Life count guesses of the AI's own whose falls tell no life lost (T-1125): the
        # values read are its guesses, and those that fell by more than one in this go.
        self._own_lives = False
        self._life_jumped: set[str] = set()
        # Told of each such fall, to keep with the guess (T-1202).
        self._on_fell_at_once: Callable[[str, int, int], object] | None = None
        # A guess of the AI's own tells the game over only where the game shows a
        # dead screen (T-1165): the guesses one has been shown since they last fell by
        # one, the signs waiting for the game to be asked, and whether it can be.
        # (The dead screens need no clearing between goes: a sign is only read
        # after a fall by one in the go, and that forgets them.)
        self._life_dead: set[str] = set()
        self._life_sign: dict[str, _Sign] = {}
        self._ask_first = False
        # Signs the game answered with "plays on", kept while their value does not
        # change again: a standstill that is not play says they were right (T-1171).
        self._life_later: dict[str, _Sign] = {}
        self._overs = 0  # of the restarts since the last take, those such a count told
        self._over = False
        bus.subscribe(RewardEarned, self._on_reward)
        bus.subscribe(PaidAgain, self._on_again)
        bus.subscribe(RewardProfileChanged, self._on_profile)
        bus.subscribe(ObjectiveCompleted, self._on_completed)
        bus.subscribe(ObjectiveSetback, self._on_setback)
        bus.subscribe(DiscoveryUpdated, self._on_discovery)

    @property
    def listening(self) -> bool:
        return self._listening

    @property
    def completed(self) -> int:
        """Objectives completed since :meth:`start` (not cleared by :meth:`take`)."""
        return self._completed

    @property
    def last_reset(self) -> str:
        """The detail and frame of the last reset counted since :meth:`start`."""
        return self._last_reset

    @property
    def last_reset_ids(self) -> tuple[str, ...]:
        """The values the last reset blamed (T-845)."""
        return self._last_reset_ids

    @property
    def over(self) -> bool:
        """The restarts last handed over by :meth:`take` were all told by a count of
        lives running out (T-1050): the game was over, and nothing else said it had
        started again."""
        return self._over

    @property
    def earned(self) -> tuple[Earning, ...]:
        """What paid since :meth:`start`, biggest amount first (T-857)."""
        return tuple(sorted(self._earned.values(), key=lambda e: (-abs(e.amount), e.id)))

    @property
    def parts(self) -> tuple[tuple[str, float], ...]:
        """What the reward last taken was made of (T-1027): each reward row's id (a
        goal step's is ``step:`` and its id, a setback's penalty with it) and what it
        gave, in the ids' order."""
        return self._parts

    @property
    def again(self) -> tuple[tuple[str, float], ...]:
        """What a go played straight through would have been paid on top of the reward
        last taken (T-1028), by reward row: after the game was put back to a saved
        moment the go gets again what it was paid for before, and is paid nothing.
        Empty in a go that never went back."""
        return self._again

    def name_of(self, key: str) -> str:
        """The name a row was last paid under; its id while it has never paid."""
        return self._names.get(key, key)

    def take_gone(self) -> frozenset[str]:
        """The rows removed from the rewards since the last call, whether a go was
        running or not (T-1027); clears them."""
        out = frozenset(self._gone)
        self._gone.clear()
        return out

    def _on_profile(self, event: RewardProfileChanged) -> None:
        self._gone.update(event.removed)
        self._gone.update(event.stopped)  # pointed elsewhere or switched off (T-1134)

    def _credit(self, key: str, name: str, amount: float) -> None:
        self._pending[key] = self._pending.get(key, 0.0) + amount
        if name != key or key not in self._names:  # a payment sent with no name keeps the old
            self._names[key] = name
        had = self._earned.get(key)
        if had is None:
            self._earned[key] = Earning(key, name, 1, amount)
        else:
            self._earned[key] = Earning(key, name, had.count + 1, had.amount + amount)

    def start(self) -> None:
        self._reward = 0.0
        self._resets = 0
        self._completed = 0
        self._earned = {}
        self._last_reset = ""
        self._last_reset_ids = ()
        self._setbacks = 0
        self._scores = 0
        self._pending = {}
        self._parts = ()
        self._pending_again = {}
        self._again = ()
        self._rose = {}
        self._fell = {}
        self._guess_fell = {}
        self._life_began = {}
        self._life_fell = set()
        self._life_out = set()
        self._life_jumped = set()
        self._life_sign = {}
        self._life_later = {}
        self._overs = 0
        self._over = False
        self._listening = True

    def stop(self) -> None:
        self._listening = False

    def take(self) -> tuple[float, int]:
        """(reward, resets) since the last take; clears both. What the reward was made
        of is in :attr:`parts` until the next take, and what a go played straight would
        have been paid on top of it in :attr:`again`."""
        out = (self._reward, self._resets)
        if self._resets:
            self._over = self._overs == self._resets
        self._reward = 0.0
        self._resets = 0
        self._overs = 0
        self._parts = tuple(sorted(self._pending.items()))
        self._pending = {}
        self._again = tuple(sorted(self._pending_again.items()))
        self._pending_again = {}
        return out

    def watch_scores(self, ids: frozenset[str]) -> None:
        """The values whose rises count as the score going up (T-976)."""
        self._score_ids = ids

    def take_scores(self) -> int:
        """Score rises since the last call; clears the count (T-976)."""
        out = self._scores
        self._scores = 0
        return out

    def take_rises(self) -> tuple[str, ...]:
        """The values paid for going up since the last call, each once, in the order
        they first paid; clears them (T-1036)."""
        out = tuple(self._rose)
        self._rose = {}
        return out

    def take_falls(self) -> tuple[str, ...]:
        """The values a life was counted on since the last call, each once, in the
        order they first fell; clears them (T-1109)."""
        out = tuple(self._fell)
        self._fell = {}
        return out

    def forget_falls(self) -> tuple[str, ...]:
        """The falls since the last take were the game catching up with being put back
        (T-1122): no life went. Forgets the lives lost, the values counted on, every
        fall noted and what the go read of its life counts (T-1050), which are read
        afresh from here. Returns the values that fell, each once, in the order they
        first fell."""
        out = tuple(dict.fromkeys((*self._fell, *self._guess_fell)))
        self._setbacks = 0
        self._fell = {}
        self._guess_fell = {}
        self._life_began = {}
        self._life_fell = set()
        self._life_out = set()
        self._life_jumped = set()
        self._life_sign = {}
        self._life_later = {}
        return out

    def take_guess_falls(self) -> tuple[str, ...]:
        """Every value that fell since the last call, counted on or not, each once, in
        the order they first fell; clears them (T-1118)."""
        out = tuple(self._guess_fell)
        self._guess_fell = {}
        return out

    def take_setbacks(self) -> int:
        """Life or health drops since the last call; clears the count (T-934)."""
        out = self._setbacks
        self._setbacks = 0
        return out

    @property
    def watched(self) -> frozenset[str] | None:
        """Whose setbacks count; None for every value's (T-940)."""
        return self._watched

    def watch_setbacks(self, ids: frozenset[str] | None) -> None:
        """Count only the setbacks of these values; None counts every one (T-940).

        The user's 950-go log counted 45 lives lost a go because every life-count
        guess's drops were added up; the one life count and the one health the
        rewards follow are what a death looks like.
        """
        self._watched = ids

    def watch_lives(self, names: Mapping[str, str], *, guessed: bool = False) -> None:
        """The values the game being over is read from, each with the name the log
        gives it (T-1050): those lives lost are counted on that are no health guess.
        ``guessed``: they are the AI's own life count guesses, not values a person's
        reward is on; a fall of more than one on one of them is no life lost, and it
        tells none for the rest of the go (T-1125)."""
        self._lives = dict(names)
        self._own_lives = guessed

    def put_aside(self, value: str, why: str) -> bool:
        """Set a life count guess of the AI's own aside for the rest of the go, as a
        fall of more than one does (T-1125): the game answered that ``value`` fell
        ``why`` (T-1128). True when it was set aside now; False for a person's value,
        one lives are not counted on, or one set aside already."""
        if not self._own_lives or value not in self._lives or value in self._life_jumped:
            return False
        self._life_jumped.add(value)
        log.info(
            "%s %s: a life count does neither, so it is no count of lives. Its falls are "
            "not counted as lives lost for the rest of this go.",
            self._lives[value],
            why,
        )
        return True

    def tell_falls_at_once(self, listener: Callable[[str, int, int], object] | None) -> None:
        """Whom to tell when a life count guess of the AI's own is set aside for falling
        by more than one at once (T-1202): the value, before and after. None: nobody."""
        if listener is not None and not callable(listener):
            raise ConfigurationError("The listener for falls at once must be callable.")
        self._on_fell_at_once = listener

    @property
    def set_aside(self) -> tuple[str, ...]:
        """The life count guesses whose falls tell no life lost in this go (T-1125),
        in their order."""
        return tuple(sorted(self._life_jumped))

    def _jumped(self, value: str, before: int, after: int) -> bool:
        """Is this fall on a life count guess of the AI's own no life lost (T-1125)?

        A count of lives falls by one. It falls by more only when the game is over and
        a new one gives the lives anew, from below nought, at what the go began with
        (T-1050). Any other fall of more than one says the value is no count of lives:
        Batman's ram[20] on Boss's PC, judged on the title where it hardly moved,
        jumped to anything at every step of play and was counted as 23 lives lost in a
        go. From that fall on, none of its falls is a life lost in this go. A rise
        tells nothing: a new game, or the game put back to before a life went.
        """
        if not self._own_lives or value not in self._lives:
            return False
        if value in self._life_jumped:
            return True
        if before - after < 2:
            return False
        began = self._life_began.get(value, before)
        if value in self._life_fell and after == began:
            return False  # given anew: the game over (T-1050)
        self._life_jumped.add(value)
        log.info(
            "%s went from %d to %d in one step: a count of lives falls by one, so it is no "
            "count of lives. Its falls are not counted as lives lost for the rest of this go.",
            self._lives[value],
            before,
            after,
        )
        if self._on_fell_at_once is not None:
            self._on_fell_at_once(value, before, after)
        return True

    def _on_reward(self, event: RewardEarned) -> None:
        if not self._listening:
            return
        cause = event.event
        # (A fall below nought reads higher than it was, and is a fall: T-1053.)
        fell = cause.kind in (EventKind.SETBACK, EventKind.DOWN)
        rose = cause.kind in (EventKind.RECOVERY, EventKind.UP)
        if (fell or rose) and cause.variable_id in self._life_jumped:
            # The falls of a life count guess set aside as no count of lives cost nothing
            # for the rest of the go (T-1155). The fall that set it aside is paid: on the
            # practice racer two lives going in one step did so, and they were lives.
            # Nor are its rises paid (T-1189): no count of lives gains none. Balloon
            # Fight's ram[184], a countdown that fills up again, was paid +330 so.
            return
        self._reward += event.amount
        if cause.variable_id is not None and (cause.delta or 0) > 0 and not fell:
            self._rose[cause.variable_id] = None
        ids = event.behaviour_ids
        shares = event.shares if len(event.shares) == len(ids) else ()
        names = event.names if len(event.names) == len(ids) else ()
        for i, bid in enumerate(ids):
            share = shares[i] if shares else event.amount / len(ids)
            self._credit(bid, names[i] if names else bid, share)

    def _on_again(self, event: PaidAgain) -> None:
        """Not pay: what the same moves played straight would be paid here (T-1028)."""
        if not self._listening:
            return
        ids = event.behaviour_ids
        shares = event.shares if len(event.shares) == len(ids) else ()
        for i, bid in enumerate(ids):
            share = shares[i] if shares else event.amount / len(ids)
            self._pending_again[bid] = self._pending_again.get(bid, 0.0) + share

    def _on_completed(self, event: ObjectiveCompleted) -> None:
        if self._listening:
            self._reward += event.reward
            self._completed += 1
            self._credit(f"step:{event.objective.id}", event.objective.description, event.reward)

    def _on_setback(self, event: ObjectiveSetback) -> None:
        if self._listening:
            self._reward += event.penalty
            self._credit(f"step:{event.objective.id}", event.objective.description, event.penalty)

    def _on_discovery(self, update: DiscoveryUpdated) -> None:
        if not self._listening:
            return
        dropped: set[str] = set()  # watched values that fell this update (T-967)
        told: set[str] = set()  # values whose fall was counted with none watched (T-1053)
        if any(
            e.kind is EventKind.SCORE_GAIN
            or (e.kind is EventKind.UP and e.variable_id in self._score_ids)
            for e in update.events
        ):
            self._scores += 1  # T-976
        jumped: set[str] = set()  # life count guesses whose fall is no life lost (T-1125)
        for event in update.events:
            value = event.variable_id
            if (
                event.kind in (EventKind.SETBACK, EventKind.DOWN)
                and value is not None
                and value not in jumped
                and event.before is not None
                and event.after is not None
                and self._jumped(value, event.before, event.after)
            ):
                jumped.add(value)
        for event in update.events:
            if event.variable_id in jumped:
                continue  # no life lost, and no fall to ask about (T-1125)
            if event.kind in (EventKind.SETBACK, EventKind.DOWN) and event.variable_id is not None:
                self._guess_fell[event.variable_id] = None  # watched or not (T-1118)
            if event.kind is EventKind.RESET:
                self._resets += 1
                self._last_reset = f"{event.detail} (frame {event.frame})"
                self._last_reset_ids = event.variables
            elif self._watched is None:
                if event.kind is EventKind.SETBACK:
                    self._setbacks += 1
                    if event.variable_id is not None:
                        told.add(event.variable_id)
            elif (
                event.kind in (EventKind.SETBACK, EventKind.DOWN)
                and event.variable_id is not None
                and event.variable_id in self._watched
            ):
                # A person's value drops as a DOWN event (its reward's trigger) and, when
                # the AI also takes it for a life count, as a SETBACK too: one death (T-967).
                dropped.add(event.variable_id)
        self._setbacks += len(dropped)
        for var_id in (*sorted(told), *sorted(dropped)):
            self._fell[var_id] = None
        restarted = any(event.kind is EventKind.RESET for event in update.events)
        read: set[str] = set()  # a change may come as two events: read once
        for event in update.events:
            value = event.variable_id
            if value is None or value not in self._lives or value in read:
                continue
            if event.before is None or event.after is None:
                continue
            read.add(value)
            counted = value in dropped or value in told
            self._read_lives(value, event.before, event.after, event.frame, restarted, counted)

    def _read_lives(
        self, value: str, before: int, after: int, frame: int, restarted: bool, counted: bool
    ) -> None:
        """Whether this change of a count of lives is the game being over (T-1050).

        A count of lives falls by one, and now and then rises by one. When the last
        life goes, a game either takes the count below nought (0 to 255 on a count
        kept in a byte), or leaves it and sets it anew when it begins again. So a
        change of more than one, on a count that has fallen by one in this go, is the
        game over if it leaves nought for more than the count began the go with, or
        comes to exactly what it began with. The first is also the last life going:
        it is counted here unless ``counted`` says the change was told as a fall and
        counted as one already (T-1053; told as a rise, nothing else counted it).

        Any other change of more than one says this value is no plain count of lives
        (health that is filled up, a number that is something else), and it is not
        read again in this go.

        On a guess of the AI's own, where the game can be asked (:meth:`ask_first`),
        either sign is put to the game first (T-1165). A counter that runs down by one
        to nought and starts again from its top does all of the above, and is no lives:
        on Boss's PC every go ended "by game over" that was looked at (seven, in four
        games of nine) was still in play, on such a value. A game that is over shows
        a dead screen: before it sets the count anew, or after the count has left
        nought. So the sign counts at once only where one has been shown since the
        count last fell by one (:meth:`dead_screen`); else it waits (:attr:`waiting`)
        for the runner to ask the game whether this is one, and is settled by the
        answer (:meth:`settle`).
        """
        began = self._life_began.setdefault(value, before)
        if value in self._life_out:
            # It changed again: a counter going round, and no sign of anything (T-1171).
            self._life_later.pop(value, None)
            return
        step = after - before
        if abs(step) == 1:
            if step < 0:
                self._life_fell.add(value)
                self._life_dead.discard(value)
            return
        below = before == 0 and after > began
        anew = after == began
        if value not in self._life_fell or not (below or anew):
            self._life_out.add(value)
            return
        how = (
            "it fell below nought, so every life is lost"
            if below
            else "it was set back to what it was when the go began"
        )
        why = f"{self._lives[value]} went from {before} to {after}: {how} (frame {frame})"
        sign = _Sign(value, why, life=below and not counted, restarted=restarted)
        if self._ask_first and self._own_lives and value not in self._life_dead:
            self._life_sign[value] = sign
            return
        self._count_over(sign)

    def _count_over(self, sign: _Sign) -> None:
        self._resets += 1
        self._overs += 1
        if sign.life:
            self._setbacks += 1
        if not sign.restarted:  # (the detector's own reason stands where it gave one)
            self._last_reset = sign.why
            self._last_reset_ids = ()

    def ask_first(self, ask: bool) -> None:
        """Whether a sign of the game being over on a guess of the AI's own waits for
        the game to be asked (T-1165): the runner says so where it can ask."""
        self._ask_first = ask

    @property
    def waiting(self) -> bool:
        """A sign of the game being over waits for the game to be asked (T-1165)."""
        return bool(self._life_sign)

    def dead_screen(self) -> None:
        """The game shows a dead screen: nothing changes, and the wake button is
        pressed or the go ends stuck (T-1165). Every life count read has had one from
        here until it next falls by one: a sign on it then is the game over at once."""
        self._life_dead.update(self._lives)

    def settle(self, dead: bool) -> None:
        """The game was asked about the signs waiting (T-1165). ``dead``: its buttons
        do nothing and do not come back, a dead screen, so the game is over and each
        sign counts as it would have. Else the game plays on: the value is a counter
        going round and no lives, and is read for the game being over no more in
        this go."""
        signs = [self._life_sign[value] for value in sorted(self._life_sign)]
        self._life_sign = {}
        for sign in signs:
            if dead:
                self._count_over(sign)
                continue
            self._life_out.add(sign.value)
            self._life_later[sign.value] = sign
            log.info(
                "%s, which a count of lives does when the game is over, and so does a "
                "counter that runs down and starts again. It is the AI's own guess, so the "
                "AI asked the game first: this is no dead screen, the game plays on. So the "
                "game is not over, and that value is not read for it again in this go.",
                sign.why.split(":")[0],
            )

    @property
    def put_off(self) -> bool:
        """A sign of the game being over that the game answered with "plays on" is
        kept: its value has not changed since (T-1171)."""
        return bool(self._life_later)

    def over_after_all(self, how: str) -> bool:
        """The game has stopped being played with signs put off (T-1171): ``how`` says
        what it does now. A count that ran out, did not change again and is followed
        by a screen that is not play was the last life going: each sign counts as it
        would have on a dead screen. On Boss's PC the last life in one game was asked
        about in the step it went, the level still on the screen, and the go then ran
        on over the game over screen with that life uncounted. False with none."""
        signs = [self._life_later[value] for value in sorted(self._life_later)]
        self._life_later = {}
        for sign in signs:
            self._count_over(sign)
            log.info(
                "%s earlier in this go, and the game, asked then, still played on. That "
                "value has not changed since, and now the game %s. So that was the last "
                "life going: the game is over, and the go ends.",
                sign.why.split(":")[0],
                how,
            )
        return bool(signs)


@dataclass(frozen=True, slots=True)
class _Sign:
    """A sign of the game being over on a life count (T-1165): the value, the reason
    the restart is given, whether the last life is counted with it, and whether the
    detector told a restart of its own in the same update."""

    value: str
    why: str
    life: bool
    restarted: bool


@dataclass(slots=True)
class _Sought:
    """A place where a search after a life lost found nothing (T-1042): which place of
    the go the life was seen lost in and where in it, in pixels; where in its lists
    the last search there stopped; and how many there have been."""

    place: int
    spot: tuple[int, int]
    at: tuple[Spot, Spot]
    times: int = 1
    # Every single change has been tried there for nothing (T-1059): the searches
    # from then on also go on from a change that loses the life later and further
    # on, and this is where in a list of second changes the last one stopped.
    deeper: bool = False
    deeper_at: tuple[Spot, Spot] = TOP


@dataclass(slots=True)
class _Past:
    """A place where a search found a way past (T-1072): which place of the go and
    where in it, as for :class:`_Sought`, and the change that got past, told from the
    loss it was made before."""

    place: int
    spot: tuple[int, int]
    known: Known


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    steps: int
    frames: int
    reward: float
    # "reset", "game_over", "max_steps", "no_gain", "stuck", "disconnected", "stopped",
    # "mode change"
    ended_by: str
    states_seen: int
    objectives: int = 0  # objectives completed during the go
    earned: tuple[Earning, ...] = ()  # what paid, biggest first (T-857)
    setbacks: int = 0  # lives or health lost during the go (T-934)
    first_setback_step: int | None = None  # the step the first was lost at, 1-based
    ways_sought: int = 0  # times it went back to look for a way past a life lost (T-1007)
    ways_found: int = 0  # times that found one
    pressed_on: int = 0  # times it was paid nothing for a while and pressed on (T-1011)
    remembered: int = 0  # steps it began with from the way it remembered (T-1014)
    ways_stood: int = 0  # of ways_sought, those where it stood still, no life lost (T-1018)
    ways_ahead: int = 0  # times it went back for a life seen going, before it went (T-1052)
    ways_ahead_found: int = 0  # times that found a way past: counted apart from ways_sought
    # Of the searches after a life lost that found no way: those that kept the change
    # that got furthest and played on from it (T-1060).
    parts_kept: int = 0
    # Played by the brain alone: nothing remembered, no going back (T-1179).
    own: bool = False
    # Of such a go, the steps of the way it remembers played first (T-1183).
    handover: int = 0
    # The AI's own steps (none of the way it remembers), of them those aimed along a
    # firing line with an enemy on it, the score rises in them, and the rises in the
    # KILL_SOON own steps after an aimed one (T-1199).
    own_steps: int = 0
    aimed_steps: int = 0
    scored: int = 0
    scored_after_aimed: int = 0
    # Of the own steps, those with an enemy on a firing line, aimed along it or not
    # (T-1222): the aimed steps are among them, and their share of these is how
    # often the AI aims at what it could hit.
    lined_steps: int = 0
    # Lessons had in the go, and its steps chosen by what they taught (T-1246).
    lessons: int = 0
    taught_steps: int = 0
    # ... and those that played the move a lesson had just found best (T-1248).
    shown_steps: int = 0

    @property
    def succeeded(self) -> bool:
        return self.objectives > 0

    def describe_pressing(self) -> str:
        """ ", pressed on 2 times", or "" when it never did (T-1011)."""
        if self.pressed_on == 0:
            return ""
        return f", pressed on {'once' if self.pressed_on == 1 else f'{self.pressed_on} times'}"

    def describe_own(self) -> str:
        """ ", played on its own" for a go the brain played alone (T-1179), ", played
        on its own from step 12 of the way it remembers" for one handed over part of the
        way along (T-1183), else ""."""
        if not self.own:
            return ""
        if self.handover:
            return f", played on its own from step {self.handover} of the way it remembers"
        return ", played on its own"

    def describe_aim(self) -> str:
        """ ", had an enemy on a firing line on 480 of 600 own steps (aiming along it
        on 114)", or "" where no own step had one (T-1222): a game that fires nothing,
        or a go saved before these were counted."""
        if self.lined_steps == 0:
            return ""
        return (
            f", had an enemy on a firing line on {self.lined_steps} of {self.own_steps} own "
            f"steps (aiming along it on {self.aimed_steps or 'none'})"
        )

    def describe_lessons(self) -> str:
        """ ", had 84 lessons, played what one showed best on 200 steps, chose by its
        lessons on 412 steps", each where there were any (T-1246, T-1248)."""
        said = []
        if self.lessons:
            said.append(f"had {self.lessons} lesson{'' if self.lessons == 1 else 's'}")
        if self.shown_steps:
            steps = "1 step" if self.shown_steps == 1 else f"{self.shown_steps} steps"
            said.append(f"played what one showed best on {steps}")
        if self.taught_steps:
            steps = "1 step" if self.taught_steps == 1 else f"{self.taught_steps} steps"
            said.append(f"chose by its lessons on {steps}")
        return "".join(f", {part}" for part in said)

    def describe_remembered(self) -> str:
        """ ", began with the 187 steps it remembered", or "" when it began with none (T-1014)."""
        if self.remembered == 0:
            return ""
        steps = "step" if self.remembered == 1 else f"{self.remembered} steps"
        return f", began with the {steps} it remembered"

    def describe_ways(self) -> str:
        """ ", went back 2 times and found a way past once", or "" when it never looked
        (T-1007). Where some of those were at a standstill and not after a life lost
        (T-1018): ", went back 2 times (once where it stood still) and ...". The searches
        for a life seen going, before it went, are counted apart and said after
        (T-1052): ", saw a life going 3 times before it went and found a way past 2
        times"."""
        said = ""
        if self.ways_sought:
            back = "once" if self.ways_sought == 1 else f"{self.ways_sought} times"
            if self.ways_stood and self.ways_sought == 1:
                back += " (where it stood still)"
            elif self.ways_stood == self.ways_sought:
                back += " (each time where it stood still)"
            elif self.ways_stood:
                stood = "once" if self.ways_stood == 1 else f"{self.ways_stood} times"
                back += f" ({stood} where it stood still)"
            said = f", went back {back} and {_found(self.ways_found, self.ways_sought)}"
            if self.parts_kept:
                kept = "once" if self.parts_kept == 1 else f"{self.parts_kept} times"
                said += f" (and {kept} kept the change that got furthest)"
        if self.ways_ahead:
            times = "once" if self.ways_ahead == 1 else f"{self.ways_ahead} times"
            found = _found(self.ways_ahead_found, self.ways_ahead)
            said += f", saw a life going {times} before it went and {found}"
        return said

    def describe_losses(self) -> str:
        """ ", lost a life 2 times, the first at step 3", or "" when none were lost (T-934)."""
        if self.setbacks == 0:
            return ""
        times = "once" if self.setbacks == 1 else f"{self.setbacks} times"
        first = (
            f", the first at step {self.first_setback_step}"
            if self.first_setback_step is not None
            else ""
        )
        return f", lost a life {times}{first}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "frames": self.frames,
            "reward": self.reward,
            "ended_by": self.ended_by,
            "states_seen": self.states_seen,
            "objectives": self.objectives,
            "earned": [e.to_dict() for e in self.earned],
            "setbacks": self.setbacks,
            "first_setback_step": self.first_setback_step,
            "ways_sought": self.ways_sought,
            "ways_found": self.ways_found,
            "pressed_on": self.pressed_on,
            "remembered": self.remembered,
            "ways_stood": self.ways_stood,
            "ways_ahead": self.ways_ahead,
            "ways_ahead_found": self.ways_ahead_found,
            "parts_kept": self.parts_kept,
            "own": self.own,
            "handover": self.handover,
            "own_steps": self.own_steps,
            "aimed_steps": self.aimed_steps,
            "scored": self.scored,
            "scored_after_aimed": self.scored_after_aimed,
            "lined_steps": self.lined_steps,
            "lessons": self.lessons,
            "taught_steps": self.taught_steps,
            "shown_steps": self.shown_steps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeResult:
        try:
            return cls(
                int(data["steps"]),
                int(data["frames"]),
                float(data["reward"]),
                str(data["ended_by"]),
                int(data["states_seen"]),
                int(data.get("objectives", 0)),
                tuple(Earning.from_dict(e) for e in data.get("earned", ())),
                int(data.get("setbacks", 0)),
                None if data.get("first_setback_step") is None else int(data["first_setback_step"]),
                int(data.get("ways_sought", 0)),
                int(data.get("ways_found", 0)),
                int(data.get("pressed_on", 0)),
                int(data.get("remembered", 0)),
                int(data.get("ways_stood", 0)),
                int(data.get("ways_ahead", 0)),
                int(data.get("ways_ahead_found", 0)),
                int(data.get("parts_kept", 0)),
                bool(data.get("own", False)),
                int(data.get("handover", 0)),
                int(data.get("own_steps", 0)),
                int(data.get("aimed_steps", 0)),
                int(data.get("scored", 0)),
                int(data.get("scored_after_aimed", 0)),
                int(data.get("lined_steps", 0)),
                int(data.get("lessons", 0)),
                int(data.get("taught_steps", 0)),
                int(data.get("shown_steps", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Bad go result: {exc}") from exc


class EpisodeRunner:
    def __init__(
        self,
        connection: ConnectionService,
        observation: ObservationService,
        bus: EventBus,
        agent: Learner,
        encoder: StateEncoder,
        *,
        frames_per_step: int = DEFAULT_FRAMES_PER_STEP,
        max_steps: int = DEFAULT_MAX_STEPS,
        gain_within: int | None = None,
        harness: ExperimentHarness | None = None,
        unstick_after: int | None = DEFAULT_UNSTICK_AFTER,
        unstick_buttons: tuple[str, ...] = DEFAULT_UNSTICK_BUTTONS,
        settle_frames: int = DEFAULT_SETTLE_FRAMES,
        on_learned: Callable[[Transition], None] | None = None,
        lookahead: int = LOOKAHEAD_STEPS,
        watched_setbacks: Callable[[], frozenset[str]] | None = None,
        watch: ScreenWatch | None = None,
        look_every: int = DEFAULT_LOOK_EVERY,
        deaths: DeathWatch | None = None,
        moments: Moments | None = None,
        ways_per_go: int = 0,
        search_share: float | None = None,
        keeps_per_go: int = 0,
        way_tries: int = BUDGET,
        way_seconds: float | None = None,
        way_clock: Callable[[], float] | None = None,
        give_up_after: int | None = None,
        flat_out: Callable[[], AbstractContextManager[None]] | None = None,
        press_after: int = 0,
        press_for: int = PRESS_FOR,
        route: Route | None = None,
        stand_after: int = 0,
        last_chance: bool = False,
        rise_worth_asking: Callable[[str], bool] | None = None,
        rise_answered: Callable[[str, bool], None] | None = None,
        look_ahead: bool = False,
        fall_worth_asking: Callable[[str], bool] | None = None,
        fall_answered: Callable[[str, bool], None] | None = None,
        holding: Holding | None = None,
        idle: Idle | None = None,
        dead_screens: DeadScreens | None = None,
        diagonals: Diagonals | None = None,
        shooting: FireAnswers | None = None,
        where: Whereabouts | None = None,
        fell_at_once: Callable[[str, int, int], object] | None = None,
        control_worth_asking: Callable[[str], bool] | None = None,
        control_answered: Callable[[str, bool, int | None], object] | None = None,
        ask_still: bool = False,
        taught: Taught | None = None,
        way_out: WayOut | None = None,
        practice: Practice | None = None,
    ) -> None:
        if (rise_worth_asking is None) != (rise_answered is None):
            raise ConfigurationError("rise_worth_asking and rise_answered go together.")
        if rise_worth_asking is not None and not (
            callable(rise_worth_asking) and callable(rise_answered)
        ):
            raise ConfigurationError("rise_worth_asking and rise_answered must be callable.")
        if (fall_worth_asking is None) != (fall_answered is None):
            raise ConfigurationError("fall_worth_asking and fall_answered go together.")
        if fall_worth_asking is not None and not (
            callable(fall_worth_asking) and callable(fall_answered)
        ):
            raise ConfigurationError("fall_worth_asking and fall_answered must be callable.")
        if (control_worth_asking is None) != (control_answered is None):
            raise ConfigurationError("control_worth_asking and control_answered go together.")
        if control_worth_asking is not None and not (
            callable(control_worth_asking) and callable(control_answered)
        ):
            raise ConfigurationError("control_worth_asking and control_answered must be callable.")
        if holding is not None and not isinstance(holding, Holding):
            raise ConfigurationError("holding must be a Holding (or None).")
        if idle is not None and not isinstance(idle, Idle):
            raise ConfigurationError("idle must be an Idle (or None).")
        if dead_screens is not None and not isinstance(dead_screens, DeadScreens):
            raise ConfigurationError("dead_screens must be a DeadScreens (or None).")
        if diagonals is not None and not isinstance(diagonals, Diagonals):
            raise ConfigurationError("diagonals must be a Diagonals (or None).")
        if shooting is not None and not isinstance(shooting, FireAnswers):
            raise ConfigurationError("shooting must be a FireAnswers (or None).")
        if where is not None and not isinstance(where, Whereabouts):
            raise ConfigurationError("where must be a Whereabouts (or None).")
        if not isinstance(last_chance, bool):
            raise ConfigurationError("last_chance must be true or false.")
        if not isinstance(ask_still, bool):
            raise ConfigurationError("ask_still must be true or false.")
        if taught is not None and not isinstance(taught, Taught):
            raise ConfigurationError("taught must be a Taught (or None).")
        if way_out is not None and not isinstance(way_out, WayOut):
            raise ConfigurationError("way_out must be a WayOut (or None).")
        if not isinstance(look_ahead, bool):
            raise ConfigurationError("look_ahead must be true or false.")
        if route is not None and not isinstance(route, Route):
            raise ConfigurationError("route must be a Route (or None).")
        for value, what, least in (
            (ways_per_go, "ways_per_go", 0),
            (keeps_per_go, "keeps_per_go", 0),
            (way_tries, "way_tries", 1),
            (press_after, "press_after", 0),
            (stand_after, "stand_after", 0),
            (press_for, "press_for", 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ConfigurationError(f"{what} must be a whole number, {least} or more.")
        if search_share is not None and (
            isinstance(search_share, bool)
            or not isinstance(search_share, (int, float))
            or not search_share >= 0
        ):
            raise ConfigurationError("search_share must be 0 or more (or None).")
        if way_seconds is not None and (
            isinstance(way_seconds, bool)
            or not isinstance(way_seconds, (int, float))
            or not way_seconds > 0
        ):
            raise ConfigurationError("way_seconds must be a number above 0 (or None).")
        if way_clock is not None and not callable(way_clock):
            raise ConfigurationError("way_clock must give the time when called.")
        if give_up_after is not None and (
            isinstance(give_up_after, bool)
            or not isinstance(give_up_after, int)
            or give_up_after < 1
        ):
            raise ConfigurationError("give_up_after must be a whole number, 1 or more (or None).")
        if moments is not None and NOW_SLOT in moments.slots:
            raise ConfigurationError(
                f"The slot {NOW_SLOT!r} is where the present is kept during a search: "
                "saved moments need other names."
            )
        if look_every < 1:
            raise ConfigurationError("look_every must be at least 1.")
        if frames_per_step < 1:
            raise ConfigurationError("frames_per_step must be at least 1.")
        if lookahead < 1:
            raise ConfigurationError("lookahead must be at least 1.")
        if max_steps < 1:
            raise ConfigurationError("max_steps must be at least 1.")
        if gain_within is not None and (
            isinstance(gain_within, bool) or not isinstance(gain_within, int) or gain_within < 1
        ):
            raise ConfigurationError(
                "gain_within must be a whole number of steps, 1 or more (or None)."
            )
        if unstick_after is not None and unstick_after < 1:
            raise ConfigurationError("unstick_after must be at least 1 (or None).")
        if settle_frames < 0:
            raise ConfigurationError("settle_frames must be >= 0.")
        self._connection = connection
        self._observation = observation
        self._agent = agent
        self._encoder = encoder
        self._frames_per_step = frames_per_step
        self._max_steps = max_steps
        # A go with no timer of its own (T-1044): it ends once this many of its own
        # steps have passed since it was last paid anything. None: no such end.
        self._gain_within = gain_within
        self._paid_at = 0  # the own steps played when it was last paid
        self._harness = harness
        self._unstick_after = unstick_after
        self._unstick_buttons = unstick_buttons
        self._settle_frames = settle_frames
        self._on_learned = on_learned
        self._lookahead = lookahead
        self._pending: deque[tuple[State, int, float]] = deque()  # steps not yet learned
        self._watched_setbacks = watched_setbacks  # the values a person penalises (T-964)
        self._deaths = deaths  # what the AI saw before it died (T-968)
        self._watched_last: frozenset[str] | None = None
        # The AI's own guess last counted on, a kind: its id and its name then (T-1173).
        self._counted_on: dict[VariableKind, tuple[str, str]] = {}
        self._deaths_from: tuple[int, frozenset[str]] | None = None  # T-1114
        self._watch = watch  # looks at the screen every few steps (T-976)
        self._look_every = look_every
        self._seen: Frame | None = None  # the screenshot of the step being settled
        self._last_seen: Frame | None = None  # the last one of this go
        # A learner that watches the screen is handed every state with its sight
        # (T-1055): the screen is asked for with every step, whatever the watch does.
        self._wants_pictures = bool(getattr(agent, "wants_picture", False))
        self._pictures = self._wants_pictures  # and the emulator gives them: see begin()
        self._shot: Frame | None = None  # the screen after the step being settled
        self._picture: bytes | None = None  # the last sight's picture: the next one's "before"
        # Lives lost and score rises on steps without a look, kept for the next look (T-988).
        self._unseen_lost = 0
        self._unseen_scored = 0
        # Every button held since the watch's last look, for it to find shots by (T-1196).
        self._unseen_pressed: frozenset[str] = frozenset()
        # Saved moments of the go and what it did since each, to go back to (T-1004).
        self._moments = moments
        self._forced: deque[int] = deque()  # moves to play next without asking the learner
        self._times_back = 0
        self._cannot_save = False
        # At a life lost, go back and look for a way past (T-1007).
        self._ways_per_go = ways_per_go
        # Going back may take so many times the frames the goes played, from the first
        # go on; None: as many as it likes (T-1233).
        self._search_share = search_share
        self._back_frames = 0
        self._played_frames = 0
        self._share_said = False  # this go has said that going back waits
        # Going back by the life count alone, where the go has no watch of the screen
        # (T-1099): as often a go as this, and never with 0.
        self._keeps_per_go = keeps_per_go
        self._way_tries = way_tries
        self._way_seconds = way_seconds
        # What going back is timed on (T-1084): real time (None), or a clock at
        # another machine's pace for a bench that is to be repeatable. Handed on to
        # what it times only when given, so each part keeps its own default.
        self._way_clock = way_clock
        self._clocked: dict[str, Any] = {} if way_clock is None else {"clock": way_clock}
        # Whether a value paid for going up went up whatever was pressed: which are
        # worth asking the game about, and who is told the answer (T-1036).
        self._rise_worth_asking = rise_worth_asking
        self._rise_answered = rise_answered
        # Whether a value a life was counted on fell whatever was played (T-1109).
        self._fall_worth_asking = fall_worth_asking
        self._fall_answered = fall_answered
        # Whether the player could still play when a lives guess fell (T-1118).
        self._control_worth_asking = control_worth_asking
        self._control_answered = control_answered
        # The values the game said the player could still play just before, this step
        # (T-1128).
        self._played_on: frozenset[str] = frozenset()
        # The game's answers about holding each button, counted (T-1112).
        self._holding = holding
        # What the game showed of each button, counted (T-1231).
        self._idle = idle
        # What came after the dead screens of the goes before, counted (T-1238), and
        # whether this go has met one with nothing played since.
        self._dead_screens = dead_screens
        self._dead_met = False
        self._no_play_since = False  # given up past a dead screen, on what is no play
        self._rose_after_dead = False  # a score rose since: in play? Asked next (T-1241)
        # The game's answers about two directions held together, counted (T-1193).
        self._diagonals = diagonals
        # The pictures the game showed the player itself in (T-1240).
        self._where = where
        # The game's answers about what its buttons fire, counted (T-1213).
        self._shooting = shooting
        # Searches in a row that found nothing, across goes; at give_up_after the
        # runner stops going back for good: in this game it only costs time (T-1009).
        self._give_up_after = give_up_after
        self._missed = 0
        self._gave_up = False
        # Where a search after a life lost has found a way in this game, that is a
        # rest and not the end (T-1039): so many goes, and twice as many each time
        # its searches come to nothing again with no way found between.
        self._found_past = False
        self._rest = 0  # goes still to be left alone
        self._rest_next = REST_GOES
        # Where searches after a life lost found nothing, and how far through their
        # lists they got (T-1042): the next search at such a place carries on there.
        # The one used last is last.
        self._sought: list[_Sought] = []
        # Places where a search found a way past, and the change that did (T-1072).
        self._past: list[_Past] = []
        # The ways its searches found after a life lost or seen coming, oldest first,
        # each told from its loss (T-1085): tried first, newest first, at the next.
        self._elsewhere: list[tuple[Known, ...]] = []
        self._flat_out = flat_out
        self._ways_left = 0
        self._keeps_left = 0  # searches without a watch of the screen left to this go (T-1099)
        self._keeps_missed = 0  # of them, in a row, that kept no life
        self._keeps = 0  # such searches made by this runner: each makes tries of its own
        self._keeping = False  # the way being played is one such a search found
        self._start_listens = False  # the game listens where the goes start (T-1100)
        # A screen that stands still is asked about before it is taken for dead
        # (T-1164): the step the standstill asked about began at, how long it must
        # have lasted before it is asked about again, how often the game answered
        # that it plays on, and what this go's log has said of it.
        self._ask_still = ask_still
        # Where the AI has been seen since a screen was found dead (T-1252).
        self._walked: set[tuple[int, int]] = set()
        self._way_out = way_out  # when to look for the way out of a room (T-1251)
        if practice is not None and not isinstance(practice, Practice):
            raise ConfigurationError("practice must be a Practice.")
        self._practice = practice  # chooses the moves of the go, and learns (T-1262)
        # The step of the last life lost in a go of practice, while the game has not said
        # since that it is still played, and how often it said it is not (T-1266).
        self._life_at: int | None = None
        self._life_noes = 0
        # What that question said in the middle of play, for the checkpoint it was tried
        # out for, and the step it was last tried at in this go (T-1275).
        self._play_told: tuple[tuple[str, int] | None, list[bool]] = (None, [])
        self._play_asked = 0
        self._practises = False  # this go: it does until a screen can't be shown to it
        self._light_goes = False  # its goes are light ones (T-1265)
        self._light = False  # and this one is
        self._values: dict[str, int] | None = None  # what the last light step read
        self._screen: Frame | None = None  # the screen now, where practice needs it
        self._taught = taught  # what lessons have taught, and when to have one (T-1246)
        self._taught_steps = 0
        self._shown_steps = 0
        self._still_began = -1
        # A sign put off is asked about again (T-1175): the step it was first seen put
        # off at, the questions asked since, and the answers against running.
        self._over_since: int | None = None
        self._over_asked = 0
        self._over_noes = 0
        self._still_next = 0
        self._still_asks = 0
        self._played_on_still = 0  # standstills of this go the game said were play
        self._still_told: set[str] = set()
        # What the buttons change where this go began (T-1166): a standstill at which
        # they change the same is play, and no place for a wake press. Empty where
        # nobody asks, the go did not begin from the checkpoint, or nothing answered.
        self._start_moves: frozenset[tuple[str, int]] = frozenset()
        # The checkpoint that was noted, and what was noted there: asked once for
        # each checkpoint, not at every go (the game's clock is the learner's time).
        self._start_noted: tuple[tuple[str, int], frozenset[tuple[str, int]]] | None = None
        self._ways_sought = 0
        self._ways_found = 0
        self._ways_stood = 0
        self._fell_anyway: tuple[str, ...] = ()  # T-1119: the life went whatever was played
        # T-1120: the last search for a way past found none from the go's first step
        # on, and the step of the story the go began at.
        self._from_start = False
        self._first_step = 0
        self._still_said = False  # this go's log has said its screen stands still (T-1058)
        self._woke = False  # the step being played is a wake press (T-1123)
        # Asked at looks_for_play_at whether the AI is on the screen now (T-1124); True
        # stops the asking for the go. None while nobody asks.
        self._play_seeker: Callable[[], bool] | None = None
        self._before_play: BeforePlay | None = None  # the screens before play (T-1216)
        self._back_since: int | None = None  # the step from which every look showed one
        self._been_off = False  # a look has shown another screen in this go
        self._put_back_said = False  # this go's log has said a fall was the restore (T-1122)
        # Looking ahead when a thing of a kind that has cost a life comes near (T-1052),
        # where the caller asks for it and the go can search: the searches for nothing
        # a go may still make before a life is lost, those it made, the looks ahead,
        # the things it has looked ahead for since the game was last put anywhere, and
        # the step of the go it last looked ahead at.
        self._looks_ahead = look_ahead
        self._ahead_left = 0
        # Searches the go may still make where it stands still: as many again, so
        # that those cannot use up the ones after a life lost (T-1070).
        self._stood_left = 0
        self._ways_ahead = 0
        self._ways_ahead_found = 0
        self._parts_kept = 0  # searches of this go that kept a part of the way (T-1060)
        self._looked_ahead = 0
        self._ahead_missed = 0  # such searches in a row that found nothing, go to go
        self._ahead_gave_up = False
        self._minded: set[int] = set()
        self._looked_at: int | None = None
        # The step of the story a life was last seen going at and a way past found: it
        # looks ahead no more until the story is past it. A way is held to be one when
        # it is alive some steps past where the life went; one that only put the loss
        # off would be found again from the same moment, go after go back, for nothing.
        self._ahead_past: int | None = None
        # The step of the go by which a life seen going while nothing changed is counted
        # lost (T-1066): until then that is the game's pause over it, and no standstill.
        self._going_until: int | None = None
        self._going_said = False
        # Paid nothing for press_after steps, a go that can still go back holds the
        # button that has paid best for press_for steps (T-1011). What each button has
        # been paid is kept over the goes; 0 never presses on.
        self._press_after = press_after
        self._press_for = press_for
        # The best way played, to begin a go with (T-1014, T-1015).
        self._route_kept = route  # seen as self._route, but for a go of its own (T-1179)
        self._own = False  # this go is the brain's alone (T-1179)
        self._handover = 0  # steps of the way played before the brain took over (T-1183)
        self._route_left = 0  # moves of it still waiting to be played this go
        self._from_memory = 0  # steps this go has played from it (T-1015)
        # The go's own steps, those aimed, its score rises and those soon after an aimed
        # step (T-1199); the own step last aimed; the score rises the last step settled.
        self._own_played = self._aimed_steps = self._scored = self._scored_after_aimed = 0
        self._lined_steps = 0
        self._aimed_at: int | None = None
        self._last_scored = 0
        self._diagonals_from = HELD_AT  # the step it next asks about diagonals from (T-1211)
        self._fire_from = HELD_AT  # and about what its buttons fire (T-1213)
        self._idle_from: int | None = HELD_AT  # and which do nothing; None: not again (T-1231)
        self._fire_wait = FIRE_EVERY  # steps from one such asking to the next (T-1220)
        self._where_from = HELD_AT  # and about where the player is (T-1240)
        self._where_wait = WHERE_EVERY
        self._way_left = 0  # moves of a way a search found that are still to play (T-1018)
        self._remembered = 0  # steps of it this go began with
        self._paid: dict[str, float] = {}
        self._paid_steps: dict[str, int] = {}  # on how many steps each was paid (T-1048)
        self._unpaid = 0  # steps since anything was paid
        self._press_next = 0  # which of the paid buttons the next press holds, best first
        self._pressing = False  # the moves being played are a press
        self._pressed_stuck = False  # this standstill has had its press
        # A standstill (T-1018): the spot the watch had it at when it last left one, the
        # steps since, whether this go has counted any new ground, and whether this
        # standstill has had its search.
        # About one spot for stand_after steps with no life lost, a go that can still
        # go back looks for a way on (T-1018). 0 is never; the training service passes
        # STAND_AFTER.
        self._stand_after = stand_after
        # Before a search after a life lost, find from when on the loss was settled, and
        # go back to before that (T-1031).
        self._last_chance = last_chance
        self._dying: int | None = None  # steps this game takes over a lost life (T-1033)
        self._pause_said = False  # said once that the way ends that much earlier (T-1071)
        self._stood_at: tuple[int, int] | None = None
        self._stood_for = 0
        self._stood_from = 0  # the step of the story at which it came to that spot
        # Where it was at each look since then, with the story's step (T-1018).
        self._stood_spots: deque[tuple[int, tuple[int, int]]] = deque(maxlen=256)
        # The story's steps at which a thing that moves was in reach at a look (T-1086).
        self._movers_at: deque[int] = deque(maxlen=256)
        self._got_somewhere = False
        self._stood_sought = False
        self._stood_missed = 0  # such searches in a row that found nothing, go to go
        self._stood_gave_up = False
        self._held_reset = False  # a restart with a life lost is waiting for its search
        self._held_said = False
        self._pressed_on = 0
        self._press_said = False
        self._try_said = False
        self._restored = False
        self._unsticks = 0
        self._same_state = 0
        # Wake presses made with nothing seen changing in between (T-1169): the step
        # of the last, how many, and the step the screen has stood since.
        self._press_at: int | None = None
        self._dead_presses = 0
        self._dead_since = 0
        self._said_dead = False  # the game, asked at this standstill, said it is dead
        # Asks running at one standstill that the game answered, but not as in play
        # (T-1170), and the step that standstill began at.
        self._not_play = 0
        self._not_play_began: int | None = None
        self._last_buttons: frozenset[str] = frozenset()
        self._last_action: int | None = None
        self._last_state: State | None = None
        self._last_reward = 0.0
        self._bus = bus
        self._signals = EpisodeSignals(bus)
        self._signals.tell_falls_at_once(fell_at_once)  # kept with the guess (T-1202)
        self._signals.ask_first(ask_still)  # a sign of the game over is asked about (T-1165)
        self._buttons: dict[str, Button] = {}
        self._state: State | None = None
        self._steps = 0
        self._frames = 0
        self._reward = 0.0
        self._states: set[str] = set()
        self._ended_by: str | None = None
        self._fingerprint: list[str] = []
        self._setbacks = 0  # lives lost this go and the step of the first (T-934)
        self._first_setback_step: int | None = None
        self._actions_seen: set[int] = set()

    # ------------------------------------------------------------ queries

    @property
    def fingerprint(self) -> tuple[str, ...]:
        """The first state keys of this go, for spotting a game that ignores the AI."""
        return tuple(self._fingerprint)

    @property
    def actions_varied(self) -> bool:
        """True once the go has pressed more than one distinct action."""
        return len(self._actions_seen) > 1

    @property
    def restored(self) -> bool:
        """True when this go began by putting the game back to the checkpoint (T-961)."""
        return self._restored

    @property
    def stuck_from_start(self) -> bool:
        """True when the go ended "stuck" without the screen ever changing.

        Then the place the go starts from is what ignores the AI (a game-over or
        title screen), not something that happened during the go.
        """
        return self._ended_by == "stuck" and self._same_state >= self._steps

    @property
    def unstick_buttons(self) -> tuple[str, ...]:
        return self._unstick_buttons

    def set_start_listens(self, listens: bool) -> None:
        """Whether the game has been asked at the spot the goes start from and its
        buttons matter there (T-1100). Then a go in which nothing the AI sees has
        changed since its first step is not on a dead screen: the AI sees too little
        yet, and the go plays on."""
        self._start_listens = bool(listens)

    def set_unstick_buttons(self, buttons: tuple[str, ...]) -> None:
        """The button(s) to press when a screen stops changing (found by experiment)."""
        self._unstick_buttons = tuple(buttons)

    @property
    def running(self) -> bool:
        return self._state is not None and self._ended_by is None

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def reward(self) -> float:
        return self._reward

    @property
    def state(self) -> State | None:
        return self._state

    @property
    def signals(self) -> EpisodeSignals:
        return self._signals

    @property
    def frames_per_step(self) -> int:
        return self._frames_per_step

    @property
    def last_buttons(self) -> frozenset[str]:
        """What was pressed on the last step (for the UI to show)."""
        return self._last_buttons

    @property
    def last_action(self) -> int | None:
        """The action behind the last step; None for an unstick press."""
        return self._last_action

    @property
    def last_state(self) -> State | None:
        """The situation the last step's move was chosen in."""
        return self._last_state

    @property
    def last_reward(self) -> float:
        """The reward the last step collected."""
        return self._last_reward

    @property
    def last_reset(self) -> str:
        """What the detector blamed for the reset that ended the go, if one did (T-840)."""
        return self._signals.last_reset

    @property
    def last_reset_ids(self) -> tuple[str, ...]:
        """The values the reset that ended this go blamed (T-845)."""
        return self._signals.last_reset_ids

    @property
    def watch(self) -> ScreenWatch | None:
        return self._watch

    @property
    def practises(self) -> bool:
        """Whether this go is practice (T-1262), as long as it can be seen."""
        return self._practises

    def set_practice(self, practice: Practice | None, *, light: bool = False) -> None:
        """Who chooses the moves of the goes begun from now on (T-1263); None: the agent.
        ``light`` goes do on most steps only what practice needs (T-1265)."""
        if self.running:
            raise ConfigurationError("A go is running: practice is set between goes.")
        if not isinstance(light, bool):
            raise ConfigurationError("light must be True or False.")
        self._practice, self._light_goes = practice, light and practice is not None

    def set_watch(self, watch: ScreenWatch | None) -> None:
        """Look at the screen while playing (T-976); None stops looking."""
        self._watch = watch

    @property
    def moments(self) -> Moments | None:
        """The saved moments this go keeps, if it keeps any (T-1004)."""
        return self._moments

    @property
    def times_back(self) -> int:
        """How often this go was put back to one of its saved moments."""
        return self._times_back

    @property
    def dying_steps(self) -> int | None:
        """Steps this game takes over a lost life, from the last step that could
        change it to the step the count drops (T-1033): what the losses so far
        showed, kept from go to go. None until one showed it."""
        return self._dying

    @property
    def keeps_per_go(self) -> int:
        """Times a go may go back by the life count alone, with no watch of the screen
        (T-1099); 0 never."""
        return self._keeps_per_go

    @property
    def ways_sought(self) -> int:
        """Times this go went back to look for a way past a life lost (T-1007)."""
        return self._ways_sought

    @property
    def ways_found(self) -> int:
        """Times that found one."""
        return self._ways_found

    @property
    def ways_stood(self) -> int:
        """Of :attr:`ways_sought`, those made where it stood still with no life lost
        (T-1018)."""
        return self._ways_stood

    @property
    def ways_ahead(self) -> int:
        """Times this go went back to look for a way past a life it saw going, before
        it went (T-1052). Not among :attr:`ways_sought`: these take none of the go's
        searches after a life lost."""
        return self._ways_ahead

    @property
    def ways_ahead_found(self) -> int:
        """Times that found one."""
        return self._ways_ahead_found

    @property
    def parts_kept(self) -> int:
        """Searches of this go after a life lost that found no way and kept the change
        that got furthest, to play on from it (T-1060)."""
        return self._parts_kept

    @property
    def ahead_gave_up(self) -> bool:
        """Its searches for a life seen going kept finding nothing, so it looks ahead
        no more in this game (T-1052). After a life lost it still goes back."""
        return self._ahead_gave_up

    @property
    def looks_ahead(self) -> bool:
        """Whether this runner looks ahead when a thing of a kind that has cost a life
        comes near (T-1052). It does so only in a go that may search."""
        return self._looks_ahead

    @property
    def looked_ahead(self) -> int:
        """Times this go played ahead off the record what it was about to do, because
        a thing of a kind that has cost a life had come near (T-1052)."""
        return self._looked_ahead

    @property
    def stand_after(self) -> int:
        """Steps about one spot, with no life lost, before it looks for a way on
        (T-1018); 0 when it never does."""
        return self._stand_after

    @property
    def gave_up(self) -> bool:
        """Its searches kept finding nothing, so it does not go back (T-1009): for good
        where none ever found a way, for some goes where one has (T-1039)."""
        return self._gave_up

    @property
    def stood_gave_up(self) -> bool:
        """Its searches at a standstill kept finding nothing, so it makes no more of
        them (T-1018). After a life lost it still goes back."""
        return self._stood_gave_up

    @property
    def press_after(self) -> int:
        """Steps paid nothing before it presses on; 0 when it never does (T-1011)."""
        return self._press_after

    @property
    def pressed_on(self) -> int:
        """Times this go pressed on."""
        return self._pressed_on

    @property
    def route(self) -> Route | None:
        """The way this runner remembers from go to go, if it keeps one (T-1014)."""
        return self._route_kept

    @property
    def _route(self) -> Route | None:
        """The way as this go sees it: none in a go of the brain's own (T-1179), which
        plays nothing of it and tells it nothing."""
        return None if self._own else self._route_kept

    @property
    def own(self) -> bool:
        """Whether this go is the brain's alone: nothing remembered is played, nothing
        is gone back for and nothing pressed on for it (T-1179)."""
        return self._own

    @property
    def remembered(self) -> int:
        """Steps of the remembered way this go began with."""
        return self._remembered

    @property
    def own_steps(self) -> int:
        """Steps of this go that were not played from the way it remembers: what the
        go's length is counted in (T-1015)."""
        return self._steps - self._from_memory

    @property
    def steps_left(self) -> int:
        """Own steps this go has left on its timer (T-1046). Never less than nought: a
        way a search has just found is played out past the timer's end (T-1018)."""
        return max(0, self._max_steps - self.own_steps)

    @property
    def unpaid_steps_left(self) -> int | None:
        """Own steps this go may still be paid nothing before it ends for that
        (T-1044, T-1046); None for a go with no such count. Never less than nought."""
        if self._gain_within is None:
            return None
        return max(0, self._gain_within - (self.own_steps - self._paid_at))

    @property
    def paid_buttons(self) -> tuple[str, ...]:
        """The buttons that have been paid, over this runner's goes: the one paid on the
        most steps first, then the larger sum (T-1048). One large sum by accident (a jump
        on the spot that a score guess pays for) does not outrank the button that is paid
        step after step."""
        order = sorted(
            self._paid, key=lambda name: (-self._paid_steps[name], -self._paid[name], name)
        )
        return tuple(order)

    @property
    def ask_still(self) -> bool:
        """Whether a screen that stands still is asked about before the wake button is
        pressed or the go ends stuck (T-1164)."""
        return self._ask_still

    @property
    def played_on_still(self) -> int:
        """Standstills of this go the game said were play and no dead screen (T-1164)."""
        return self._played_on_still

    @property
    def unsticks(self) -> int:
        """Times Start was pressed because nothing was changing (a game-over screen)."""
        return self._unsticks

    # ------------------------------------------------------------ driving

    def _way_now(self) -> float:
        """The time going back is timed on (T-1084): the clock given, or real time."""
        return time.monotonic() if self._way_clock is None else self._way_clock()

    def begin(self, *, restore: bool = True, own: bool = False, handover: int = 0) -> State:
        """Start an episode: restore the checkpoint if there is one, read the first state.

        ``restore=False`` carries on from wherever the game is, even with a checkpoint
        (when the child is the one playing).

        ``own`` makes this go the brain's alone (T-1179): the way remembered is neither
        played nor told anything (it is as it was for the goes after), and nothing goes
        back after a loss, at a standstill or ahead of one, keeps a life by the count,
        or presses on. The brain chooses every move but a wake press. For this go only.

        ``handover`` (T-1183), with ``own``: the go first plays that many steps of the
        way remembered from this start (as many as it has, and none after a wake press
        that would be left half done), as a way is played, and the brain from there.
        The way is still told nothing.
        """
        if self.running:
            raise ConfigurationError("An episode is already running.")
        if not isinstance(own, bool):
            raise ConfigurationError("own must be true or false.")
        if isinstance(handover, bool) or not isinstance(handover, int) or handover < 0:
            raise ConfigurationError("handover must be a whole number, 0 or more.")
        if handover and not own:
            raise ConfigurationError("handover needs own: a go handed over is the AI's own.")
        self._own = own
        self._handover = 0
        self._steps = 0
        self._diagonals_from = self._fire_from = HELD_AT
        self._dead_met = self._rose_after_dead = self._no_play_since = False
        self._last_seen = None
        if self._dead_screens is not None:
            self._dead_screens.begin_go()
        self._idle_from = HELD_AT
        if self._idle is not None and self._idle.settled(self._pressed_by_moves()):
            # Only the idle ones are left to look in on: once a go, not always as far in.
            self._idle_from = HELD_AT << (self._idle.askings % IDLE_STEPS)
        self._fire_wait = FIRE_EVERY
        self._where_from = HELD_AT
        self._where_wait = WHERE_EVERY
        self._own_played = self._aimed_steps = self._scored = self._scored_after_aimed = 0
        self._lined_steps = 0
        self._taught_steps = self._shown_steps = 0
        if self._taught is not None:
            self._taught.begin_go()
        if self._way_out is not None:
            self._way_out.begin_go()
        self._practises, self._screen = self._practice is not None, None
        self._life_at, self._life_noes, self._play_asked = None, 0, 0
        self._light = self._light_goes  # (its first step is whole, whatever was read before)
        if self._practice is not None:
            self._practice.begin_go()
        self._aimed_at = None
        self._last_scored = 0
        self._frames = 0
        self._reward = 0.0
        self._paid_at = 0
        self._states.clear()
        self._ended_by = None
        self._same_state = 0
        self._press_at = None
        self._dead_presses = 0
        self._fingerprint = []
        self._setbacks = 0
        self._first_setback_step = None
        self._actions_seen = set()
        self._pending.clear()
        self._forced.clear()
        self._times_back = 0
        self._held_reset = False
        if self._gave_up and self._found_past:
            if self._rest:
                self._rest -= 1
            else:
                self._gave_up = False
                self._missed = 0
                log.info(
                    "The AI left going back alone for a while, after its searches kept "
                    "finding nothing. From this go on it goes back after a life lost again."
                )
        self._ways_left = 0 if self._gave_up or own else self._ways_per_go
        self._keeps_left = 0 if own else self._keeps_per_go
        self._keeps_missed = 0
        self._keeping = False
        self._stood_left = self._ways_per_go
        self._share_said = False
        looks = self._looks_ahead and not self._ahead_gave_up and not own
        self._ahead_left = self._ways_per_go if looks else 0
        self._ways_ahead = 0
        self._ways_ahead_found = 0
        self._parts_kept = 0
        self._looked_ahead = 0
        self._minded.clear()
        self._looked_at = None
        self._ahead_past = None
        self._going_until = None
        self._unpaid = 0
        self._press_next = 0
        self._pressing = False
        self._pressed_stuck = False
        self._stood_sought = False
        self._stood_at = None
        self._stood_for = 0
        self._stood_spots.clear()
        self._movers_at.clear()
        self._got_somewhere = False
        self._pressed_on = 0
        self._ways_sought = 0
        self._ways_found = 0
        self._ways_stood = 0
        self._fell_anyway = ()
        self._played_on = frozenset()
        self._from_start = False
        self._still_said = False
        self._still_began, self._still_next, self._still_asks = -1, 0, 0
        self._over_since, self._over_asked, self._over_noes = None, 0, 0
        self._back_since, self._been_off = None, False
        self._played_on_still = 0
        self._still_told = set()
        self._put_back_said = False
        if self._moments is not None:
            self._moments.forget()  # a new go is a new story
            self._first_step = self._moments.steps
        self._buttons = {b.name: b for b in self._connection.call(lambda a: a.buttons())}
        self._restored = restore and self._harness is not None and self._harness.has_checkpoint
        self._start_moves = frozenset()
        if self._restored:
            assert self._harness is not None
            self._harness.restore()
            self._note_start()
        self._encoder.refresh()
        self._watch_deaths(self._encoder.knowledge)
        if self._holding is not None:
            self._agent.space.tap(self._holding.tapped)  # what the game has said (T-1112)
        if self._idle is not None:
            self._agent.space.rest(self._idle.idle)  # and which do nothing in it (T-1231)
        score = self._encoder.knowledge.best(VariableKind.SCORE)
        self._signals.watch_scores(frozenset({score.id}) if score is not None else frozenset())
        self._seen = None
        self._shot = None  # a step that failed may have left its screen behind
        if self._wants_pictures:
            can = self._connection.call(lambda a: a.capabilities()).screen_capture
            if not can and self._pictures:
                log.warning(
                    "This emulator gives no picture of the screen, so a learner that "
                    "watches the screen has nothing to learn from here."
                )
            self._pictures = can
        self._unseen_lost = 0
        self._unseen_scored = 0
        self._unseen_pressed = frozenset()
        if self._watch is not None:
            self._watch.begin_go()
        # Observe before listening: putting the game back to the checkpoint looks like
        # a restart to the understanding engine, and that must not end the new episode.
        latest = self._observation.observe()
        snapshot = latest.snapshot if latest is not None else self._observation.latest
        if snapshot is None:
            raise ConfigurationError(
                "Can't see the game's memory, so there is nothing to learn from."
            )
        self._signals.start()
        # T-878; a go that looks for play as it goes starts off it (T-1145); the screen
        # has stood still for a good while, whatever scrolled before (T-1152)
        still = self._watch is not None and self._watch.still
        # and the game has shown, twice, that the AI's buttons fire shots (T-1226)
        fires = self._fires
        self._bus.publish(
            GoStarted(self._observation.frame, self._play_seeker is None, still, fires)
        )
        self._state = self._sighted(self._encoder.encode(snapshot), NO_MOVE, fresh=True)
        self._states.add(self._state.key)
        self._begin_route()
        if handover:
            self._hand_over(handover)
        return self._state

    def _hand_over(self, handover: int) -> None:
        """Queue the first ``handover`` steps of the kept way, where it belongs to this
        go's start (T-1183). They are played as a way is (counted as from memory, the
        learner not asked); the way itself is told nothing, as in any own go."""
        route = self._route_kept
        if route is None or not self._restored or self._harness is None:
            return
        if route.start != (self._harness.slot, self._harness.taken):
            return
        moves = route.moves[: route.whole_up_to(handover)]
        if any(move >= len(self._agent.space) for move in moves):
            return  # remembered with other controls
        self._forced.extend(moves)
        self._route_left = self._handover = len(moves)

    def _sighted(self, state: State, held: int, *, fresh: bool = False) -> State:
        """``state`` with what the screen shows now, for a learner that watches it
        (T-1055); ``state`` as it is for any other.

        The screen is the one that came with the step being settled, or is asked for
        (a go's start, the game put back, a step somebody else played). ``held`` is
        the move just made. ``fresh`` says nothing went before: the game was put
        somewhere, so the picture a step earlier is this one. An emulator that gives
        no screen leaves the state without a sight, which the learner counts.
        """
        if not self._pictures:
            return state
        frame, self._shot = self._shot, None
        if frame is None:
            try:
                frame = self._connection.call(lambda a: a.capture_frame())
            except EmulatorError:
                self._picture = None  # the next picture has none a step before it
                return state
        now = shrink(frame)
        before = now if fresh or self._picture is None else self._picture
        self._picture = now
        return state.seeing(Sight(now, before, held))

    def _loss_stands(self) -> None:
        """A life went and the go did not get it back. What the go remembers of itself
        ends ``LEAD`` steps before it (T-1014), and so does the way it began with, if
        the life went that close behind the way's end (T-1015): a way that ends within
        a few steps of a loss the AI finds no way past would bring every go to the
        same end. The next go arrives earlier, with room to do something else.

        Where a loss stood at about the same place in earlier goes, that room was not
        enough: the route says how much further back to end both (T-1029).

        "Before it" is before the step the loss was settled at, as far as the game has
        shown how long it takes over a lost life (T-1071): a game that takes 54 steps
        over one counts it long after the mistake, and thirty steps before the count
        is then in the middle of the dying. What was remembered ended there, and the
        next go had lost a life before it made a move of its own; and a way that
        ended after the mistake and more than thirty steps before the count was left
        as it was, go after go."""
        route = self._route
        if route is None:
            return
        had = len(route.moves)
        lead = route.loss_stands(LEAD)
        if lead > LEAD:
            log.info(
                "A life went at step %d with no way past, about where one went for good "
                "in an earlier go: the AI ends what it remembers of this go %d steps "
                "before the place instead of %d, to come at it from further back.",
                self._steps,
                lead,
                LEAD,
            )
        pause = self._settled_before()
        if pause and not self._pause_said:
            self._pause_said = True
            log.info(
                "This game takes about %d steps over a lost life, and nothing pressed in "
                "that time changes it. So where a life goes for good, what the AI remembers "
                "ends that much earlier as well: before the mistake, not only before the "
                "step the life was counted at.",
                pause,
            )
        lead += pause
        if route.failed(lead):
            log.info(
                "A life went at step %d, close behind the end of the way the AI remembers, "
                "and it found no way past: it now remembers %d steps of that way instead "
                "of %d, to arrive there earlier.",
                self._steps,
                len(route.moves),
                had,
            )
        route.lost(lead)

    def _settled_before(self) -> int:
        """Steps before a life is counted that its loss was settled at, as far as the
        game has shown (T-1071, :attr:`dying_steps`); 0 where it has not."""
        return self._dying or 0

    def _rows_gone(self) -> None:
        """Reward rows have gone since this was last asked (the AI dropped the guess
        one went by, a person removed one): what they paid is taken out of the way the
        AI remembers and of this go's own account (T-1027), so that the way is not
        held to be worth points nothing pays any more."""
        rows = self._signals.take_gone()
        route = self._route
        if not rows or route is None:
            return
        had, worth = len(route.moves), route.paid
        found = route.gone(rows)
        if not found:
            return
        names = ", ".join(sorted(self._signals.name_of(row) for row in found))
        left = len(route.moves)
        if not left:
            log.info(
                "Gone from the rewards: %s. Nothing else had paid for the way the AI "
                "remembers (%.1f points), so it forgets that way, and its next go begins "
                "without one.",
                names,
                worth,
            )
        elif left < had:
            log.info(
                "Gone from the rewards: %s. What that paid is taken out of the way the AI "
                "remembers: it is worth %.1f points now, not %.1f, and the AI remembers "
                "%d step%s of it instead of %d, up to where it is paid the most.",
                names,
                route.paid,
                worth,
                left,
                "" if left == 1 else "s",
                had,
            )
        else:
            log.info(
                "Gone from the rewards: %s. What that paid is taken out of the way the AI "
                "remembers: it is worth %.1f points now, not %.1f.",
                names,
                route.paid,
                worth,
            )

    def _begin_route(self) -> None:
        """Queue the way remembered from this go's start, if there is one (T-1014).

        Only a go put back to the checkpoint starts where the way starts, and a way is
        remembered where the AI can go back: by its look at the screen, or by the life
        count alone where it has none (T-1103; such a go went back since T-1099 and
        began from nothing every time). Any other go plays and remembers nothing. The
        moves are played through the ordinary step, like a way found by going back,
        without asking the learner.
        """
        self._route_left = self._remembered = self._from_memory = 0
        self._way_left = 0
        route = self._route
        if route is None:
            return
        self._rows_gone()  # a row that went between goes: before the way is played
        start = None
        can_go_back = self._watch is not None or self._keeps_per_go > 0
        if self._restored and can_go_back and self._harness is not None:
            start = (self._harness.slot, self._harness.taken)
        had = len(route.moves)
        moves = route.begin(start)
        if had and start is not None and not moves:
            log.info(
                "The spot the goes start from has changed, so the way the AI remembered "
                "from the old one (%d step%s) is forgotten.",
                had,
                "" if had == 1 else "s",
            )
        size = len(self._agent.space)
        if any(move >= size for move in moves):
            route.forget()  # remembered with other controls
            moves = route.begin(start)
        self._forced.extend(moves)
        self._route_left = self._remembered = len(moves)
        if moves:
            log.debug("The go begins with the %d steps the AI remembers.", len(moves))

    def step(self) -> bool:
        """One act-advance-learn step. Returns False once the episode is over."""
        if self._state is None:
            raise ConfigurationError("Call begin() before step().")
        if self._ended_by is not None:
            return False
        if not self._played_on_after_life():
            return False
        if self._light and self._may_be_light():
            return self._light_step()
        self._follow_deaths()
        state = self._state
        from_route = False  # this step's move is one of the way it remembers
        self._woke = False  # this step is a wake press (T-1123)
        # On a screen where nothing changes (game over, a menu) the learner's menu has
        # no way out. Press the wake button the service found, if it has one; with
        # none known the go ends "stuck" and the service goes looking for it (T-844).
        stuck = self._unstick_after is not None and self._same_state >= self._unstick_after
        if stuck and self._start_listens and self._same_state >= self._steps:
            stuck = False  # nothing seen has changed yet, at a start that listens (T-1100)
        if stuck and not self._forced and self._life_going(self._same_state):
            # The game's pause over a life already lost (T-1066): no dead screen and no
            # standstill. The go carries on, and the search follows the loss.
            stuck = False
        if self._ended_by is not None:
            return False
        if stuck and (self._forced or self._press_on(stuck=True)):
            # A list of moves is played to its end: the way it remembers may have stood
            # about before it got on (T-1014). Otherwise nothing changing is getting
            # nowhere too: press on first, once.
            stuck = False
        if stuck and self._stands_still(stuck=True):
            # Nothing changing is a standstill whatever the count of steps says, and
            # the go is about to end or to press a wake button, which ends the story
            # the saved moments belong to: look for the way on first (T-1018).
            if not self._seek(stood=True):
                return False
            stuck = not self._forced
        if stuck and not self._dead_screen():
            # The game was asked (T-1164): it plays on where the AI sees nothing
            # change, and a wake press would only take the controls away.
            if self._ended_by is not None:
                return False
            stuck = False
        if stuck:
            # A dead screen: a life count set anew after it tells the game over (T-1165).
            self._signals.dead_screen()
            names = frozenset(n for n in self._unstick_buttons if n in self._buttons)
            if not names:
                self._ended_by = "stuck"
                self._signals.stop()
                return False
            if self._said_dead and self._pressed_in_vain() >= DEAD_PRESSES:
                self._dead_end(names)
                return False
            screens = self._dead_screens
            if self._said_dead and screens is not None:
                shown = self._shown()
                if not (self._dead_met and screens.has_met(shown)):
                    if screens.ends_a_go(shown):
                        self._game_over_screen()
                        return False
                    screens.meets(shown)
                    self._meets_dead_screen(dead_met=True)
            action = None
            self._practise(chooses=False)
            self._count_press()
            self._unsticks += 1
            self._same_state = 0
            self._woke = True  # the story keeps it, to be played again (T-1123)
            self._forced.clear()
            self._route_left = 0
            self._pressing = False
        else:
            if self._rose_after_dead and not self._ask_played_on():
                return False
            if not self._keep_moment():
                return False
            if not self._light and not self._ask_buttons():
                return False
            if looks_for_play_at(self._steps) and not self._look_for_play():
                return False
            if not self._over_asked_again() or self._back_before_play():
                return False
            back = self._times_back
            if not self._look_ahead():
                return False
            if self._times_back != back:
                assert self._state is not None
                state = self._state  # the game was put back: this step is from there
            # Not while a life seen going is waited for: the game's pause over it is
            # no standstill (T-1066).
            if self._stands_still() and not self._awaited and not self._seek(stood=True):
                return False
            if not self._look_for_way_out():
                return False
            self._press_on()
            if self._forced:
                action = self._forced.popleft()  # a way worked out for it (T-1004)
                self._practise(chooses=False)
                if self._taught is not None:
                    self._taught.let_go()
                if self._way_left:
                    self._way_left -= 1
                    if self._keeping and not self._way_left:
                        # Moves picked by chance may have stood about (T-1099): that
                        # was the search's doing, and is no dead screen of the game's.
                        self._keeping = False
                        self._same_state = 0
                if self._route_left:
                    self._route_left -= 1
                    self._from_memory += 1
                    from_route = True
            elif (practised := self._practise(chooses=True)) is not None:
                action = practised
            else:
                if not self._have_lesson(state):
                    return False
                taught = self._taught.move if self._taught is not None else None
                if taught is None:
                    with app_work.timed("step: choose"):
                        action = self._agent.choose(state)
                else:
                    action = taught
                    if self._taught is not None and self._taught.shown:
                        self._shown_steps += 1
                    else:
                        self._taught_steps += 1
            if action == WAKE:
                # A wake press the way remembers (T-1123): the buttons that get a
                # screen going now, as a wake press is, and nobody's lesson.
                names = frozenset(n for n in self._unstick_buttons if n in self._buttons)
                action = None
                self._count_press()
                self._unsticks += 1
                self._same_state = 0
                self._woke = True
                self._signals.dead_screen()  # it was one when the way was made (T-1165)
            else:
                # A button the game wants pressed again and again is let go on every
                # other step of a move held on (T-1110).
                names = self._agent.space.pressed(action, self._last_buttons)
        held = [self._buttons[n] for n in names]
        self._last_buttons = frozenset(names)
        self._last_action = action
        try:
            # One request per step (T-824): the buttons, the frames and the
            # memory snapshot after them travel together.
            self._observation.record_input(names, "ai")
            self._bus.publish(ButtonsHeld(self._observation.frame, frozenset(names), "ai"))
            frames = self._frames_per_step
            reads = self._observation.snapshot_reads()
            pressed = frozenset(held)
            look = (
                self._watch is not None and self._steps % self._look_every == 0 and not self._light
            )
            self._unseen_pressed |= self._last_buttons
            shot = look or self._pictures or self._practises
            with app_work.timed("step: emulator"):
                result = self._connection.call(
                    lambda a: a.step(frames, pressed=pressed, reads=reads, screenshot=shot)
                )
            self._seen = result.frame if look else None
            self._shot = result.frame if self._pictures else None
            self._screen = result.frame if self._practises else None
            # The snapshot's readers (change tracker, discovery, rewards) run inside.
            with app_work.timed("step: observe"):
                self._observation.advance(frames, snapshot=result.reads if reads else None)
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        return self._after_step(state, action, from_route)

    def _ask_buttons(self) -> bool:
        """What is still to be asked of the game about its buttons, when it is due. Not in
        a light go of practice (T-1265). False if the go is over."""
        if self._idle_from is not None and self._steps >= self._idle_from and not self._ask_idle():
            return False
        # After that one, which says of which buttons this is worth asking (T-1236).
        if self._steps == HELD_AT and not self._ask_held():
            return False
        if self._steps >= self._diagonals_from and not self._ask_diagonals():
            return False
        if self._steps >= self._fire_from and not self._ask_fire():
            return False
        return self._steps < self._where_from or self._ask_where()

    def _may_be_light(self) -> bool:
        """Whether the next step can be a light one (T-1265): the network's own, with a
        score to pay it, and none that anything else waits for."""
        return (
            self._practises
            and self._practice is not None
            and self._practice.score is not None
            and self._steps % WHOLE_EVERY != 0
            and self.own_steps + 1 < self._max_steps
            and not self._forced
            and not self._settling
        )

    def _light_step(self) -> bool:
        """A step of practice that reads the score and the lives alone (T-1265). Where a
        count of lives has changed, or the score has gone back, everything is looked at
        after all, so what happened is known on the step it happened."""
        action = self._practise(chooses=True)
        practice, state = self._practice, self._state
        score = practice.score if practice is not None else None
        if action is None or practice is None or score is None or state is None:
            return self.step()  # it can't see any more: the go is played on without it
        self._woke = False
        knowledge, frames = self._encoder.knowledge, self._frames_per_step
        lives = [knowledge.get(i) for i in sorted(self._signals.watched or ()) if i in knowledge]
        read = (score, *lives)
        names = self._agent.space.pressed(action, self._last_buttons)
        pressed = frozenset(self._buttons[n] for n in names)
        reads = tuple((v.region, v.offset, v.width) for v in read)
        self._last_buttons, self._last_action = frozenset(names), action
        self._unseen_pressed |= self._last_buttons
        before = self._observation.latest if self._values is None else None
        try:
            self._observation.record_input(names, "ai")
            self._bus.publish(ButtonsHeld(self._observation.frame, frozenset(names), "ai"))
            with app_work.timed("step: emulator"):
                result = self._connection.call(
                    lambda a: a.step(frames, pressed=pressed, reads=reads, screenshot=True)
                )
            self._screen = result.frame
            now = {v.id: decode(raw, v.encoding) for v, raw in zip(read, result.reads, strict=True)}
            was = self._values
            if was is None:
                was = {v.id: v.decode(before) for v in read} if before is not None else {}
            self._values = now
            happened = now.keys() != was.keys() or now[score.id] < was[score.id]
            if happened or any(now[v.id] != was[v.id] for v in lives):
                self._observation.advance(frames)
                return self._after_step(state, action, False)
            self._observation.skip(frames)
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        if self._moments is not None:
            self._moments.did(None)  # nothing goes back over a light step
        self._frames += frames
        self._played_frames += frames
        self._steps += 1
        self._same_state += 1  # until a whole step says otherwise
        self._unpaid += 1
        self._stood_for += 1
        self._actions_seen.add(action)
        practice.settled(now[score.id], lost=False)
        self._paid_since_life(practice)
        if self._way_out is not None:
            self._way_out.saw(self.own_steps, now[score.id])
        return True

    def _after_step(self, state: State, action: int | None, from_route: bool) -> bool:
        """What came of a step whose memory has just been looked at: the rest of it."""
        if self._signals.waiting and not self._ask_over():
            return False
        if self._moments is not None:
            self._moments.did(action)  # an unstick press is a hole: it forgets them
        lost_before = self._setbacks
        settled = self._settle(state, action, self._frames_per_step, "ai")
        if self._practises and self._practice is not None:
            memory, score = self._observation.latest, self._practice.score
            self._practice.settled(
                score.decode(memory) if score is not None and memory is not None else None,
                lost=self._setbacks > lost_before,
                settling=self._settling,
            )
            self._values = None  # what a light step after this one compares with
            if self._setbacks > lost_before:
                self._life_at, self._life_noes = self._steps, 0
            self._paid_since_life(self._practice)
            if settled and self._practice.new_game:
                log.info(
                    "The score fell back to what it was when the go began: another game has "
                    "begun, so the go of practice ends here."
                )
                settled = self._game_is_over()
        if not from_route:
            self._count_aim(state)
        if self._setbacks > lost_before and not settled:
            self._doubt_way(from_route)
            self._loss_stands()  # the go ends with the loss: its story ends before it
        if not settled:
            return False
        rose = self._signals.take_rises()
        fell = self._signals.take_falls()
        if not self._ask_control(self._signals.take_guess_falls()):
            return False
        if self._setbacks > lost_before:  # (what rose as the life went is not asked about)
            self._going_until = None  # the life that was seen going has gone
            # The way remembered being played, if it was (T-1120): it goes on past a
            # life that nothing it could have done differently keeps.
            playing = (tuple(self._forced), self._route_left) if self._route_left else None
            self._forced.clear()  # whatever way was being played did not get past
            self._route_left = 0
            self._pressing = False  # a press that cost a life is not one that got nothing
            waiting, self._held_reset = self._held_reset, False
            back = self._times_back
            if not self._ask_falls(fell):
                return False
            # A go handed over part of the way along (T-1187): the brain takes over at
            # the step drawn, not at a life the way loses on its way there; the way it
            # remembers passed that life too. On Boss's PC every Balloon Fight go handed
            # over past step 801 was the brain's from the life lost there.
            handing = bool(self._handover) and playing is not None
            if not self._fell_anyway and not handing:
                # Asked first (T-1121): a life that went whatever was played is no
                # reason to doubt the way that was being played when it went.
                self._doubt_way(from_route)
            if handing:
                self._play_on(playing)
            elif self._fell_anyway:
                # The game said nothing played changes it (T-1119): there is no way
                # past to look for, and the way remembered is not to blame.
                log.info(
                    "%s fell whatever was played, so the AI looks for no way past it and "
                    "keeps the way it remembers.",
                    " and ".join(self._fell_anyway),
                )
                self._play_on(playing)
            else:
                if not self._seek():
                    return False
                if self._times_back == back and self._unkept_from_start():
                    # Nothing tried from the go's first step kept it, and a life went
                    # for good about here before (T-1120): there is nowhere further
                    # back to come from, and the way remembered is not to blame. It is
                    # kept, and played on past the place.
                    log.info(
                        "No move tried from the start of the go kept the life lost at step "
                        "%d, and one went for good about here before: there is nowhere "
                        "further back to come at it from, so the AI keeps the way it "
                        "remembers and goes on remembering this go.",
                        self._steps,
                    )
                    assert self._route is not None
                    self._route.passed()
                    self._play_on(playing)
                elif self._times_back == back and self._nothing_further_back():
                    # The go before came at the place from its first step, and a life
                    # went for good about here all the same (T-1127): cutting back
                    # again would leave nothing remembered of this go either.
                    log.info(
                        "A life went at step %d and no way past was found, about where one "
                        "went for good in an earlier go that the AI came at from the go's "
                        "first step: there is nowhere further back to come at it from, so the AI "
                        "keeps the way it remembers and goes on remembering this go.",
                        self._steps,
                    )
                    assert self._route is not None
                    self._route.passed()
                    self._play_on(playing)
                elif self._times_back == back:
                    self._loss_stands()  # the story ends before it (T-1014)
            if waiting and self._times_back == back:
                self._ended_by = self._restart  # no way past: the restart stands (T-1013)
                self._signals.stop()
                return False
            if waiting:
                log.log(
                    logging.DEBUG if self._held_said else logging.INFO,
                    "The game put the player back to the start when that life went, which "
                    "used to end the go. The AI has gone back to before it and carries on.",
                )
                self._held_said = True
        elif not self._ask_rises(rose):
            return False
        return True

    def _dead_screen(self) -> bool:
        """Nothing the AI sees has changed for long enough to press the wake button or
        end the go stuck: is the screen dead (T-1164)? True where nobody asks, as
        before. False where the game says it plays on, and also where the link dropped
        while it was asked (the go has ended "disconnected" then).

        The AI sees what it believes in, and early on that is little: the game can
        play on while nothing it sees changes. On Boss's PC the wake button, Start,
        was pressed in the middle of play, where it pauses, and through the seconds a
        game takes over a lost life; goes of games with no wake button ended stuck
        in a race still on, or in the pause after a death. So the game is asked
        (:func:`still_screen`). Where its buttons change something and there is no
        wake press to make, the go plays on; where there is one it is tried off the
        record, and played only if the game still listens after it. Where its buttons
        change nothing, the game is let run with nothing held: if they work again by
        themselves the go waits for that, and only a screen that stays deaf is dead.
        (A go with no wake button in which nothing has changed since its first step
        ends stuck as before: T-1100 asks about the start.)

        A standstill is asked about once, and again each further ``unstick_after``
        steps it lasts (not before the buttons are due back, where the game said when):
        the tried press is given longer each time (``STILL_WAITS``) so that a press
        that takes a while is told from a pause, and past the last wait it is not
        tried again.
        """
        self._said_dead = False
        if not self._ask_still or self._unstick_after is None:
            return True
        press = tuple(sorted(n for n in self._unstick_buttons if n in self._buttons))
        if not press and self._same_state >= self._steps:
            # Nothing has changed since the go's first step and there is nothing to
            # press: the go ends stuck, and whether the start listens is asked from
            # the start itself, where it also settles what the goes after do (T-1100).
            return True
        began = self._steps - self._same_state
        if began != self._still_began:
            self._still_began, self._still_next, self._still_asks = began, 0, 0
        if self._same_state < self._still_next:
            return False  # asked a little while ago, and it plays on
        space = self._agent.space
        tried = press if self._still_asks < len(STILL_WAITS) else ()
        wait = STILL_WAITS[min(self._still_asks, len(STILL_WAITS) - 1)]
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                still = still_screen(
                    self._connection,
                    buttons=control_buttons(space),
                    press=tried,
                    frames_per_step=self._frames_per_step,
                    wait=wait,
                )
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        in_play = (
            still.listens
            and bool(tried)
            and not still.pauses
            and same_answer(still.moves, self._start_moves)
        )
        self._said_dead = False
        if still.dead:
            self._meets_dead_screen(said_dead=True)
        if still.dead or (still.listens and tried and not still.pauses and not in_play):
            self._signals.over_after_all(
                "does not listen to its buttons"
                if still.dead
                else "answers its buttons, but not as it does where the go began"
            )
            # A dead screen, or a press the game goes on listening after, where its
            # buttons do not move what they move at the go's start (a menu the press
            # gets going): as before.
            self._tell_still(
                "pressed" if still.listens else "dead",
                logging.DEBUG,
                "Nothing the AI sees has changed for %d steps. Asked, the game %s: %s.",
                self._same_state,
                "still listens, and still does after the wake press"
                if still.listens
                else f"does not listen to its buttons, nor {STILL_WAITS[-1]} frames on, left alone",
                "the press is played" if press else "the go ends stuck",
            )
            return True
        if self._still_next == 0:
            self._played_on_still += 1
        self._still_next = self._same_state + self._unstick_after
        used_to = (
            f"which used to mean a dead screen and a press of {' and '.join(press)}"
            if press
            else "which used to end the go as stuck"
        )
        if still.comes_back:
            assert still.back is not None
            # Not asked again before the buttons are due back.
            due = -(-still.back // self._frames_per_step)
            self._still_next = self._same_state + max(self._unstick_after, due)
            self._tell_still(
                "back",
                logging.INFO,
                "Nothing the AI sees has changed for %d steps, %s. The AI asked the game "
                "first: its buttons do nothing here now, and left alone they work again "
                "within %d frames (the game is taking its time, as over a lost life). So "
                "%s and the go plays on.",
                self._same_state,
                used_to,
                still.back,
                "nothing is pressed" if press else "the go is not stuck",
            )
            return False
        if in_play:
            # The buttons move here what they move where the go began (T-1166): the
            # game is in play, and a wake press is none of its business, whatever
            # it would do (lay a bomb, open a menu, nothing).
            shared = len(still.moves & self._start_moves)
            self._tell_still(
                "in play",
                logging.INFO,
                "Nothing the AI sees has changed for %d steps, %s. The AI asked the game "
                "first: its buttons change %d values here, %d of them among the %d they "
                "change where the go began. The game answers as it does in play, so "
                "nothing is pressed and the go plays on.",
                self._same_state,
                used_to,
                len(still.moves),
                shared,
                len(self._start_moves),
            )
            return False
        self._still_asks += 1
        if press and still.pauses:
            self._tell_still(
                "pauses",
                logging.INFO,
                "Nothing the AI sees has changed for %d steps, %s. The AI asked the game "
                "first: its buttons still change things here, and after that press they no "
                "longer do (it takes the controls away, as a pause does). So nothing is "
                "pressed and the go plays on.",
                self._same_state,
                used_to,
            )
        elif press:
            self._tell_still(
                "waited",
                logging.INFO,
                "Nothing the AI sees has changed for %d steps, and pressing %s took the "
                "controls away for as long as the AI has waited for them (%d frames, more "
                "each time it asks). It is not pressed again while this lasts: the game "
                "still listens to its buttons, and the go plays on.",
                self._same_state,
                " and ".join(press),
                STILL_WAITS[-1],
            )
        else:
            if self._not_played(still):
                return False  # the go has ended
            self._tell_still(
                "plays",
                logging.INFO,
                "Nothing the AI sees has changed for %d steps, %s. The AI asked the game "
                "first: its buttons still change things here, so the go is not stuck and "
                "plays on.",
                self._same_state,
                used_to,
            )
        return False

    def _not_played(self, still: Still) -> bool:
        """The game listens at a standstill and there is no wake press to make: is it
        being played (T-1170)? What its buttons change is held against what they
        change where the go began (:func:`as_at_start`; the start is noted now if it
        was not). ``NOT_PLAY_ASKS`` answers "no" running, at one standstill, end the
        go "stuck" with what it remembers ended before the standstill, as a dead
        screen does (T-1169): True then. On Boss's PC goes sat out 700 steps on a
        title screen whose cursor the buttons move."""
        began = self._steps - self._same_state
        if began != self._not_play_began:
            self._not_play_began, self._not_play = began, 0
        start = self._start_noted_late()  # nothing where the link dropped: the go has ended
        if not start or as_at_start(start, still.moves):
            self._not_play = 0
            return False
        if self._signals.over_after_all(
            "answers its buttons, but not as it does where the go began"
        ):
            return False  # the game is over: the go ends as this step is settled
        self._not_play += 1
        if self._not_play < NOT_PLAY_ASKS:
            return False
        lead = self._same_state + LEAD + self._settled_before()
        cut = False
        if self._route is not None:
            had = len(self._route.moves)
            cut = self._route.dead_end(lead)
        log.info(
            "Nothing the AI sees has changed since step %d, and asked %d times the game "
            "answers, but not as it does in play: its buttons change %d values here, %d "
            "of the %d they change where the go began. This is a screen that is not "
            "play (a title or a menu after the game is over). The go ends here, and "
            "what the AI remembers of it ends %d steps before that screen%s, so that "
            "the next go plays on from where the game was still played.",
            began,
            self._not_play,
            len(still.moves),
            len(still.moves & start),
            len(start),
            lead - self._same_state,
            f" (the way it began with: {len(self._route.moves)} steps of it instead of {had})"
            if cut and self._route is not None
            else "",
        )
        self._ended_by = "stuck"
        self._signals.stop()
        return True

    def _over_asked_again(self) -> bool:
        """With a sign of the game being over put off, ask the game now and then whether
        it is still played (T-1175). False if the link dropped.

        T-1171 believes the sign at a standstill that is dead or is not play. On Boss's
        PC a title's cycle moved what the AI sees every 64 steps and a demo more often
        still: in 600 steps after the last life the game was asked once, or never. So
        every ``OVER_ASK_EVERY`` steps the buttons are asked what they move here, off
        the record, and that is held against what they move where the go began.
        ``OVER_NOES`` answers running that are not as at the start: the game is over
        after all, and the go ends as this step is settled. An answer as at the start
        begins the count again. ``OVER_ASKS_MOST`` questions at most in a go.
        """
        if not self._signals.put_off:
            self._over_since, self._over_noes = None, 0
            return True
        if self._over_since is None:
            self._over_since = self._steps
        if self._over_asked >= OVER_ASKS_MOST:
            return True
        if (self._steps - self._over_since) % OVER_ASK_EVERY or self._steps == self._over_since:
            return True
        start = self._start_noted_late()
        if self._ended_by is not None:
            return False
        if not start:
            return True  # nothing to hold the answer against
        moves = self._moves_now()
        if moves is None:
            return False
        self._over_asked += 1
        if as_at_start(start, moves):
            self._over_noes = 0
            return True
        self._over_noes += 1
        if self._over_noes >= OVER_NOES:
            self._signals.over_after_all(
                "answers its buttons, but not as it does where the go began"
                if moves
                else "does not listen to its buttons"
            )
        return True

    def _played_on_after_life(self) -> bool:
        """In a go of practice, ask some time after a life was lost whether the game is
        still played (T-1266): the question of :meth:`_over_asked_again`, asked whatever
        the life count says. An answer as at the go's start ends the asking until the
        next life lost; ``OVER_NOES`` that are not end the go. False if it has ended.
        Where it has failed to know play for what it is, nothing is asked (T-1275)."""
        if self._life_at is None:
            return self._try_out_the_question()
        if not all(self._told_in_play()):
            return True
        if self._steps - self._life_at < OVER_ASK_EVERY * (self._life_noes + 1):
            return True
        start = self._start_noted_late()
        if self._ended_by is not None:
            return False
        if not start:
            self._life_at = None  # nothing to hold the answer against
            return True
        moves = self._moves_now()
        if moves is None:
            return False
        if as_at_start(start, moves):
            self._life_at = None
            return True
        self._life_noes += 1
        if self._life_noes < OVER_NOES:
            return True
        log.info(
            "Since the life lost %d steps ago the buttons no longer do what they do where "
            "the go began: the game is over, so the go of practice ends here.",
            self._steps - self._life_at,
        )
        return self._game_is_over()

    def _moves_now(self) -> frozenset[tuple[str, int]] | None:
        """What the buttons change where the game is, asked off the record. None if the
        link dropped, which ends the go."""
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                return moves_here(self._connection, control_buttons(self._agent.space))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return None

    def _told_in_play(self) -> list[bool]:
        """Whether the game answered as at the start each time it was asked in the middle
        of play, for the checkpoint the goes start from now (T-1275)."""
        spot = None if self._harness is None else (self._harness.slot, self._harness.taken)
        if self._play_told[0] != spot:
            self._play_told = (spot, [])
        return self._play_told[1]

    def _try_out_the_question(self) -> bool:
        """Ask in the middle of play what is asked after a life lost (T-1275), to see that
        it knows play: right after a score that rose before any life of the go was lost,
        ``PLAY_ASKS`` times for each checkpoint, at least ``OVER_ASK_EVERY`` steps from
        the go's start and from each other. On Boss's Smash T.V. what the buttons change
        depends on what is on the screen: it is never as at the start, and 309 goes of 324
        were ended with lives left. False if the go has ended."""
        if self._practice is None or not self._practises or not self._practice.rose:
            return True
        if self._setbacks or self._steps - self._play_asked < OVER_ASK_EVERY:
            return True
        told = self._told_in_play()
        if len(told) >= PLAY_ASKS or not all(told):
            return True
        start = self._start_noted_late()
        if self._ended_by is not None:
            return False
        if not start:
            return True
        moves = self._moves_now()
        if moves is None:
            return False
        self._play_asked = self._steps
        told.append(as_at_start(start, moves))
        if not told[-1]:
            log.info(
                "Points were coming in, and what the buttons changed was not as where the go "
                "began: %d of the %d values. So that tells nothing about whether a game is "
                "over here, and no go of practice is ended by it.",
                len(moves & start),
                len(start),
            )
        return True

    def _paid_since_life(self, practice: Practice) -> None:
        """A score that rises some time after a life was lost says the game is still
        played, whatever its buttons answer (T-1272): on Boss's Smash T.V. what they
        change depends on what is on the screen, and goes ended with three lives left.
        A rise sooner may be a shot that was on its way when the last life went."""
        if (
            practice.rose
            and self._life_at is not None
            and self._steps - self._life_at >= OVER_ASK_EVERY
        ):
            self._life_at = None

    def _game_is_over(self) -> bool:
        """End the go with the game. Always False: there is no more of it."""
        self._ended_by = "game_over"
        self._signals.stop()
        return False

    def _start_noted_late(self) -> frozenset[tuple[str, int]]:
        """What the buttons change where the go began, noted now if it was not at the
        go's beginning (T-1170: a go with no wake button notes nothing there, T-1166).
        The present is saved, the checkpoint loaded, the buttons asked and the present
        put back; once for each checkpoint. Nothing for a go that was not begun from
        the checkpoint. A link that drops ends the go "disconnected"."""
        if self._start_moves or self._harness is None or not self._restored:
            return self._start_moves
        spot = (self._harness.slot, self._harness.taken)
        if self._start_noted is not None and self._start_noted[0] == spot:
            self._start_moves = self._start_noted[1]
            return self._start_moves
        slot = self._harness.slot
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                self._connection.call(lambda a: a.load_state(slot))
                moves = moves_here(self._connection, control_buttons(self._agent.space))
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return frozenset()
        self._start_moves = moves
        self._start_noted = (spot, moves)
        return moves

    def _play_went_on(self) -> None:
        """After the dead screen this go met, play went on (T-1238)."""
        self._dead_met = self._rose_after_dead = False
        assert self._dead_screens is not None
        self._dead_screens.told(over=False)

    def _shown(self) -> Frame | None:
        """The picture a dead screen is known by (T-1254): the last one looked at in
        play, since what the emulator shows now may be left from the question asked of
        the game. Asked for where the go takes no looks; None where there is no screen."""
        if self._last_seen is None:
            try:
                return self._connection.call(lambda a: a.capture_frame())
            except EmulatorError:
                return None  # a link that is gone is found out by the next step
        return self._last_seen

    def _ask_given_up(self) -> None:
        """The go is given up for nothing gained, and it has met a dead screen since it
        was last played: is the game being played here (T-1254)? On Boss's PC a menu
        whose buttons work came after the game over screen, so the go never stood stuck
        there and the app was never told that it was the end. Told by what the buttons
        move, as at the go's start (:func:`as_at_start`); where that is not known the
        go tells nothing."""
        start = self._start_noted_late()
        if not start or self._ended_by == "disconnected":
            return
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                here = moves_here(self._connection, control_buttons(self._agent.space))
        except EmulatorError:
            self._ended_by = "disconnected"
            return
        if as_at_start(start, here):
            self._play_went_on()
        else:
            self._no_play_since = True

    def _ask_played_on(self) -> bool:
        """A score rose after the dead screen this go met: is the game being played
        (T-1241)? False if the link dropped.

        A game may write a score there that is no play: on Boss's PC the high score, over
        the game over screen itself. Play went on where the buttons move what they move
        where the go began (:func:`same_answer`), and where that is not known.
        """
        self._rose_after_dead = False
        start = self._start_noted_late()
        if self._ended_by is not None:
            return False
        if start:
            try:
                fast = self._flat_out() if self._flat_out is not None else nullcontext()
                with fast, app_work.timed("step: search"):
                    here = moves_here(self._connection, control_buttons(self._agent.space))
            except EmulatorError:
                self._ended_by = "disconnected"
                self._signals.stop()
                return False
            if not same_answer(here, start):
                return True
        self._play_went_on()
        return True

    def _pressed_in_vain(self) -> int:
        """How many wake presses have been made one after another with nothing the AI
        sees changing since (T-1169): 0 where something has changed since the last."""
        unchanged_since = self._steps - self._same_state
        if self._press_at is None or unchanged_since > self._press_at:
            return 0
        return self._dead_presses

    def _count_press(self) -> None:
        """A wake press is about to be made, at a standstill or from the way (T-1169)."""
        if not self._pressed_in_vain():
            self._dead_presses = 0
            self._dead_since = self._steps - self._same_state
        self._dead_presses += 1
        self._press_at = self._steps

    def _dead_end(self, names: frozenset[str]) -> None:
        """The game says the screen is dead and ``DEAD_PRESSES`` wake presses running
        changed nothing the AI sees (T-1169): the go ends "stuck", and what it played
        from a lead before the screen went dead is not remembered, nor is a way that
        led there. On Boss's PC a go pressed on such a screen every 41 steps for 600
        steps, and 26 goes running were that go."""
        since = self._dead_since
        lead = self._steps - since + LEAD + self._settled_before()
        cut = False
        if self._route is not None:
            had = len(self._route.moves)
            cut = self._route.dead_end(lead)
        log.info(
            "The game has stood dead since step %d: asked, its buttons change nothing, and "
            "%d presses of %s one after another did not get it going. The go ends here, "
            "and what the AI remembers of it ends %d steps before the screen went dead%s, "
            "so that the next go plays on from where the game still played.",
            since,
            self._dead_presses,
            " and ".join(sorted(names)),
            lead - (self._steps - since),
            f" (the way it began with: {len(self._route.moves)} steps of it instead of {had})"
            if cut and self._route is not None
            else "",
        )
        self._ended_by = "stuck"
        self._signals.stop()

    def _game_over_screen(self) -> None:
        """The screen is dead, and in the goes before nothing was played after such a
        one (T-1238): the go ends "stuck" at once, and what is remembered ends as at
        :meth:`_dead_end`."""
        lead = self._same_state + LEAD + self._settled_before()
        if self._route is not None:
            self._route.dead_end(lead)
        log.info(
            "The game has stood dead since step %d: asked, its buttons change nothing. In "
            "the goes before, nothing the AI could play came after such a screen, so this "
            "is the game over screen. The go ends here, and what the AI remembers of it "
            "ends %d steps before the screen went dead.",
            self._steps - self._same_state,
            lead - self._same_state,
        )
        self._ended_by = "stuck"
        self._signals.stop()

    def _ask_over(self) -> bool:
        """A life count guess of the AI's own did what a count does when the game is
        over (T-1165): ask the game whether this is a dead screen, and settle the sign
        by the answer. False where the link dropped (the go has ended)."""
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                still = still_screen(
                    self._connection,
                    buttons=control_buttons(self._agent.space),
                    frames_per_step=self._frames_per_step,
                )
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        self._signals.settle(still.dead)
        return True

    def _note_start(self) -> None:
        """Note what the buttons change where the go begins, the game just put back
        there (T-1166): asked off the record, the game left where it is, and once
        for each checkpoint. Only a go that asks about still screens and has a wake
        button notes it; a link that drops leaves it without, and the next go asks
        again."""
        if not self._ask_still or not any(n in self._buttons for n in self._unstick_buttons):
            return  # nobody asks, or there is no wake press to keep from being made
        assert self._harness is not None
        spot = (self._harness.slot, self._harness.taken)
        if self._start_noted is not None and self._start_noted[0] == spot:
            self._start_moves = self._start_noted[1]  # the same checkpoint as before
            return
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._start_moves = moves_here(self._connection, control_buttons(self._agent.space))
        except EmulatorError:
            self._start_moves = frozenset()
            return
        self._start_noted = (spot, self._start_moves)

    def _tell_still(self, what: str, level: int, message: str, *args: object) -> None:
        """Say what a still screen turned out to be: once a go at ``level``, and at
        DEBUG after that (T-1164)."""
        log.log(level if what not in self._still_told else logging.DEBUG, message, *args)
        self._still_told.add(what)

    def _count_aim(self, state: State) -> None:
        """One of the AI's own steps, acting on ``state``, is over (T-1199): its score
        rises, those within ``KILL_SOON`` own steps after an aimed one, whether it had
        an enemy on a firing line (T-1222), and whether it was aimed too (the last
        shot gone along that line)."""
        self._own_played += 1
        scored = self._last_scored
        self._scored += scored
        if self._aimed_at is not None and self._own_played - self._aimed_at <= KILL_SOON:
            self._scored_after_aimed += scored
        seats = dict(state.parts)
        if seats.get("screen:line", 0) > 0:
            self._lined_steps += 1  # something to aim at, aimed at or not (T-1222)
            if seats.get("screen:aim", 0) == 2:
                self._aimed_steps += 1
                self._aimed_at = self._own_played

    def _doubt_way(self, from_route: bool) -> None:
        """A life went on the step just played: where it was a step of the way the AI
        remembers, that way is cut ``LEAD`` steps before it (T-1014), as far as the
        game has shown how long it takes over a lost life (T-1071). Not at a step
        where a life went that no move from the go's start kept, and the way was kept
        through (T-1120)."""
        route = self._route
        if not from_route or route is None or route.passed_here():
            return
        lead = LEAD + self._settled_before()
        if route.failed(lead):
            log.info(
                "A life went at step %d while the AI was playing the way it remembers, "
                "so it no longer trusts that way from %d steps before there.",
                self._steps,
                lead,
            )

    def _unkept_from_start(self) -> bool:
        """The search just made for a way past a life lost found none, its tries began
        as far back as the go's first step, and a loss stood at about this place before
        (T-1120). Once is let stand as ever (T-1014): a search has only so many tries,
        and the next go may play otherwise. A second time, cutting back what is
        remembered would only cut it to nothing."""
        route = self._route
        return self._from_start and route is not None and route.stood_about_here(LEAD)

    def _nothing_further_back(self) -> bool:
        """The search just made for a way past a life lost found none, a loss stood
        at about this place before and its cut left nothing of that go's story, and
        this loss would leave nothing too (T-1127, :meth:`Route.nothing_further_back`).
        Smash T.V. on Boss's PC lost its first life 113 to 153 steps into every go;
        from the third go on each go's story was cut back to nothing there, and nothing
        any go played after its first life lost was remembered."""
        route = self._route
        return route is not None and route.nothing_further_back(LEAD, self._settled_before())

    def _play_on(self, playing: tuple[tuple[int, ...], int] | None) -> None:
        """Go on with the way remembered past a life lost that nothing it could have
        done differently keeps (T-1120): ``playing`` is the moves that were still to be
        played when the life went and how many of them are the way's, or None where
        the way was not being played. The game plays the same after it as when the
        way was played before."""
        if playing is not None:
            self._forced.extend(playing[0])
            self._route_left = playing[1]

    def _ask_rises(self, rose: tuple[str, ...]) -> bool:
        """Ask the game whether what this step was paid for rising (``rose``, the
        values' ids) was earned (T-1036). False if the link dropped.

        A clock goes up whatever is pressed, and read as progress it pays best for
        standing still. From the newest saved moment ``RISE_BACK`` steps or more
        before, the game is played again with every other move held
        (:func:`rose_anyway`), off the record, and the answer is told to whoever
        keeps count; then the game is put back to where it was.
        """
        moments = self._moments
        worth, answered = self._rise_worth_asking, self._rise_answered
        if moments is None or worth is None or answered is None:
            return True
        knowledge = self._encoder.knowledge
        values = [knowledge.get(i) for i in rose if i in knowledge and worth(i)]
        if not values:
            return True
        found = moments.since(max(0, moments.steps - RISE_BACK))
        if found is None or not RISE_BACK <= len(found[1]) <= RISE_MOST:
            return True
        moment, trace = found
        steps = f"{len(trace)} steps"
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                for value in values:
                    rise = rose_anyway(
                        self._connection,
                        moment.slot,
                        trace,
                        self._agent.space,
                        frames_per_step=self._frames_per_step,
                        value=value,
                        seconds=self._way_seconds,
                        **self._clocked,
                    )
                    if rise is None:
                        continue
                    answered(value.id, rise.anyway)
                    plays = f"{rise.plays} plays"
                    if rise.anyway:
                        log.info(
                            "%s went up at step %d and was paid. The AI asked the game: "
                            "played again from %s before with each other move held, it "
                            "went up just the same (%s). What goes up whatever is "
                            "pressed is not progress, so that counts against it.",
                            value.display_name,
                            self._steps,
                            steps,
                            plays,
                        )
                    else:
                        log.info(
                            "%s went up at step %d and was paid. The AI asked the game: "
                            "played again from %s before with another move held, it "
                            "stayed lower (%s), so that rise was earned.",
                            value.display_name,
                            self._steps,
                            steps,
                            plays,
                        )
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        return True

    @property
    def before_play(self) -> BeforePlay | None:
        """The screens met before play, by which a go knows it is back there (T-1216)."""
        return self._before_play

    def set_before_play(self, screens: BeforePlay | None) -> None:
        """What the screens before play look like (T-1216); None where it is not known."""
        if screens is not None and not isinstance(screens, BeforePlay):
            raise ConfigurationError("before_play must be a BeforePlay (or None).")
        self._before_play = screens

    def _look_for_a_menu(self, frame: Frame) -> None:
        """A look at the screen: is it one from before play (T-1216)? Not asked until
        the go has shown another: where the goes begin on such a screen it says nothing."""
        shows = self._before_play.shows(frame) if self._before_play is not None else False
        if shows is None:
            return  # one colour: between any two screens
        if not shows:
            self._been_off, self._back_since = True, None
        elif self._been_off and self._back_since is None:
            self._back_since = self._steps

    def _back_before_play(self) -> bool:
        """End a go whose screen has been one from before play for ``BACK_FOR`` steps
        (T-1216): True where it has ended. On Boss's PC goes stayed on the menu a game
        went back to after its last life for up to 990 steps, paid for its cursor."""
        since = self._back_since
        if since is None or self._steps - since < BACK_FOR:
            return False
        if self._signals.over_after_all("shows a title or a menu from before play"):
            return False  # the last life is counted: the go ends as this step is settled
        lead = self._steps - since + LEAD + self._settled_before()
        cut = False
        if self._route is not None:
            had = len(self._route.moves)
            cut = self._route.dead_end(lead)
        log.info(
            "Since step %d the screen shows what it showed before play began, when the AI "
            "was led from a title or a menu into the game. The game is over, or was left. "
            "The go ends here, and what the AI remembers of it ends %d steps before that "
            "screen%s, so that the next go plays on from where the game was still played.",
            since,
            lead - (self._steps - since),
            f" (the way it began with: {len(self._route.moves)} steps of it instead of {had})"
            if cut and self._route is not None
            else "",
        )
        self._ended_by = "stuck"
        self._signals.stop()
        return True

    def set_play_seeker(self, look: Callable[[], bool] | None) -> None:
        """Who to ask, at the steps ``looks_for_play_at`` names, whether the AI is on the
        screen now (T-1124): ``look`` leaves the game where it was, and True from it
        ends the asking for this go. None: nobody asks."""
        if look is not None and not callable(look):
            raise ConfigurationError("The one who looks for play must be callable.")
        self._play_seeker = look

    def _look_for_play(self) -> bool:
        """Ask whether the AI is on the screen now (T-1124), off the record. False if
        the link dropped."""
        look = self._play_seeker
        if look is None:
            return True
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                if look():
                    self._play_seeker = None
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        return True

    def _ask_held(self) -> bool:
        """Ask the game which buttons want pressing again and again (T-1112). False if
        the link dropped.

        Each of the controls' buttons (not the directions) still worth asking about,
        those of which nothing has ever shown aside (T-1236), is asked about from where
        the game is (:func:`held`, T-1111), off the record, and the game put back; the
        answers are counted, and the buttons the count says are pressed again and again
        from now on (T-1110).
        """
        holding = self._holding
        if holding is None:
            return True
        space = self._agent.space
        held_by_moves = {n for action in space for n in action.buttons}
        directions = [d for d in DIRECTIONS if d in held_by_moves]
        # One that shows nothing when pressed has nothing to do more of (T-1236).
        quiet = self._idle.quiet if self._idle is not None else frozenset()
        buttons = sorted(held_by_moves - set(DIRECTIONS) - quiet)
        asked = [b for b in buttons if holding.worth_asking(b)]
        if not asked:
            return True
        said: dict[str, Held] = {}
        unpressed: dict[tuple[object, ...], list[tuple[bytes, ...]]] = {}  # T-1129
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                seen = self._connection.call(lambda a: a.capabilities()).screen_capture
                for button in asked:
                    answer = held(
                        self._connection,
                        NOW_SLOT,
                        button,
                        directions,
                        frames_per_step=self._frames_per_step,
                        reads=self._observation.snapshot_reads(),
                        seconds=self._way_seconds,
                        unpressed=unpressed,
                        seen=seen,  # what holds more must show (T-1227)
                        **self._clocked,
                    )
                    if answer is None:
                        break
                    holding.told(button, answer)
                    said[button] = answer
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        if said:
            log.info(
                "The AI asked the game whether holding a button does more than pressing it "
                "once: %s.",
                "; ".join(f"{b}, {a.value}" for b, a in said.items()),
            )
        now = holding.tapped
        if now != space.tapped:
            space.tap(now)
            if now:
                log.info(
                    "One press of %s did all that holding it did, time after time: from now "
                    "on the AI presses %s again and again while it holds %s, as a game that "
                    "fires once a press wants.",
                    " and ".join(sorted(now)),
                    "it" if len(now) == 1 else "them",
                    "it" if len(now) == 1 else "them",
                )
        return True

    def _pressed_by_moves(self) -> set[str]:
        """The buttons the AI's moves hold, the directions aside."""
        return {n for action in self._agent.space for n in action.buttons}.difference(DIRECTIONS)

    def _ask_idle(self) -> bool:
        """Ask the game which buttons do nothing in it (T-1231). False if the link
        dropped.

        From ``HELD_AT`` steps in, and while a button is undecided again from twice as
        far in; once all are settled, once a go. The buttons nothing has shown of yet
        are pressed from where the game is (:func:`shows`), off the record, and the game
        put back; the AI's moves leave the idle ones out (T-1230).
        """
        idle, space = self._idle, self._agent.space
        buttons = self._pressed_by_moves()
        asked = idle.worth_asking(buttons) if idle is not None else ()
        if idle is None or not asked:
            self._idle_from = None
            return True
        held_by_moves = {n for action in space for n in action.buttons}
        try:
            if not self._connection.call(lambda a: a.capabilities()).screen_capture:
                self._idle_from = None  # no picture to go by
                return True
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                said = shows(
                    self._connection,
                    NOW_SLOT,
                    asked,
                    [d for d in DIRECTIONS if d in held_by_moves],
                    frames_per_step=self._frames_per_step,
                    seconds=self._way_seconds,
                    **self._clocked,
                )
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        was = idle.idle
        settled = idle.settled(buttons)
        idle.told(said)
        now = idle.idle
        done = settled or idle.settled(buttons)
        self._idle_from = None if done else 2 * self._steps
        if now != space.idle:
            space.rest(now)
        if now - was:
            one = len(now - was) == 1
            log.info(
                "Pressing %s shows nothing on the screen at %d different moments: %s nothing "
                "in this game as far as the AI has seen, so its moves leave %s out from now "
                "on. It still asks now and then.",
                " or ".join(sorted(now - was)),
                QUIET,
                "it does" if one else "they do",
                "it" if one else "them",
            )
        if was - now:
            log.info(
                "Pressing %s does something after all: the AI's moves hold %s again.",
                " or ".join(sorted(was - now)),
                "it" if len(was - now) == 1 else "them",
            )
        return True

    def _ask_diagonals(self) -> bool:
        """Ask the game whether two directions held together move the player both ways
        at once (T-1193). False if the link dropped.

        From ``HELD_AT`` steps in, and after each asking again from twice as far in
        (T-1211: one moment may tell nothing, and goes that play the way remembered
        come to the same one). While the count is unsettled, the watch sees the
        player at half its size or more (:attr:`ScreenWatch.like_itself`) and the moves hold
        a direction up or down and one left or right: one pair, each in turn, from
        where the game is (:func:`crossed`), off the record; the game is put back and
        the answer counted. Until then it waits, a step at a time.
        """
        told, watch = self._diagonals, self._watch
        if told is None or watch is None or not watch.like_itself or not told.worth_asking():
            return True
        vertical, horizontal = told.next_pair
        held_by_moves = {n for action in self._agent.space for n in action.buttons}
        if vertical not in held_by_moves or horizontal not in held_by_moves:
            return True
        mark = watch.mark()
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                answer = crossed(
                    self._connection,
                    NOW_SLOT,
                    vertical,
                    horizontal,
                    watch=lambda: watch.trial(mark),
                    frames_per_step=self._frames_per_step,
                )
                if answer is None:
                    raise EmulatorError("The link dropped while asking about two directions.")
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        told.told(answer)
        self._diagonals_from = 2 * self._steps
        log.info(
            "The AI asked the game whether holding two directions together moves it both "
            "ways at once: %s and %s, %s.",
            vertical,
            horizontal,
            answer.value,
        )
        return True

    def _ask_fire(self) -> bool:
        """Ask the game what its buttons fire (T-1213). False if the link dropped.

        From ``HELD_AT`` steps in and every ``FIRE_EVERY`` after an asking, while the
        count leaves a way to ask about and the watch sees the player at half its size
        or more: what each button of the moves that is no direction sends with that way
        held, from where the game is (:func:`fired`), off the record; the game is put
        back and the answer counted. Until then it waits, a step at a time. In a game
        that fires, an asking that saw no shot is followed by the next twice as many
        steps on as it followed the last, up to ``FIRE_WAIT_MOST``; one that saw a shot,
        and a new go, put that back to ``FIRE_EVERY`` (T-1220).
        """
        told, watch = self._shooting, self._watch
        if told is None or watch is None or not watch.like_itself:
            return True
        way = told.next_way(self._agent.space)
        if way is None:
            return True
        mark = watch.mark()
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                said = fired(
                    self._connection,
                    NOW_SLOT,
                    buttons_that_fire(self._agent.space),
                    way,
                    watch=lambda: watch.trial(mark),
                )
                if said is None:
                    raise EmulatorError("The link dropped while asking what the buttons fire.")
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        before, kept = told.lines, told.keeps
        told.told(way, said)
        # Where the game fires and no shot showed, the player has no room for one here,
        # or something is in its way: the next asking waits twice as long (T-1220).
        if any(said.values()) or not told.any:
            self._fire_wait = FIRE_EVERY
        else:
            self._fire_wait = min(2 * self._fire_wait, FIRE_WAIT_MOST)
        self._fire_from = self._steps + self._fire_wait
        shots = [
            f"{button} sends a shot {WAYS[s.direction]} ({s.size[0]} by {s.size[1]} pixels, "
            f"{s.speed:.1f} a frame)"
            for button, sent in said.items()
            for s in sent
        ]
        log.info(
            "The AI asked the game what its buttons fire with %s held: %s.",
            " and ".join(way),
            "it could not be read here" if not said else "; ".join(shots) or "nothing",
        )
        for direction in sorted(told.lines - before):
            log.info("The AI can fire %s: the game showed it twice.", WAYS[direction])
        for button in sorted(told.keeps - kept):
            log.info(
                "In this game %s keeps firing the way %s last fired, whatever is held: "
                "the AI's aim goes by that.",
                button,
                " or ".join(sorted(told.buttons - told.keeps)),
            )
        return True

    def _ask_where(self) -> bool:
        """Ask the game where the player is (T-1240). False if the link dropped.

        From ``HELD_AT`` steps in, while the go is watched and the moves hold two
        opposite ways: a pair of them, each in turn, from where the game is
        (:func:`whereabouts`), off the record; the game is put back and the pictures
        kept. The next asking is ``WHERE_EVERY`` steps on until enough moments told, and
        ``WHERE_LATER`` after that; after one that told nothing it waits twice as long
        as it did, up to ``WHERE_WAIT_MOST``. What the pictures say of the colours the AI
        goes by is settled at the go's end.
        """
        told = self._where
        if told is None or self._watch is None or not opposites(self._agent.space):
            return True
        pair = told.next_pair(self._agent.space)
        assert pair is not None
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                answer = whereabouts(self._connection, NOW_SLOT, pair)
                if answer is None:
                    raise EmulatorError("The link dropped while asking where the player is.")
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        told.told(answer)
        if answer:
            self._where_wait = WHERE_LATER if told.enough else WHERE_EVERY
            (_, (x, y, w, h)), (_, (x2, y2, w2, h2)) = answer
            here = (
                f"at ({x + w // 2}, {y + h // 2}) and ({x2 + w2 // 2}, {y2 + h2 // 2}), "
                f"{w} by {h} pixels"
            )
        else:
            self._where_wait = min(2 * self._where_wait, WHERE_WAIT_MOST)
            here = "it could not be told here"
        self._where_from = self._steps + self._where_wait
        log.info("The AI asked the game where it is, with %s held and with %s: %s.", *pair, here)
        return True

    def _ask_control(self, fell: tuple[str, ...]) -> bool:
        """Values fell this step (``fell``, their ids, counted on or not): ask the game
        whether the player could still play just before (T-1118). False if the link
        dropped.

        A life count falls as the controls go and come back; a clock or a look-alike
        does not, and the go may be counting lives on one of those, so every value
        that fell is asked about while it is worth it. One question for the step,
        from the newest saved moment ``CONTROL_BEFORE`` steps back or more, with the
        moves since it (:func:`control_at_fall`), off the record; the answer is told
        for each value, and the game put back to where it was.
        """
        self._played_on = frozenset()
        moments = self._moments
        worth, answered = self._control_worth_asking, self._control_answered
        if moments is None or worth is None or answered is None or not fell:
            return True
        knowledge = self._encoder.knowledge
        values = [i for i in fell if i in knowledge and worth(i)]
        if not values:
            return True
        found = moments.since(max(0, moments.steps - CONTROL_BEFORE))
        if found is None:
            return True
        moment, trace = found
        if len(trace) < CONTROL_BEFORE:
            return True  # the go is younger than that: nothing to ask from
        space = self._agent.space
        buttons = control_buttons(space)
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                control = control_at_fall(
                    self._connection,
                    moment.slot,
                    trace,
                    space,
                    frames_per_step=self._frames_per_step,
                    buttons=buttons,
                    seconds=self._way_seconds,
                    **self._clocked,
                )
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        if control is not None:
            for var_id in values:
                answered(var_id, control.before, control.back_after)
            if control.before:
                self._played_on = frozenset(values)
        return True

    def _ask_falls(self, fell: tuple[str, ...]) -> bool:
        """A life was counted on ``fell`` (the values' ids) this step: ask the game
        whether they fell whatever was played (T-1109). False if the link dropped.

        A clock the AI takes for lives falls at the same steps whatever is played; a
        life count does not. From the newest saved moment, each move is held in turn
        for the steps since it and ``FALL_ON`` more (:func:`fell_anyway`), off the
        record; each answer is told to whoever keeps count, and the game is put back
        to where it was before the search for a way past begins. Any moment will do:
        the question is how the value goes from there whatever is played, not whether
        this life could have been kept. (A clock that ticks every 24 steps, as
        Batman's on Boss's PC, never leaves a moment as far back as a search wants:
        each tick is a loss that stands, and the moments before it are forgotten.)
        """
        self._fell_anyway = ()
        moments = self._moments
        worth, answered = self._fall_worth_asking, self._fall_answered
        if moments is None or worth is None or answered is None or not fell:
            return True
        knowledge = self._encoder.knowledge
        values = [knowledge.get(i) for i in fell if i in knowledge and worth(i)]
        anyway: list[str] = []  # the values the game said fell whatever was played
        clocks: list[str] = []  # and of those, the ones played on just before (T-1128)
        if not values:
            return True
        found = moments.since(moments.steps)
        if found is None:
            return True
        moment, trace = found
        steps = f"{len(trace)} steps"
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                for value in values:
                    fall = fell_anyway(
                        self._connection,
                        moment.slot,
                        len(trace) + FALL_ON,
                        self._agent.space,
                        frames_per_step=self._frames_per_step,
                        value=value,
                        seconds=self._way_seconds,
                        **self._clocked,
                    )
                    if fall is None:
                        continue
                    answered(value.id, fall.anyway)
                    if fall.anyway:
                        anyway.append(value.display_name)
                        if value.id in self._played_on:
                            clocks.append(value.id)
                    plays = f"{fall.plays} plays"
                    if fall.anyway:
                        log.info(
                            "%s fell at step %d and a life was counted. The AI asked the "
                            "game: played again from %s before with each move held, it fell "
                            "at the same steps every time (%s). What goes whatever is played "
                            "is not a life count, so that counts against it.",
                            value.display_name,
                            self._steps,
                            steps,
                            plays,
                        )
                    else:
                        log.info(
                            "%s fell at step %d and a life was counted. The AI asked the "
                            "game: played again from %s before with another move held, it "
                            "fell at other steps or not at all (%s), so that life was the "
                            "play's.",
                            value.display_name,
                            self._steps,
                            steps,
                            plays,
                        )
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        if len(anyway) == len(fell):
            self._fell_anyway = tuple(anyway)  # every value the life was counted on
        for var_id in clocks:
            # Both questions say it is no life count (T-1128): its next falls are not
            # counted as lives lost in this go.
            self._signals.put_aside(
                var_id,
                "fell at the same steps whatever was played, and the player could still "
                "play just before it",
            )
        return True

    def _own_moves(self, names: Iterable[str]) -> list[tuple[str, int]]:
        """Each of these buttons that has a move of its own, with that move."""
        space = self._agent.space
        moves = []
        for name in names:
            try:
                moves.append((name, space.index_of([name])))
            except ConfigurationError:
                continue  # no move of its own: it is only ever held with another
        return moves

    def _paid_moves(self) -> list[tuple[str, int]]:
        """The buttons that have been paid, best first, each with its own move."""
        return self._own_moves(self.paid_buttons)

    def _unpaid_moves(self) -> list[tuple[str, int]]:
        """The buttons never paid, in the controller's order, each with its own move."""
        return self._own_moves(name for name in self._buttons if name not in self._paid)

    def _press_on(self, *, stuck: bool = False) -> bool:
        """Paid nothing for a while, hold the best-paid button for a while (T-1011).

        A brain that has come to rate waiting above going on stands still or dithers,
        loses no life, and so never looks for the way past what it is avoiding. Only
        where the go can still go back: there a life lost to the press is how the way
        is found. A press that was paid nothing (and cost no life, or the search would
        have followed) is followed by the next-best-paid button; after the last of the
        paid buttons each button never paid takes a turn (T-1048: the paid ones may all
        have been paid by accident, and the way on may need a button that never was),
        and then round again; any pay starts again from the best.

        ``stuck`` is the go about to end because nothing changes: that is getting
        nowhere whatever the count of unpaid steps says (the last pay can come a step
        or two after the last change), so it presses on first, once for each such
        standstill; if that changes nothing either, the go is stuck as before. True
        when a press was started.
        """
        if self._forced:
            return False
        if self._pressing:  # the last press ran its course, paid nothing
            self._pressing = False
            self._press_next += 1
        if not self._press_after or self._moments is None or self._ways_left < 1:
            return False
        if stuck:
            if self._pressed_stuck:
                return False
        elif self._unpaid < self._press_after:
            return False
        moves = self._paid_moves()
        if not moves:
            return False
        known = len(moves)
        moves += self._unpaid_moves()
        turn = self._press_next % len(moves)
        name, move = moves[turn]
        self._forced.extend([move] * self._press_for)
        self._pressing = True
        self._pressed_stuck = stuck
        self._pressed_on += 1
        self._unpaid = 0
        if turn < known:
            log.log(
                logging.DEBUG if self._press_said else logging.INFO,
                "The AI has been paid nothing for %d steps, so it presses on with %s for %d "
                "steps. It does this where it can go back: if that costs a life, it looks for "
                "the way past.",
                self._press_after,
                name,
                self._press_for,
            )
            self._press_said = True
        else:
            log.log(
                logging.DEBUG if self._try_said else logging.INFO,
                "The AI has been paid nothing for %d steps, and the buttons it has been paid "
                "for got it nothing either, so it tries %s, which it has not been paid for "
                "yet, for %d steps.",
                self._press_after,
                name,
                self._press_for,
            )
            self._try_said = True
        return True

    def _stands_still(self, *, stuck: bool = False) -> bool:
        """The go got somewhere and has then stayed about one spot for ``stand_after``
        steps, with no life lost (T-1018): a wall, a ledge too high. Then there is a
        way on to look for, as after a life lost. Once for each standstill, and not
        while a list of moves is being played. With ``stuck`` nothing at all has
        changed for as long as ends a go, and the count of steps is not waited for.

        By where the watch has it and not by the pay: something is nearly always paid
        a little (a jump on the spot reaches a new height, a clock taken for progress
        ticks). And not by new ground alone: put back to the start after a life lost
        it walks over old ground, which is no standstill.
        """
        if not self._stand_after or self._forced or self._stood_sought or self._stood_gave_up:
            return False
        if self._moments is None or not self._ways_per_go or self._ways_left < 1:
            return False
        if self._stood_left < 1:
            return False  # as many standstills searched as a go may (T-1070)
        if self._watch is None or not self._watch.follows_camera:
            return False
        return self._got_somewhere and (stuck or self._stood_for >= self._stand_after)

    @property
    def _awaited(self) -> bool:
        """A life seen going in the game's pause over it is still waited for (T-1066)."""
        return self._going_until is not None and self._steps <= self._going_until

    def _life_going(self, stayed: int) -> bool:
        """Nothing has changed for ``stayed`` steps, as long as counts as stuck: is that
        the game's pause over a life already lost (T-1066)? Sets how the go ended if
        the link dropped.

        A game takes its time over a lost life: the screen stands, nothing listens,
        and only then does the count go down. To the go that looked like a dead
        screen or a standstill: it looked for a way on from the middle of the pause,
        where there is none, and pressed the wake button, which is a step that cannot
        be played again and so forgot every saved moment; the life then went with
        nothing to go back to, and got no search.

        Asked only where a search could follow a life lost. The game is saved, the
        AI's plain move is held off the record for ``AHEAD`` steps and the dying pause
        it remembers (as many again where it remembers none), and the game is put
        back. A life lost in that time is asked for once more with another move held:
        lost on the same step, nothing pressed changes it, and the go waits for it to
        be counted, with no search where it stands in the meantime. Lost on another
        step or not at all, it is the AI's own doing and the standstill is one. A life
        that has not gone ``LATE`` steps after the step it was seen to go on is waited
        for no longer, and the standstill is handled.
        """
        if self._awaited:
            return True
        if self._going_until is not None:
            self._going_until = None
            return False
        start = self._way_back()
        if start is None:
            return False
        lives = start[2]
        space = self._agent.space
        plain = self._plain_move()
        assert plain is not None  # moves were made since the moment a search would go to
        held = space.buttons_for(plain)
        others = [m for m in space.live if m != space.stands_for(plain)]
        other = next((m for m in others if not held & space.buttons_for(m)), None)
        if other is None and others:
            other = others[0]
        length = AHEAD + (self._dying if self._dying is not None else AHEAD)
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: pause asked"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                seen = play(
                    self._connection,
                    NOW_SLOT,
                    [plain] * length,
                    space,
                    frames_per_step=self._frames_per_step,
                    lives=lives,
                )
                going = seen.lost
                if going and other is not None:
                    again = play(
                        self._connection,
                        NOW_SLOT,
                        [other] * seen.steps,
                        space,
                        frames_per_step=self._frames_per_step,
                        lives=lives,
                    )
                    going = again.lost and again.steps == seen.steps
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        if not going:
            return False
        self._going_until = self._steps + seen.steps - 1 + LATE
        log.log(
            logging.DEBUG if self._going_said else logging.INFO,
            "Nothing has changed for %d steps. Played on off the record from here, a life "
            "is lost %s on whatever is pressed: this is the game's pause over a life "
            "already lost, and no standstill. The AI waits for the life to be counted and "
            "then goes back to look for the way past.",
            stayed,
            _steps(seen.steps),
        )
        self._going_said = True
        return True

    def _note_place(self, new_ground: int) -> None:
        """After a look: whether it is still about the spot it was at (T-1018)."""
        assert self._watch is not None
        if new_ground:
            self._got_somewhere = True
        x, y = self._watch.spot
        at = self._stood_at
        now = self._moments.steps if self._moments is not None else 0
        if at is None or max(abs(x - at[0]), abs(y - at[1])) > STAND_WITHIN:
            self._stood_at = (x, y)
            self._stood_for = 0
            self._stood_from = now
            self._stood_sought = False
            self._stood_spots.clear()
        self._stood_spots.append((now, (x, y)))

    def _left_the_spot(self, seen: Outcome) -> bool:
        """A try from where it stood still ended out of "about one spot": more than
        ``STAND_WITHIN`` pixels from where the go came to stand, by the same measure
        the standing was told by. New ground alone will not do: a hop of two steps
        and standing again counts some, and where the camera has not begun to move
        a run across half the screen counts next to none."""
        at = self._stood_at
        if at is None or seen.spot is None:
            return False
        x, y = seen.spot
        return max(abs(x - at[0]), abs(y - at[1])) > STAND_WITHIN

    def _came_to_the_spot(self) -> int:
        """The step of the story at which it was first seen where it now stands: the
        first look of this standstill within ``STAND_NEAR`` pixels of the last."""
        if not self._stood_spots:
            return self._stood_from
        x, y = self._stood_spots[-1][1]
        return next(
            step
            for step, (sx, sy) in self._stood_spots
            if max(abs(sx - x), abs(sy - y)) <= STAND_NEAR
        )

    def _keep_moment(self) -> bool:
        """Save the game when a moment is due (T-1004). False if the link dropped.

        Only while a life or health value is watched: without one nothing can be seen
        to be lost, so there is never a reason to go back. And not between a life lost
        and the watch's next look (T-1075): the moment would keep where the life went
        as where the game is, and going back to it the walk from where the game put
        the player back would count as new ground.
        """
        moments = self._moments
        if moments is None or self._cannot_save or not moments.due():
            return True
        if not self._signals.watched:
            return True
        blind = self._watch is None and self._keeps_left > 0
        if self._ways_per_go and not self._ways_left and not self._ahead_left and not blind:
            return True  # no search is left to go back for (T-1007, T-1052)
        if self._unseen_lost:
            # A life has gone since the watch last looked (T-1075): its mark is of the
            # game before the loss, and the game saved now has put the player back.
            # The moment is saved once the watch has looked.
            return True
        slot = moments.next_slot()
        try:
            with app_work.timed("step: save"):
                self._connection.call(lambda a: a.save_state(slot))
        except UnsupportedCapabilityError:
            self._cannot_save = True
            log.info("This console can't save the game, so the AI cannot go back and retry.")
            return True
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        moments.saved(self._watch.mark() if self._watch is not None else None)
        # The counts that pay are kept with the moment too (T-1028).
        self._bus.publish(MomentSaved(moments.kept[-1].step))
        return True

    def _plain_move(self) -> int | None:
        """What the AI does where nothing tells it otherwise, to play ahead with
        (T-1052): the best-paid button's own move (the plain way of a search,
        T-1012); with none paid yet, the move it mostly made since the oldest saved
        moment. None with neither."""
        paid = self._paid_moves()
        if paid:
            return paid[0][1]
        since = self._moments.since(0) if self._moments is not None else None
        return carry(since[1]) if since is not None and since[1] else None

    def _practise(self, *, chooses: bool) -> int | None:
        """Before a step: practice is shown the screen as it is, and gives the move where
        it ``chooses`` (T-1262). None where the move is another's, and for the rest of
        the go once there is no picture it can see."""
        if self._practice is None or not self._practises:
            return None
        try:
            frame = self._screen
            if frame is None:  # the go's first step, or the game was put somewhere else
                frame = self._connection.call(lambda a: a.capture_frame())
            with app_work.timed("step: practice"):
                if chooses:
                    return self._practice.choose(frame)
                self._practice.shown(frame)
        except (EmulatorError, ConfigurationError) as exc:
            self._practises = self._light = False
            log.warning("The AI can't practise in this go, so it plays as before: %s", exc)
        return None

    def _have_lesson(self, state: State) -> bool:
        """Before a step the AI chooses for itself (T-1246): where a choice of the
        learner of lessons is due, the look for it, a lesson first where one is due, and
        the choice. A lesson plays the present with several moves off the record, and
        puts the game back. False if the link dropped."""
        taught, watch = self._taught, self._watch
        if taught is None or watch is None or not taught.is_due(self._steps):
            return True
        if taught.look(self._steps, watch):
            score = taught.score
            knowledge = self._encoder.knowledge
            watched = sorted(self._signals.watched or ())
            lives = [knowledge.get(i) for i in watched if i in knowledge]
            if score is not None and lives:
                space = self._agent.space
                brain = space.stands_for(self._agent.greedy(state))
                try:
                    fast = self._flat_out() if self._flat_out is not None else nullcontext()
                    with fast, app_work.timed("step: lesson"):
                        self._connection.call(lambda a: a.save_state(NOW_SLOT))
                        worth = lesson(
                            self._connection,
                            NOW_SLOT,
                            space,
                            moves=taught.to_try(brain),
                            dice=taught.dice,
                            frames_per_step=self._frames_per_step,
                            score=score,
                            lives=lives,
                        )
                        self._connection.call(lambda a: a.load_state(NOW_SLOT))
                except EmulatorError:
                    self._ended_by = "disconnected"
                    self._signals.stop()
                    return False
                taught.told(worth, brain)
        taught.choose()
        return True

    def _meets_dead_screen(self, *, said_dead: bool = False, dead_met: bool = False) -> None:
        """The screen is dead: where the AI is seen from here on counts anew (T-1252)."""
        self._said_dead = self._said_dead or said_dead
        self._dead_met = self._dead_met or dead_met
        self._walked.clear()

    def _look_for_way_out(self) -> bool:
        """Before a step: where the score that pays has not risen for a while on a
        screen that stands still, look for the way to another one off the record, and
        play it from here (T-1251). False if the link dropped.

        Not while a list of moves is being played, nor on a screen the game has said is
        dead, until the AI has been seen to walk about since: a map between two rooms
        listens to no button either, and the room is back after it (T-1252). Another
        room is something gained: a go given up for nothing gained counts from there."""
        way, watch = self._way_out, self._watch
        practice = self._practice if self._practises else None
        if way is None or (watch is None and practice is None):
            return True
        if practice is not None:
            # What it sees says as much, and needs nothing followed on it (T-1265).
            if self._forced or not way.is_due(self.own_steps) or not practice.quiet:
                return True
            return self._seek_way_out(way)
        assert watch is not None
        if (me := watch.me) is not None:
            self._walked.add((me[0] // APART, me[1] // APART))
        if self._forced or watch.quiet_looks < CAMERA_QUIET or not way.is_due(self.own_steps):
            return True
        if (self._said_dead or self._dead_met) and len(self._walked) < WALKS:
            return True
        return self._seek_way_out(way)

    def _seek_way_out(self, way: WayOut) -> bool:
        knowledge = self._encoder.knowledge
        watched = sorted(self._signals.watched or ())
        lives = [knowledge.get(i) for i in watched if i in knowledge]
        if not lives:
            return True
        space, before, waited = self._agent.space, self._before_play, way.wait
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: way out"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                found = find_way_out(
                    self._connection,
                    NOW_SLOT,
                    space,
                    first=way.first,
                    frames_per_step=self._frames_per_step,
                    lives=lives,
                    score=way.score,
                    known=before.shows if before is not None else None,
                    seconds=self._way_seconds,
                    **self._clocked,
                )
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        way.told(found, self.own_steps)
        lead = (
            f"The score has not risen for {_steps(waited)} or more, so the AI looked for a way out"
        )
        if found.restless:
            log.info("%s. The game goes on by itself just now, so nothing was tried.", lead)
        elif not found.moves:
            log.info(
                "%s and found none in %d tries, %.1f s%s. It looks again after %s without a rise.",
                lead,
                found.tries,
                found.seconds,
                ", all the time a search may take" if found.out_of_time else "",
                _steps(way.wait),
            )
        else:
            held = " and then ".join(
                f"{space[move].label} for {_steps(len(list(run)))}"
                for move, run in itertools.groupby(found.moves)
            )
            log.info(
                "%s: holding %s %s (try %d, %.1f s). It plays that now.",
                lead,
                held,
                "leads to another screen" if found.room else "makes the score rise",
                found.tries,
                found.seconds,
            )
            self._last_buttons = frozenset()  # as the try began (T-1110)
            self._forced.extend(found.moves)
            self._way_left = len(found.moves)
            if found.room:
                self._paid_at = self.own_steps
        return True

    def _look_ahead(self) -> bool:
        """Before a step: has a thing of a kind that has cost a life come near that
        the go has not looked ahead for (T-1052)? Then what the AI is about to do is
        played off the record, ``AHEAD`` steps and the dying pause it remembers,
        and the game is put back. False if the link dropped.

        What it is about to do is the moves queued (the way it remembers, a way a
        search found, a press) and then its plain move. Staying alive, nothing is
        changed and the AI carries on by its own choice. A life going is searched
        for as a life lost is (:meth:`_seek`), before it is lost.

        Only where a search could follow, and not within ``AHEAD_EVERY`` steps of
        the last look ahead: a play off the record costs time on a real emulator,
        and the things in sight can change at every look. And once a way was found
        past a life seen going, not again until the story is past the step that
        life would have gone at.
        """
        watch, moments = self._watch, self._moments
        if watch is None or moments is None or not len(moments) or not self._ahead_left:
            return True
        if self._looked_at is not None and self._steps - self._looked_at < AHEAD_EVERY:
            return True
        if self._ahead_past is not None and moments.steps <= self._ahead_past:
            return True  # still on the way found past the last life seen going
        threats = watch.threats()
        new = [kind for track, kind in threats if track not in self._minded]
        if not new or not self._may_go_back():
            return True
        knowledge = self._encoder.knowledge
        lives = [knowledge.get(i) for i in sorted(self._signals.watched or ()) if i in knowledge]
        plain = self._plain_move()
        if not lives or plain is None:
            return True
        length = AHEAD + (self._dying or 0)
        # The moves queued up to a wake press: that is no move to play off the record
        # (T-1123), and what follows it is another screen's.
        queued = tuple(itertools.takewhile(lambda move: move != WAKE, self._forced))
        if len(queued) < len(self._forced):
            todo = queued[:length]
        else:
            todo = (*queued, *([plain] * length))[:length]
        if not todo:
            return True
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: look ahead"), self._going_back():
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                seen = play(
                    self._connection,
                    NOW_SLOT,
                    todo,
                    self._agent.space,
                    frames_per_step=self._frames_per_step,
                    lives=lives,
                )
                self._connection.call(lambda a: a.load_state(NOW_SLOT))
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        self._looked_ahead += 1
        self._looked_at = self._steps
        self._minded.update(track for track, _ in threats)
        if seen.lost:
            return self._seek(coming=todo[: seen.steps], near=new[0])
        log.debug(
            "Something of a kind that has cost a life (%s) came near at step %d. The next "
            "%d steps of carrying on cost none.",
            new[0],
            self._steps,
            AHEAD,
        )
        return True

    def _way_back(
        self, *, stood: bool = False, ahead: int = 0
    ) -> tuple[Moment, tuple[int, ...], list[Variable]] | None:
        """Where a search for a way past a life lost now would start: the moment, what
        was done since, and the life values to watch. None where none can be made.

        With ``ahead``, for a life seen going that many steps on (T-1052): the moment
        as far before that step as one is before a life lost, and such a search is
        not one of the go's searches after a life lost.

        For a standstill (``stood``) it is the moment before the go came to about the
        spot, and what it did up to ``STAND_REACH`` steps past the look at which it was
        first seen where it now stands: the changes tried, from the end of that
        backwards, then begin where the standing did, and next to none of the standing
        is in the way found.
        """
        moments = self._moments
        left = self._ahead_left if ahead else self._ways_left
        if moments is None or not left or self._watch is None:
            return None
        found = moments.since(self._stood_from) if stood else moments.before_loss(ahead)
        if found is None or not isinstance(found[0].mark, Mark):
            return None
        if stood:
            moment, moves = found
            came = self._came_to_the_spot()
            found = moment, moves[: max(0, came - moment.step) + STAND_REACH]
            if not found[1]:
                return None
        knowledge = self._encoder.knowledge
        lives = [knowledge.get(i) for i in sorted(self._signals.watched or ()) if i in knowledge]
        return (*found, lives) if lives else None

    def _lost_where(self) -> tuple[int, tuple[int, int], int] | None:
        """Where the go's watch is, asked when a life has just been seen lost and
        before anything goes back (T-1042): the number of the place of the go, where
        in it (the camera's travel there on a screen that scrolls, where it stands
        on one that never has), and how near counts as about there: half the
        screen's longer side. None before the watch has looked at a screen.

        A game shows a loss on the screen it happened on before it puts the player
        anywhere else, so this is where the life went. The saved moment a search
        begins from would not do: it lies up to ``EVERY`` steps apart from one go to
        the next, and after a life lost in a game that puts the player back at once
        it is taken where the life went and not where the player then is."""
        watch = self._watch
        assert watch is not None
        screen = watch.mark().screen
        if screen is None:
            return None
        ground = watch.ground
        return ground.place_number, ground.place, max(screen.width, screen.height) // 2

    def _sought_about(self, where: tuple[int, tuple[int, int], int]) -> _Sought | None:
        """What is remembered of searches for nothing about ``where`` (T-1042): in
        the same place of the go and as near as it says, the nearest."""
        return _about(self._sought, where)

    @property
    def _fires(self) -> bool:
        """Whether the game has shown that the AI's buttons fire shots (T-1226)."""
        return self._shooting is not None and bool(self._shooting.lines)

    def _may_go_back(self) -> bool:
        """Whether going back has taken no more of the game's time than it may (T-1233).

        The learner learns by playing: on the free console game the searches took four
        frames in five, and an hour held two goes. Only where the AI's buttons fire
        shots or the screen stands still, though: there what matters is what comes at
        the player, which a way found tells little of. Where there is ground to get
        along, the ways found are what gets it along, and they may take their time.
        """
        share = self._search_share
        if share is None or self._back_frames <= share * self._played_frames:
            return True
        if not (self._fires or (self._watch is not None and self._watch.still)):
            return True
        if not self._share_said:
            self._share_said = True
            log.info(
                "Going back has taken as much of the game's time as it may (%s frames, "
                "against %s played), so the AI leaves it alone until it has played more.",
                f"{self._back_frames:,}",
                f"{self._played_frames:,}",
            )
        return False

    @contextmanager
    def _going_back(self) -> Iterator[None]:
        """Count the frames played in here as spent on going back (T-1233)."""
        adapter = self._connection.adapter
        before = adapter.frames_run if adapter is not None else 0
        try:
            yield
        finally:
            if adapter is not None:
                self._back_frames += adapter.frames_run - before

    def _seek(self, *, stood: bool = False, coming: tuple[int, ...] = (), near: str = "") -> bool:
        """A life just went: go back and look for a way past (T-1007). False if the link dropped.

        The loss itself stands for the learner and the count: it happened. What goes
        back is the game. From the saved moment before, the best-paid button held
        and the small changes to that, and then the small changes to what it did,
        are tried off the record (:func:`find_way`); a way found is played
        from that moment through the ordinary step, and with none the game is put
        back to where it was and the go carries on a life down. A loss that stands
        makes the moments before it useless (every try from them would lose that
        life again first), so they are forgotten.

        Where the go's watch has not seen the screen scroll for a good while
        (:attr:`Ground.still`), the search takes a change that keeps the life for the
        way (``still``, T-1058): there is no new ground to reach there.

        Where a search for nothing about here has come to the end of its list of
        single changes (:attr:`Search.lapped`, remembered with the place), the
        searches there from then on also go on from a change that loses the life
        later and further on, with a second change after it (``deeper``, T-1059).
        Such a search that finds no way may hand back a part of one
        (:attr:`Search.part`, T-1060): the change that got furthest before it lost the
        life. After a life lost the go is put back and plays it as it plays a way; the
        life then goes further on, and the search there looks for the rest. The place
        is remembered as searched for nothing, and the count of searches for nothing
        in a row is left as it is.

        With ``coming`` no life went yet (T-1052): a look ahead saw one going, and
        these are the moves the AI was about to make up to the step it would go at;
        ``near`` is the kind of thing that had come near. The search is the same,
        made over what it did and those moves. A way found is gone back for and the
        life is never lost. With none the game is as it was, the moments stay (the
        loss has not happened) and the go carries on; such a search is not one of
        the go's searches after a life lost, and one for nothing takes one of as
        many again.
        """
        self._from_start = False
        moments = self._moments
        if moments is not None and self._keeps_per_go and self._watch is None:
            # No watch of the screen: by the life count alone (T-1099). (A standstill
            # and a look ahead are the watch's own, and never come without it.)
            return True if stood or coming else self._keep()
        if moments is None or not self._ways_per_go:
            return True  # nothing here searches: the moments are the caller's (T-1005)
        if not coming and not self._may_go_back():
            if not stood:
                moments.forget()
            return True
        if stood:
            self._stood_sought = True
        start = self._way_back(stood=stood, ahead=len(coming))
        if start is None:
            if not stood and not coming:
                moments.forget()
            return True
        moment, trace, lives = start
        trace = trace + coming
        going_at = moments.steps + len(coming)  # the story's step the life would go at
        watch = self._watch
        assert watch is not None
        live: int | None = None
        # Where the life went, and what is remembered of searches for nothing about
        # there (T-1042). A standstill is no such search.
        where = None if stood else self._lost_where()
        sought = None if where is None else self._sought_about(where)
        past = None if where is None else _about(self._past, where)
        # Where the screen has stood still for a good while there is no new ground to
        # get to: there the life kept is the way past (T-1058). Not at a standstill,
        # where none was lost.
        still = not stood and watch.ground.still
        if still and not self._still_said:
            self._still_said = True
            log.info(
                "The screen has not scrolled for a good while, so there is no new ground "
                "to get to here: a change that keeps the life is taken for the way past."
            )
        if coming:
            self._ways_ahead += 1
        else:
            if stood:
                # Not one of the go's searches after a life lost (T-1070): a go that
                # stood about in three places had none left for the lives.
                self._stood_left -= 1
            else:
                self._ways_left -= 1
            self._ways_sought += 1
        if stood:
            self._ways_stood += 1
        space = self._agent.space
        at = self._steps
        gone = moments.steps - moment.step
        stayed = max(self._stood_for, self._same_state)
        paid = self._paid_moves()  # the best-paid button's move is the plain way (T-1012)
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"), self._going_back():
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                if self._last_chance and not stood:
                    moment, trace, live = self._settled(moment, trace, lives, coming)
                    gone = moments.steps - moment.step
                mark = moment.mark
                assert isinstance(mark, Mark)
                if sought is not None and sought.at != TOP:
                    log.info(
                        "The AI has looked for a way past about here %s and found none. "
                        "This search carries on with the changes the last one did not get "
                        "to, instead of making the same tries again.",
                        "once before" if sought.times == 1 else f"{sought.times} times before",
                    )
                deeper = sought is not None and sought.deeper and not still
                if deeper:
                    log.info(
                        "Every single small change has been tried about here and none got "
                        "past, so this search also goes on from a change that loses the "
                        "life later and further on, with a second change after it."
                    )
                search = find_way(
                    self._connection,
                    moment.slot,
                    trace,
                    space,
                    frames_per_step=self._frames_per_step,
                    lives=lives,
                    watch=lambda: watch.trial(mark),
                    budget=self._way_tries * (STAND_TRIES if stood else 1),
                    look_every=self._look_every,
                    seconds=self._way_seconds,
                    **self._clocked,
                    plain=paid[0][1] if paid else None,
                    stood=stood,
                    enough=self._left_the_spot if stood else None,
                    live=live,
                    begin_at=TOP if sought is None else sought.at,
                    still=still,
                    deeper=deeper,
                    deeper_at=sought.deeper_at if sought is not None and deeper else TOP,
                    known=None if past is None else past.known,
                    elsewhere=() if stood else tuple(reversed(self._elsewhere)),
                    # A search about here found nothing before, and something that
                    # moves was near: it may have to be let by (T-1086).
                    wait=sought is not None
                    and not stood
                    and not still
                    and (bool(near) or self._moved_since(moment.step)),
                )
                # A part of the way (T-1060) is for a life that has gone: one seen
                # coming is still to be had, and the go carries on to it.
                part = None if search.way is not None or coming or stood else search.part
                if search.way is None and part is None:
                    self._connection.call(lambda a: a.load_state(NOW_SLOT))
            if search.way is not None:
                self.go_back(moment, then=search.way.moves)
                self._way_left = len(search.way.moves)
                if coming:
                    self._ahead_past = going_at
            elif part is not None:
                self.go_back(moment, then=part.moves)
                self._way_left = len(part.moves)
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        back = f"{gone} step{'' if gone == 1 else 's'}"
        way = search.way
        seen = whence = ""
        if coming:
            seen = (
                f"Something of a kind that has cost a life ({near}) came near at step {at}, "
                f"and carrying on would cost one {_steps(len(coming))} on."
            )
            whence = f"Went back {back} and" if gone else "From where it stands it"
        if way is None and stood:
            log.info(
                "Stayed about one spot for %d steps, with no life lost. Went back %s and "
                "made %d tries in %.1f s%s: none got on.",
                stayed,
                back,
                search.tries,
                search.seconds,
                ", all the time a search may take" if search.out_of_time else "",
            )
            self._stood_missed += 1
            # As many in a row for nothing as stop the searches after a life lost
            # (``give_up_after``), counted apart: one kind can be of no use in a game
            # where the other is.
            if self._give_up_after is not None and self._stood_missed >= self._give_up_after:
                self._stood_gave_up = True
                log.info(
                    "Looking for a way on where it stands still found none %d times in a "
                    "row, so the AI stops doing that in this game: here it only costs time.",
                    self._stood_missed,
                )
            return True
        if way is None:
            if not coming and part is None:
                moments.forget()
            # The next search about here begins where this one stopped (T-1042).
            if sought is not None:
                self._sought.remove(sought)
                sought.at = search.stopped_at
                sought.times += 1
                sought.deeper = sought.deeper or search.lapped
                sought.deeper_at = search.deeper_at
            elif where is not None:
                sought = _Sought(where[0], where[1], search.stopped_at, deeper=search.lapped)
            if sought is not None:
                self._sought.append(sought)
                del self._sought[:-MOST_SOUGHT]
            if coming:
                self._ahead_left -= 1
                self._ahead_missed += 1
                # As many in a row for nothing as stop the searches after a life lost
                # (``give_up_after``), counted apart as those at a standstill are.
                done = self._give_up_after is not None and self._ahead_missed >= self._give_up_after
                log.info(
                    "%s %s made %d tries in %.1f s%s: none got past, so it carries on.%s",
                    seen,
                    whence,
                    search.tries,
                    search.seconds,
                    ", all the time a search may take" if search.out_of_time else "",
                    ""
                    if self._ahead_left or done
                    else " It has now looked for nothing as often as a go may before a "
                    "life is lost, and looks ahead no more in this go.",
                )
                tell(search)  # what its changes came to (T-1073)
                if done:
                    self._ahead_gave_up = True
                    self._ahead_left = 0
                    log.info(
                        "Looking for a way past a life it saw going found none %d times in "
                        "a row, so the AI stops looking ahead in this game: here it only "
                        "costs time.",
                        self._ahead_missed,
                    )
                return True
            log.info(
                "Lost a life at step %d. Went back %s and made %d tries in %.1f s%s: "
                "none got past.%s",
                at,
                back,
                search.tries,
                search.seconds,
                ", all the time a search may take" if search.out_of_time else "",
                "" if part is None else " " + self._kept(part, len(trace), space),
            )
            tell(search)  # what its changes came to (T-1073)
            if part is not None:
                # Neither a search for nothing nor a way found: the count that stops
                # going back in a game is left as it is.
                self._parts_kept += 1
                return True
            self._from_start = search.tries > 0 and moment.step == self._first_step
            self._missed += 1
            if self._give_up_after is not None and self._missed >= self._give_up_after:
                self._gave_up = True
                self._ways_left = 0
                times = f"{self._missed} time{'' if self._missed == 1 else 's'}"
                if self._found_past:
                    self._rest = self._rest_next
                    self._rest_next = min(self._rest_next * 2, MOST_REST)
                    log.info(
                        "Going back found no way past %s in a row. It has found ways past "
                        "before in this game, so the AI leaves going back alone for the "
                        "next %d goes and then goes back again.",
                        times,
                        self._rest,
                    )
                else:
                    log.info(
                        "Going back found no way past %s in a row, so the AI stops going "
                        "back in this game: here it only costs time.",
                        times,
                    )
            return True
        if coming:
            self._ahead_missed = 0
            self._ways_ahead_found += 1
        else:
            if stood:
                self._stood_missed = 0
            else:
                self._missed = 0
                self._found_past = True
                self._rest_next = REST_GOES
            self._ways_found += 1
        change = way.change
        self._keep_elsewhere(way, len(trace), stood=stood)
        if where is not None and way.first is None and (way.plain is None or way.lost_at):
            # What got past here is tried first at the next search about here (T-1072),
            # told from the loss it was made before. (The plain way alone is the first
            # try of every search, and a way of two changes is not kept.)
            ahead = (len(trace) if way.plain is None else way.lost_at or 0) - change.at
            if past is not None:
                self._past.remove(past)
            self._past.append(
                _Past(where[0], where[1], Known(change.move, change.hold, ahead, way.plain))
            )
            del self._past[:-MOST_SOUGHT]
        lead = (
            f"Stayed about one spot for {stayed} steps, with no life lost. Went back "
            f"{back} and found a way on at try {way.tries}, after {search.seconds:.1f} s: "
            if stood
            else f"{seen} {whence} found a way past on try {way.tries}, after "
            f"{search.seconds:.1f} s: "
            if coming
            else f"Lost a life at step {at}. Went back {back} and found a way past on try "
            f"{way.tries}, after {search.seconds:.1f} s: "
        )
        held = f"{space[change.move].label} for {change.hold} step{'' if change.hold == 1 else 's'}"
        if way.plain is None and stood:
            how = f"{held} from step {change.at + 1} of what it did from there."
        elif way.plain is None:
            before = len(trace) - change.at
            went = "the life would go" if coming else "the life went"
            how = f"{held}, starting {before} step{'' if before == 1 else 's'} before {went}."
        else:
            # The plain way (T-1012): not what it did, but its best-paid button held.
            how = f"holding {space[way.plain].label} instead of what it did"
            if way.lost_at is None and change.move == way.plain:
                how += "."
            elif way.lost_at is None:
                how += f", with {held} from step {change.at + 1} of that."
            else:
                before = way.lost_at - change.at
                how += (
                    f", with {held}, starting {before} step{'' if before == 1 else 's'} "
                    "before that would lose the life."
                )
        if way.first is not None and search.waited:
            # It waited for an opening (T-1086): let go of everything, then the press.
            first = way.first
            how = (
                f"letting go of everything for {_steps(first.hold)}, starting "
                f"{_steps(len(trace) - first.at)} before "
                + ("the life would go" if coming else "the life went")
                + f", and then {held}. A search about here found nothing before: "
                "something had to be let by first."
            )
        elif way.first is not None and search.borrowed:
            # A way of two changes from another place (T-1085): both, as they were.
            first = way.first
            how = (
                f"{space[first.move].label} for {_steps(first.hold)}, starting "
                f"{_steps(len(trace) - first.at)} before "
                + ("the life would go" if coming else "the life went")
                + f", and {_steps(change.at - first.at)} after that began {held}."
            )
        elif way.first is not None:
            # A way of two changes (T-1059): what is said above is the second, and its
            # steps are counted from the first.
            first = way.first
            ahead = (len(trace) if way.plain is None else way.lost_at or 0) - first.at
            on = change.at - first.at
            how = (
                (
                    ""
                    if way.plain is None
                    else f"holding {space[way.plain].label} instead of what it did, with "
                )
                + f"{space[first.move].label} for {_steps(first.hold)}, starting "
                f"{_steps(ahead)} before "
                + (
                    "that would lose the life"
                    if way.plain is not None
                    else "the life would go"
                    if coming
                    else "the life went"
                )
                + f", and {_steps(on)} after that began {held}. No single change got past "
                "here: the first loses the life later and further on, and the second "
                "gets past from there."
            )
        if search.again:
            how += " That is the change that got past about here before, tried first."
        if search.borrowed:
            how += " That is a way that got past another place, tried first."
        log.info("%s%s", lead, how)
        return True

    def _keep(self) -> bool:
        """A life just went and the go has no watch of the screen (T-1099): go back and
        try other moves until the life is kept. False if the link dropped.

        The search for a way past (:meth:`_seek`) is told a try got past by the
        screen, which takes an AI that is sure which thing on it is itself. Without
        that the game is asked the one thing it can always answer: from a saved
        moment before, with other moves, is the life still there a little past where
        it went (:func:`keep_life`)? The first try that keeps it is played from that
        moment through the ordinary step. With none the game is put back to where it
        was and the go carries on a life down. The loss stands for the learner and
        the count, as it does in every search.

        The newest moment far enough back is tried from first. A game may take
        longer over a life than that moment lies back, and then the life was lost
        before it: where no try from it keeps the life, the one before it is tried
        from, ``KEEP_BACK`` moments in all. The time a search may take is for all of
        them together.
        """
        moments = self._moments
        assert moments is not None
        starts = moments.all_before_loss()[:KEEP_BACK] if self._keeps_left > 0 else ()
        knowledge = self._encoder.knowledge
        lives = [knowledge.get(i) for i in sorted(self._signals.watched or ()) if i in knowledge]
        if not starts or not lives:
            moments.forget()
            return True
        self._keeps_left -= 1
        self._keeps += 1
        self._ways_sought += 1
        at = self._steps
        tries, seconds, out_of_time = 0, 0.0, False
        kept, moment, trace = None, starts[0][0], starts[0][1]
        try:
            fast = self._flat_out() if self._flat_out is not None else nullcontext()
            with fast, app_work.timed("step: search"):
                self._connection.call(lambda a: a.save_state(NOW_SLOT))
                for back, start in enumerate(starts):
                    left = None if self._way_seconds is None else self._way_seconds - seconds
                    if left is not None and left <= 0:
                        out_of_time = True
                        break
                    moment, trace = start
                    kept = keep_life(
                        self._connection,
                        moment.slot,
                        trace,
                        self._agent.space,
                        frames_per_step=self._frames_per_step,
                        lives=lives,
                        carry_on=KEEP_ON,
                        seed=self._keeps * KEEP_BACK + back,
                        seconds=left,
                        **self._clocked,
                    )
                    tries += kept.tries
                    seconds += kept.seconds
                    out_of_time = kept.out_of_time
                    if kept.way is not None or out_of_time:
                        break
                if kept is None or kept.way is None:
                    self._connection.call(lambda a: a.load_state(NOW_SLOT))
                else:
                    self.go_back(moment, then=kept.way)
                    self._way_left = len(kept.way)
                    self._keeping = True
        except EmulatorError:
            self._ended_by = "disconnected"
            self._signals.stop()
            return False
        gone = len(trace)
        back_by = f"{gone} step{'' if gone == 1 else 's'}"
        if kept is None or kept.way is None:
            moments.forget()
            last = kept is not None and kept.tries > 0  # the earliest start was tried
            self._from_start = last and moment.step == self._first_step
            self._keeps_missed += 1
            if self._give_up_after is not None and self._keeps_missed >= self._give_up_after:
                self._keeps_left = 0
                log.info(
                    "Going back found no way to keep the life %d times in a row, so the AI "
                    "leaves it for the rest of this go.",
                    self._keeps_missed,
                )
            log.info(
                "Lost a life at step %d. Went back up to %s and made %d tries with other "
                "moves in %.1f s%s: none kept the life.",
                at,
                back_by,
                tries,
                seconds,
                ", all the time a search may take" if out_of_time else "",
            )
            return True
        self._keeps_missed = 0
        self._ways_found += 1
        before = len(trace) - kept.at
        log.info(
            "Lost a life at step %d. Went back %s and kept the life on try %d, after "
            "%.1f s: other moves from %d step%s before the life went.",
            at,
            back_by,
            tries,
            seconds,
            before,
            "" if before == 1 else "s",
        )
        return True

    def _note_movers(self, now: int) -> None:
        """At a look, the story's step ``now``: whether a thing that moves is in reach
        (T-1086). Steps from a story gone back over are forgotten first."""
        while self._movers_at and self._movers_at[-1] >= now:
            self._movers_at.pop()
        watch = self._watch
        if watch is not None and watch.movers():
            self._movers_at.append(now)

    def _moved_since(self, step: int) -> bool:
        """Whether a thing that moves was in reach at a look from the story's ``step``
        on (T-1086): what a search goes back over had something in it to let by."""
        return any(at >= step for at in self._movers_at)

    def _keep_elsewhere(self, way: Way, did: int, *, stood: bool) -> None:
        """Keep a way found after a life lost or seen coming, to be tried first at the
        next loss anywhere (T-1085): each change told from the loss, ``did`` steps
        into what the search was given, and a way of two changes whole. Newest last,
        at most ``ELSEWHERE``, none twice. Not the plain way's (made to another base)
        nor a standstill's (no loss to tell it from)."""
        if way.plain is not None or stood:
            return
        whole = tuple(
            Known(c.move, c.hold, did - c.at) for c in (way.first, way.change) if c is not None
        )
        if whole in self._elsewhere:
            self._elsewhere.remove(whole)
        self._elsewhere.append(whole)
        del self._elsewhere[:-ELSEWHERE]

    @staticmethod
    def _kept(part: Way, did: int, space: ActionSpace) -> str:
        """What the log says of a part of the way that is kept (T-1060)."""
        change = part.change
        held = f"{space[change.move].label} for {_steps(change.hold)}"
        if part.plain is None:
            what = f"{held}, starting {_steps(did - change.at)} before the life went"
        else:
            what = (
                f"holding {space[part.plain].label} instead of what it did, with {held}, "
                f"starting {_steps((part.lost_at or 0) - change.at)} before that would "
                "lose the life"
            )
        return (
            f"One change got further before it lost the life ({what}), so the AI keeps "
            f"it: it plays that for {_steps(len(part.moves))} and carries on. The life "
            "goes further on, and the search there looks for the rest of the way."
        )

    def _settled(
        self,
        moment: Moment,
        trace: tuple[int, ...],
        lives: list[Variable],
        coming: tuple[int, ...] = (),
    ) -> tuple[Moment, tuple[int, ...], int | None]:
        """From when on the life just lost could no longer be saved (T-1031): the moment
        to search from, what was done since it, and how many of those steps come before
        the loss was settled. None for that where it cannot be told; the moment is then
        the one given.

        A game plays a loss out before its counter drops, and the moment ``LEAD`` steps
        before the counter can lie in that while: every try from it loses the life
        again. :func:`last_chance` asks the game. Where fewer than ``ROOM`` steps come
        before the loss was settled, an older moment is taken, as far as there is one:
        it has as many steps more as lie between the two, and is asked only where
        the newer one had none at all. All of it has the time one search may take.

        A moment that was too late from its first step says of the one before it
        that it is too late from the steps between them on, at the latest: that one
        is asked about the steps before only (T-1032). And an asking the time cuts
        short gives the latest step it knows to be too late. That count is used
        like a sure one, but is no room to rely on: the moment before is taken where
        there is one, which has the steps between them for certain.

        A game takes nearly the same time over every loss, and the runner remembers
        it (T-1033, :attr:`dying_steps`). By that time the moments that would leave
        no room are passed over unasked, as long as an older one is there, and the
        first one asked is given the step the time puts the last chance at as its
        guess. A guess costs a few plays where it is wrong and decides nothing: the
        step found is the same, and where a moment passed over turns out to have
        room after all, the search is from that one, as without the memory.

        ``coming`` is for a life seen going and not yet lost (T-1052): the moves it
        was about to make, up to the step the life would go at. ``trace`` ends with
        them, and so does what is played again from each older moment.
        """
        moments = self._moments
        assert moments is not None
        at, first = self._steps, moments.steps - moment.step
        allowed = self._way_seconds
        began = self._way_now()
        plays = 0
        live: int | None = None
        room = 0  # steps before the settled step that are there for certain
        sure = True
        late = False
        tried = first  # steps of what it did that the last asking played again
        dying = self._dying
        kept = [older for older in reversed(moments.kept) if older.step <= moment.step]
        passed: list[tuple[Moment, tuple[int, ...]]] = []  # not asked, the newest first
        for number, older in enumerate(kept):
            if not isinstance(older.mark, Mark):
                break
            since = moments.since(older.step)
            assert since is not None
            since = since[0], since[1] + coming
            between = len(since[1]) - len(trace)
            if live:
                # The step is known: an older moment only has more steps before it.
                live += between
                room += between
            else:
                # Where the last chance lies if this loss takes the time the others took.
                expected = None if dying is None else len(since[1]) - dying
                # (Only the first moment asked can be passed over: one asked after a
                # moment that was too late has more steps than that one had.)
                if (
                    expected is not None
                    and expected < ROOM
                    and number + 1 < len(kept)
                    and isinstance(kept[number + 1].mark, Mark)
                ):
                    # No room here by that time, and an older moment is there.
                    passed.append((older, since[1]))
                    continue
                # No guess once a moment was too late from its first step: the time
                # remembered was wrong for this loss.
                guess = (
                    expected - 1 if expected is not None and live is None and expected > 1 else None
                )
                tried = len(since[1])
                left = None if allowed is None else allowed - (self._way_now() - began)
                found = (
                    None
                    if left is not None and left <= 0
                    else last_chance(
                        self._connection,
                        older.slot,
                        since[1],
                        self._agent.space,
                        frames_per_step=self._frames_per_step,
                        lives=lives,
                        seconds=left,
                        **self._clocked,
                        # The newer moment was too late from its first step.
                        shut=between if live == 0 else None,
                        partial=True,
                        guess=guess,
                    )
                )
                if found is None:
                    late = allowed is not None and self._way_now() - began >= allowed
                    break
                plays += found.plays
                live, sure = found.live, found.sure
                did = since[1]
                if sure:
                    # A loss that took less time than remembered: a moment passed over
                    # has room after all. The newest that has is the one to search
                    # from, as it would be had each been asked.
                    for newer, less in passed:
                        ahead = len(did) - len(less)
                        if live - ahead >= ROOM:
                            older, since, live = newer, (newer, less), live - ahead
                            break
                room = live if sure else 0
            moment, trace = older, since[1]
            if room >= ROOM:
                break
        took = self._way_now() - began
        gone = moments.steps - moment.step
        what = (
            f"Carrying on from step {at} would cost a life {_steps(len(coming))} on."
            if coming
            else f"Lost a life at step {at}."
        )
        if live and sure:
            # The longest so far, unless this one is shorter by more than a walk from
            # it would cover: then what was remembered was another kind of loss.
            lasted = len(trace) - live
            if dying is None or lasted > dying or lasted < dying - WALK:
                self._dying = lasted
        if live is None and late:
            log.info(
                "%s Finding from when on that was settled took longer "
                "than the time a search may take, so the AI looks for a way past as it did "
                "before.",
                what,
            )
        elif live is None:
            log.info(
                "%s What it did in the %d steps before, played again, "
                "did not lose the life on the same step, so the AI cannot tell from when on "
                "that was settled, and looks for a way past as it did before.",
                what,
                tried,
            )
        elif live == 0 and late:
            log.info(
                "%s That was settled before the moment %d steps back: "
                "nothing pressed since changes it (%d plays, %.1f s to find out). The time a "
                "search may take ran out before the AI could look further back.",
                what,
                gone,
                plays,
                took,
            )
        elif live == 0:
            log.info(
                "%s That was settled before the earliest moment the AI "
                "can go back to, %d steps before: nothing pressed since changes it (%d "
                "plays, %.1f s to find out).",
                what,
                gone,
                plays,
                took,
            )
        elif not sure:
            log.info(
                "%s That was settled at least %d steps before: nothing "
                "pressed from then on changes it (%d plays, %.1f s; the time a search may "
                "take ran out before the AI could find the step). The AI goes back %d "
                "steps%s and tries its changes before then.",
                what,
                len(trace) - live,
                plays,
                took,
                gone,
                f", not {first}," if gone != first else "",
            )
        else:
            log.info(
                "%s That was settled %d steps before: nothing pressed "
                "from then on changes it (%d plays, %.1f s to find out). The AI goes back "
                "%d steps%s and tries its changes before then.",
                what,
                len(trace) - live,
                plays,
                took,
                gone,
                f", not {first}," if gone != first else "",
            )
        return moment, trace, live

    def go_back(self, moment: Moment, then: Sequence[int] = ()) -> State:
        """Put the game back to a saved moment of this go and carry on from there.

        The jump is the app's doing, not the game's: nothing is paid, lost or taken
        for a restart across it. The steps still waiting for their lookahead are
        learned as final first, because the story they belonged to ends here. The
        moves in ``then`` are played next, one a step, through the ordinary step
        (looked at, paid and learned from) without asking the learner. Returns the
        state the go is in again.
        """
        if self._state is None or self._ended_by is not None:
            raise ConfigurationError("There is no go running to put back.")
        moments = self._moments
        if moments is None or not any(kept is moment for kept in moments.kept):
            raise ConfigurationError("That is not a saved moment of this go.")
        size = len(self._agent.space)
        moves = tuple(then)
        for move in moves:
            if isinstance(move, bool) or not isinstance(move, int) or not 0 <= move < size:
                raise ConfigurationError(f"The controls have no move {move!r}.")
        self._connection.call(lambda a: a.load_state(moment.slot))
        self._screen = None
        # From the moment as a try from it plays: nothing held before (T-1110).
        self._last_buttons = frozenset()
        self._observation.expect_jump(back=True)  # nobody's event (T-1004)
        latest = self._observation.observe()
        snapshot = latest.snapshot if latest is not None else self._observation.latest
        # Whatever the jump looked like to the reward and goal services is dropped.
        self._signals.take()
        self._signals.take_setbacks()
        self._signals.take_scores()
        self._flush(self._state, done=True)
        if snapshot is not None:
            self._state = self._encoder.encode(snapshot)
        self._state = self._sighted(self._state, NO_MOVE, fresh=True)
        self._states.add(self._state.key)
        self._same_state = 0
        self._seen = None
        if self._watch is not None:
            if self._unseen_lost:
                self._watch.told(lost=self._unseen_lost)  # no look will come for it now
            if isinstance(moment.mark, Mark):
                self._watch.back_to(moment.mark)
        self._unseen_lost = self._unseen_scored = 0
        self._unseen_pressed = frozenset()
        if self._route is not None:
            self._route.went_back(moments.steps - moment.step)
        # The story's own counts go back with the game; the go's stay (T-1028).
        self._bus.publish(WentBack(moment.step))
        moments.went_back(moment)
        self._stood_at = None  # wherever it stood, the game is somewhere else now (T-1018)
        self._stood_for = 0
        self._stood_spots.clear()
        self._going_until = None
        self._forced = deque(moves)
        self._route_left = 0
        self._pressing = False
        self._times_back += 1
        if self._taught is not None:
            self._taught.put_back()
        # The things in sight are those of that moment again: none of them has been
        # looked ahead for from here (T-1052).
        self._minded.clear()
        return self._state

    def _put_back_falls(self) -> None:
        """Forget the falls the go's start being put back showed late (T-1122)."""
        fell = self._signals.forget_falls()
        if not fell or self._put_back_said:
            return
        self._put_back_said = True
        knowledge = self._encoder.knowledge
        names = [knowledge.get(i).display_name if i in knowledge else i for i in fell]
        log.info(
            "%s fell in the first %d frames after the go's start was put back: that is the "
            "game catching up with being put back, so no life is counted for it.",
            " and ".join(names),
            self._settle_frames,
        )

    def observe_step(self, buttons: Iterable[str], frames: int) -> bool:
        """Learn from a step someone else drove (the child, via the play clock).

        ``buttons`` are what was held and ``frames`` how many frames passed since the
        last step; the action learned is the one in the space that matches the buttons.
        Returns False once the episode is over.
        """
        if self._state is None:
            raise ConfigurationError("Call begin() before observe_step().")
        if self._ended_by is not None:
            return False
        if frames < 1:
            raise ConfigurationError("frames must be at least 1.")
        action = self._agent.space.matches(buttons).index
        self._last_buttons = self._agent.space.buttons_for(action)
        self._last_action = action
        self._woke = False
        self._forced.clear()  # somebody else is playing: no list of moves holds (T-1004)
        self._route_left = 0
        self._pressing = False
        if self._moments is not None:
            self._moments.forget()
        self._bus.publish(ButtonsHeld(self._observation.frame, self._last_buttons, "child"))
        return self._settle(self._state, action, frames, "child")

    @property
    def _settling(self) -> bool:
        return self._restored and self._frames <= self._settle_frames

    def _settle(self, state: State, action: int | None, frames: int, source: str) -> bool:
        """After the frames passed: collect the reward, read the next state, learn."""
        self._frames += frames
        # Putting the game back to the checkpoint may show only a few frames later (an
        # emulator that reads the old memory a step longer): a value that was higher at
        # the last go's end then seems to fall. It is the restore, not a life (T-1122).
        settling = self._settling
        if settling:
            self._put_back_falls()
        lost = self._signals.take_setbacks()
        scored = self._signals.take_scores()
        self._last_scored = scored
        if self._dead_met and lost:
            self._play_went_on()
        elif self._dead_met and scored:
            self._rose_after_dead = True
        if lost:
            self._setbacks += lost
            if self._first_setback_step is None:
                self._first_setback_step = self._steps + 1  # this step, 1-based (T-934)
            if self._deaths is not None:  # the sight a lookahead before the loss (T-968)
                before = self._pending[0][0] if self._pending else state
                for _ in range(lost):
                    self._deaths.death(before)
        if self._deaths is not None:
            self._deaths.step(state)
        if self._watch is not None:
            # The watch looks every few steps but lives go on any step: what happened
            # since its last look is told with the next one (T-988; it used to be dropped).
            self._unseen_lost += lost
            self._unseen_scored += scored
            if self._seen is not None:
                self._last_seen = self._seen
                self._look_for_a_menu(self._seen)
                # The memory read with this screen goes with it (T-1020): the watch
                # finds in it the game's own count of where its camera is.
                read = self._observation.latest
                with app_work.timed("step: look"):
                    self._watch.look(
                        self._seen,
                        lost=self._unseen_lost,
                        scored=self._unseen_scored,
                        memory=read.regions if read is not None else None,
                        pressed=self._unseen_pressed,
                        held=self._last_buttons,
                        step=self._steps,
                    )
                self._unseen_lost = self._unseen_scored = 0
                self._unseen_pressed = frozenset()
                # New ground the look found is paid before this step's reward is
                # collected, so it lands in the step that got there (T-993).
                steps = self._watch.take_new_ground()
                again = self._watch.take_ground_again()  # walked before a going back
                if steps or again:
                    self._bus.publish(
                        GroundCovered(
                            self._observation.frame,
                            steps,
                            again,
                            self._watch.scrolls,  # one screen or more (T-1144)
                        )
                    )
                if self._stand_after and self._moments is not None and self._ways_per_go:
                    self._note_place(steps)
                if self._moments is not None:
                    self._note_movers(self._moments.steps)
        self._stood_for += 1
        reward, resets = self._signals.take()
        if reward > 0:
            self._unpaid = 0
            self._press_next = 0
            self._pressing = False
            if action is not None:
                for name in self._agent.space.buttons_for(action):
                    self._paid[name] = self._paid.get(name, 0.0) + reward
                    self._paid_steps[name] = self._paid_steps.get(name, 0) + 1
        else:
            self._unpaid += 1
        self._seen = None
        self._last_state = state
        self._last_reward = reward
        # Putting the game back to the checkpoint looks like a restart to the engine, and
        # it may only notice a few frames later: a "reset" that soon after a restore is
        # the restore itself, not the game starting over.
        if settling:
            resets = 0
        snapshot = self._observation.latest
        with app_work.timed("step: encode"):
            next_state = self._encoder.encode(snapshot) if snapshot is not None else state
            next_state = self._sighted(next_state, NO_MOVE if action is None else action)
        done = resets > 0
        with app_work.timed("step: learn"):
            if action is None or self._practises:
                # An unstick step is nobody's lesson (T-963), and one of practice is
                # not the brain's (T-1262).
                self._flush(state, done=False)
            else:
                self._learn(state, action, reward, next_state, done)
                if self._on_learned is not None:
                    self._on_learned(Transition(state, action, reward, next_state, done, source))
        self._reward += reward
        self._steps += 1
        self._played_frames += self._frames_per_step
        if reward > 0:
            self._paid_at = self.own_steps
        if self._way_out is not None and snapshot is not None:
            score = self._way_out.score
            if score is not None:
                self._way_out.saw(self.own_steps, score.decode(snapshot))
        if self._route is not None:
            # What the story has been paid so far (T-1015): the person's rewards, so
            # the way remembered is the best go by what they pay for.
            self._rows_gone()
            # After a going back the go is paid nothing for what it gets a second
            # time; the same moves played straight would be, and that is what the
            # story is held to be worth (T-1028).
            told = self._signals.again
            paid = self._route.counted + reward + sum(amount for _, amount in told)
            parts = _with(self._signals.parts, told)  # what paid this step (T-1027)
            if self._woke:
                self._route.woke(paid, parts)  # a wake press, played again (T-1123)
            else:
                self._route.did(action if source == "ai" else None, paid, parts)
        if action is not None:
            self._actions_seen.add(action)
        if len(self._fingerprint) < FINGERPRINT_STEPS:
            self._fingerprint.append(next_state.key)
        self._same_state = self._same_state + 1 if next_state == state else 0
        if not self._same_state:
            self._pressed_stuck = False
        self._state = next_state
        self._states.add(next_state.key)
        if done:
            # A life lost that also reads as the game starting over (it put the player
            # back at the start) ended the go before it could go back (T-1013). Where a
            # search can follow, the end waits for it: step() ends the go if none is found.
            if (
                lost
                and source == "ai"
                and self.own_steps < self._max_steps
                and self._way_back() is not None
            ):
                self._held_reset = True
            else:
                self._ended_by = self._restart
        elif self.own_steps >= self._max_steps and not (self._way_left and self._forced):
            # The steps of the way it remembers are not the go's own (T-1015): a long way
            # would leave a go no steps to get any further in. And a way a search has
            # just found is played to its end first (T-1018): a go that ran out part of
            # the way through it had gone back over ground it was paid for and ended
            # short of it again, so nothing of the way was remembered and the next go
            # did the same, search and all.
            self._ended_by = "max_steps"
        elif (
            self._gain_within is not None
            and self.own_steps - self._paid_at >= self._gain_within
            and not (self._way_left and self._forced)
        ):
            # A go that lasts until the game is over (T-1044). A game that is over
            # pays nothing more, whether or not it says so by starting over: on a
            # dead screen a press can move a value for good, and then nothing here
            # ever counted as standing still. A way a search has just found is played
            # to its end first, as for the timer.
            self._ended_by = "no_gain"
            if self._dead_met:
                self._ask_given_up()
        if self._ended_by is not None:
            self._signals.stop()
            return False
        return True

    @property
    def _restart(self) -> str:
        """How a go that ends by the game starting over ended: "game_over" where a count
        of lives running out was all that said so (T-1050), else "reset"."""
        return "game_over" if self._signals.over else "reset"

    def _penalised(self) -> frozenset[str]:
        return self._watched_setbacks() if self._watched_setbacks is not None else frozenset()

    def _follow_deaths(self) -> None:
        """Choose again what lives lost are counted on when the knowledge or the
        person's penalties changed since the last choice (T-1114).

        The rewards' "Losing a life" follows the AI's best guess the moment it
        changes; a go that kept what it chose at its start was charged 16 lives
        while it counted 2 (Batman on Boss's PC), and went on counting on a guess
        dropped as a timer. Lives already counted stay counted.
        """
        knowledge = self._encoder.knowledge
        if self._deaths_from != (knowledge.version, self._penalised()):
            self._watch_deaths(knowledge)

    def _watch_deaths(self, knowledge: Knowledge) -> None:
        """Count this go's deaths on the values the person penalises, else the AI's best
        life and health guesses (T-940, T-964); the log names them when they change."""
        asked = self._penalised()
        self._deaths_from = (knowledge.version, asked)
        yours = frozenset(i for i in asked if i in knowledge)
        if yours:
            ids = yours
        else:
            best = (knowledge.best(VariableKind.LIVES), knowledge.best(VariableKind.HEALTH))
            ids = frozenset(v.id for v in best if v is not None)
        if yours:
            self._counted_on = {}  # the person's choice: nothing of the AI's gives way
            gave_way = []
        else:
            gave_way = self._gave_way(knowledge)
            # The marks are this choice's own: they are no reason to choose again.
            self._deaths_from = (knowledge.version, asked)
        self._signals.watch_setbacks(ids)
        # The game being over is read from the same values, health left out: that is
        # filled up again in play (T-1050).
        counted = sorted((knowledge.get(i) for i in ids), key=lambda v: (v.region, v.offset))
        self._signals.watch_lives(
            {v.id: _named(v) for v in counted if v.kind is not VariableKind.HEALTH},
            guessed=not yours,
        )
        if ids == self._watched_last:
            return
        self._watched_last = ids
        if not ids:
            log.info("Lives lost are not counted: the AI has no life count or health guess yet.")
            return
        names = ", ".join(_named(v) for v in counted)
        log.info(
            "Lives lost are counted on %s, %s.",
            names,
            "which your reward penalises"
            if yours
            else "the AI's best life count and health guesses",
        )
        for line in gave_way:
            log.info("%s", line)

    def _gave_way(self, knowledge: Knowledge) -> list[str]:
        """Which of the AI's own guesses that lives or health were counted on gave way
        to another now, and why, a line each (T-1173); notes the ones counted on now."""
        lines = []
        for kind in (VariableKind.LIVES, VariableKind.HEALTH):
            new = knowledge.best(kind)
            was = self._counted_on.pop(kind, None)
            if new is None:
                continue
            self._counted_on[kind] = (new.id, _named(new))
            if was is None or was[0] == new.id:
                knowledge.count_on(new.id)
                continue
            old = knowledge.get(was[0]) if was[0] in knowledge else None
            if old is None:
                why = "the AI no longer has that guess"
            elif old.rejected:
                why = "that guess was dropped"
            elif old.kind is not kind:
                why = f"the AI now takes that for {old.kind.label.lower()}"
            else:
                why = why_ahead(new, old)
            lines.append(f"{_named(new)} takes the place of {was[1]}: {why}.")
            # Marked once the reason is worded: it keeps its place against one no
            # better from here (T-1174).
            knowledge.count_on(new.id)
        return lines

    # ------------------------------------------------------------ learning (T-963)

    def _learn(
        self, state: State, action: int, reward: float, next_state: State, done: bool
    ) -> None:
        """Queue the step; learn the oldest queued step once the lookahead is full.

        Each step is learned from the discounted sum of the rewards of the steps
        queued after it and the situation after them, so credit travels the whole
        lookahead in one pass. A reset settles every queued step as final.
        """
        self._pending.append((state, action, reward))
        if done:
            self._flush(next_state, done=True)
        elif len(self._pending) >= self._lookahead or self._gamma() is None:
            self._learn_oldest(next_state, done=False)

    def _flush(self, next_state: State, *, done: bool) -> None:
        while self._pending:
            self._learn_oldest(next_state, done=done)

    def _learn_oldest(self, next_state: State, *, done: bool) -> None:
        gamma = self._gamma()
        spanned = len(self._pending) if gamma is not None else 1
        total, weight = 0.0, 1.0
        for _, _, reward in list(self._pending)[:spanned]:
            total += weight * reward
            weight *= gamma if gamma is not None else 1.0
        state, action, _ = self._pending.popleft()
        self._agent.learn(state, action, total, next_state, done, steps=spanned)

    def _gamma(self) -> float | None:
        """The agent's discount, or None for one that learns no returns (a race's player)."""
        settings = getattr(self._agent, "settings", None)
        return settings.gamma if isinstance(settings, Settings) else None

    def finish(self, *, ended_by: str | None = None) -> EpisodeResult:
        """Release the buttons, count the episode, and report."""
        if self._state is None:
            raise ConfigurationError("No episode to finish.")
        if self._ended_by is None:
            self._ended_by = ended_by or "stopped"
        if self._dead_met and (self._ended_by == "stuck" or self._no_play_since):
            assert self._dead_screens is not None
            self._dead_screens.told(over=True)
        self._signals.stop()
        if self._connection.is_connected:
            try:
                self._connection.call(lambda a: a.set_input([]))
                self._observation.record_input([], "ai")
            except EmulatorError:
                pass  # the connection service reports link loss
        if self._watch is not None and self._unseen_lost:
            # A life that went on the go's last step, after the last look (T-988).
            self._watch.told(lost=self._unseen_lost)
        self._unseen_lost = self._unseen_scored = 0
        if self._pending:  # the go ended without a reset: the last steps bootstrap on (T-963)
            assert self._state is not None
            self._flush(self._state, done=False)
        self._agent.end_episode(self._reward)  # exploring follows results (T-932)
        if self._taught is not None:
            with app_work.timed("go: learn from lessons"):
                self._taught.end_go()  # (T-1246)
        self._last_buttons = frozenset()
        if self._route is not None:
            self._rows_gone()
            had, worth = len(self._route.moves), self._route.paid
            better = self._route.end()
            if self._route.restored and self._route.earlier:
                # The cut for the same go over again was a trial, and did no better.
                log.info(
                    "The AI left the way it remembers before its end and did no better "
                    "than with all of it. So it takes that way back: %d step%s worth "
                    "%.1f points, in place of the %d it began this go with.",
                    self._route.restored,
                    "" if self._route.restored == 1 else "s",
                    self._route.paid,
                    self._remembered,
                )
            elif self._route.restored:
                # The cut for a lost life was a trial, and it did no better (T-1168).
                log.info(
                    "The AI came at the place where a life went from further back and did "
                    "no better than the way it had before. So it takes that way back: "
                    "%d step%s worth %.1f points, in place of the %d it began this go "
                    "with, and its next go begins by playing all of it.",
                    self._route.restored,
                    "" if self._route.restored == 1 else "s",
                    self._route.paid,
                    self._remembered,
                )
            if self._route.let_stand:
                # Taken back time after time, and no go did better with it (T-1178).
                log.info(
                    "The AI has taken the way it remembered back %d times running, and no "
                    "go since did better with it. So this time the other way stands, "
                    "though it was paid less: it now remembers %d step%s worth %.1f "
                    "points, and its next go plays on from there.",
                    BACKS_MOST,
                    self._route.let_stand,
                    "" if self._route.let_stand == 1 else "s",
                    self._route.paid,
                )
            if self._route.unplayed:
                # The same go over and over, held against a figure none plays for
                # any more (T-1167).
                log.info(
                    "Two goes running the AI left the way it remembers at the same step "
                    "and ended the same, paid less than the %.1f points the way was "
                    "remembered for. The %d step%s of it that it no longer plays are "
                    "dropped, and the way is held to what it is paid now.",
                    worth,
                    self._route.unplayed,
                    "" if self._route.unplayed == 1 else "s",
                )
            if self._route.again_cut:
                # The whole way and nothing more, go after go (T-1177).
                log.info(
                    "Two goes running the AI played all of the way it remembers, did no "
                    "better after it and ended after the same number of steps. Its next "
                    "go leaves the way %d step%s before its end and plays on from there "
                    "itself; the way as it was is kept, and taken back if that does no "
                    "better.",
                    self._route.again_cut,
                    "" if self._route.again_cut == 1 else "s",
                )
            if better:
                log.info(
                    "The AI did better than the way it remembered: it now remembers %d steps "
                    "from the start, and its next go begins by playing them again.",
                    len(self._route.moves),
                )
            elif self._route.shortened and self._route.moves:
                log.info(
                    "Played again, the way the AI remembers was paid less than the %.1f "
                    "points it was remembered for: something that paid for it then pays no "
                    "longer. It now remembers %d step%s of it instead of %d, up to where it "
                    "was paid the most this time (%.1f points).",
                    worth,
                    len(self._route.moves),
                    "" if len(self._route.moves) == 1 else "s",
                    had,
                    self._route.paid,
                )
            elif self._route.shortened:
                log.info(
                    "Played again, the way the AI remembers was paid nothing (it was "
                    "remembered for %.1f points): what paid for it then pays no longer. "
                    "The AI forgets that way, and its next go begins without one.",
                    worth,
                )
            if (
                self._ended_by == "stuck"
                and self._remembered
                and self._play_seeker is not None
                and self._route.moves
            ):
                # The go played the way and the game then stood still, while the AI was
                # still looking for itself (T-1124): the way leads to a dead end on a
                # menu, not to play (T-1137). On Boss's Batman presses into the password
                # screen were remembered, and every go played them back into it.
                self._route.forget()
                log.info(
                    "The AI played the %d steps it remembers and the game then stood still, "
                    "before it ever saw itself on the screen: that way leads to a dead end "
                    "(a menu, most likely), not to play. It forgets the way, and its next go "
                    "tries afresh from the start.",
                    self._remembered,
                )
        result = EpisodeResult(
            self._steps,
            self._frames,
            self._reward,
            self._ended_by,
            len(self._states),
            self._signals.completed,
            self._signals.earned,
            self._setbacks,
            self._first_setback_step,
            self._ways_sought,
            self._ways_found,
            self._pressed_on,
            self._remembered,
            self._ways_stood,
            self._ways_ahead,
            self._ways_ahead_found,
            self._parts_kept,
            self._own,
            # The way's steps played, not the step drawn (T-1187): a go can end, or a
            # wake press stop the way, before the brain was to take over.
            self._from_memory if self._handover else 0,
            self._own_played,
            self._aimed_steps,
            self._scored,
            self._scored_after_aimed,
            self._lined_steps,
            self._taught.lessons if self._taught is not None else 0,
            self._taught_steps,
            self._shown_steps,
        )
        self._state = None
        return result

    def run_episode(self) -> EpisodeResult:
        self.begin()
        while self.step():
            pass
        return self.finish()


__all__ = [
    "BACK_FOR",
    "DEFAULT_FRAMES_PER_STEP",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_SETTLE_FRAMES",
    "ELSEWHERE",
    "FALL_ON",
    "FIRE_EVERY",
    "FIRE_WAIT_MOST",
    "HELD_AT",
    "KILL_SOON",
    "LOOKAHEAD_STEPS",
    "MOST_REST",
    "MOST_SOUGHT",
    "NOW_SLOT",
    "PRESS_FOR",
    "REST_GOES",
    "RISE_BACK",
    "RISE_MOST",
    "ROOM",
    "Earning",
    "EpisodeResult",
    "EpisodeRunner",
    "EpisodeSignals",
    "describe_earned",
]
