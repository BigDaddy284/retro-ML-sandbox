"""Training service: modes, start / pause / stop, and the history of goes.

DESIGN.md §8 gives the child three modes. In *independent* and *guided* mode
the AI plays (guided only differs in what the child may touch meanwhile); in
*manual* mode the child plays and the AI learns from the demonstration. §9
asks for live and background training: the service is step-driven, so a
GUI timer can step it at game speed (LIVE) or as fast as it can (FAST), and a
script can call :meth:`TrainingService.train` with no GUI at all.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import random
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import numpy as np

from retro_ai_lab.core import ConfigurationError, EmulatorError, UnsupportedCapabilityError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.core.types import Button, Frame
from retro_ai_lab.core.worklog import app_work
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.demonstrations import CHILD, Demonstrations
from retro_ai_lab.learning.greedy import GreedyPlayer
from retro_ai_lab.learning.learner import (
    AUTO,
    Q_TABLE,
    Decision,
    Learner,
    algorithm_choices,
    describe_algorithm,
    make_learner,
)
from retro_ai_lab.learning.policy import Policy
from retro_ai_lab.learning.promotion import carries_over, convert, promote
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.learning.qlearning import QLearningAgent, Settings
from retro_ai_lab.learning.replay import Transition
from retro_ai_lab.learning.skills import SkillsLearner
from retro_ai_lab.learning.state import FINE_STEP, State, StateEncoder, bucket_span, part_name
from retro_ai_lab.observation.memory import MemoryCapture
from retro_ai_lab.rewards.exploitation import ExploitWarning
from retro_ai_lab.rewards.goals import Goal
from retro_ai_lab.rewards.model import RewardProfile
from retro_ai_lab.services.connection import (
    ConnectionService,
    EmulatorConnected,
    EmulatorDisconnected,
)
from retro_ai_lab.services.discovery import DiscoveryService, game_id_for
from retro_ai_lab.services.experiments import ExperimentHarness
from retro_ai_lab.services.goals import GoalService
from retro_ai_lab.services.observer import MemoryObserved, ObservationService
from retro_ai_lab.services.rewards import RewardService
from retro_ai_lab.storage.brains import BrainStore
from retro_ai_lab.storage.ways import WayStore
from retro_ai_lab.training.before_play import BeforePlay
from retro_ai_lab.training.brain import Brain
from retro_ai_lab.training.curve import (
    DEFAULT_WINDOW,
    LearningCurve,
    describe_handover,
    describe_own,
    describe_survival,
)
from retro_ai_lab.training.dead_screens import DeadScreens
from retro_ai_lab.training.deaths import DeathWatch
from retro_ai_lab.training.diagonals import Diagonals
from retro_ai_lab.training.episode import (
    DEFAULT_FRAMES_PER_STEP,
    DEFAULT_MAX_STEPS,
    DEFAULT_UNSTICK_AFTER,
    LOOKAHEAD_STEPS,
    STAND_AFTER,
    EpisodeResult,
    EpisodeRunner,
    describe_earned,
)
from retro_ai_lab.training.held import Holding
from retro_ai_lab.training.idle import Idle
from retro_ai_lab.training.insights import (
    BehaviourChange,
    Experiment,
    compare_policies,
    policy_of,
    suggest_experiments,
)
from retro_ai_lab.training.moments import Moments
from retro_ai_lab.training.practice import Practice, grey
from retro_ai_lab.training.records import EpisodeRecord, Mode, Speed, Status
from retro_ai_lab.training.route import STALE_AFTER, Route
from retro_ai_lab.training.shooting import FireAnswers, FiringLines
from retro_ai_lab.training.taught import Taught
from retro_ai_lab.training.vision import DEFAULT_LOOK_EVERY, ScreenWatch
from retro_ai_lab.training.way_out import WayOut
from retro_ai_lab.training.whereabouts import Whereabouts
from retro_ai_lab.understanding.knowledge import Confidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.player import PlayerFinding, find_player_in_game
from retro_ai_lab.understanding.wakeup import find_wake_button, inputs_matter, probe_inputs

CHECKPOINT_SLOT = "training"
# Two goes this long with the same states although the AI pressed different buttons
# mean the game is not listening (a title-screen demo); then it goes looking for the
# button that gets the game going (T-844).
IDENTICAL_GO_STEPS = 8
# Goes ended by a reset this early, this many times in a row, blaming the same values,
# mean those values cycle back to their start on their own (T-845; the window was 3
# steps until T-867, when two flags ended 88 goes of 7 to 80 steps in a row).
RESET_SUSPECT_STEPS = 120
RESET_SUSPECT_GOES = 3
# Goes that restart from the checkpoint and lose their first life this early, this many
# goes in a row at the same step (give or take the slack), may start from a spot that loses
# it by itself: the checkpoint landed in a dying moment (T-961; the user's log lost one at
# step 32 in 177 of 179 goes, whatever the AI pressed). The game is then stepped from the
# checkpoint holding nothing; a loss seen that way moves the goes' start past it, to where
# the AI's buttons matter again, checked every DOOMED_LISTEN_STEPS steps, DOOMED_LISTEN_MOST
# times at most. A loss holding nothing is not yet the game's doing: a player who stands
# still is what many games punish (T-965; the user's log moved the start 14 times in 25
# minutes, 60 steps at a time, past a loss a standing player had every 60 steps). So the
# same steps are run again holding each of the AI's buttons in turn, and only a loss that
# comes whatever is held moves the start; one a held button avoids is the AI's to learn
# around. The start is moved at most DOOMED_MOVES_MOST times from one checkpoint: a game
# that takes a life again and again whatever is held is not escaped by moving on.
DOOMED_START_STEPS = 75
DOOMED_GOES = 3
DOOMED_STEP_SLACK = 2
DOOMED_LISTEN_STEPS = 8
DOOMED_LISTEN_MOST = 20
DOOMED_MOVES_MOST = 3
log = logging.getLogger(__name__)

DEAF_TRIES = 3  # searches for a wake button before training stops (T-852)
DEAF_WAIT = 300  # frames the game runs between those searches (an intro may be playing)
NOT_LISTENING = (
    "The game is ignoring the AI and no button gets it going. Get the game going "
    "yourself, or pin a spot inside it, then press Start again."
)
FAST_SPEED = 64.0  # EmuHawk's client.speedmode tops out at 6400% (T-836)
PRACTISE_SLOT = "practise"  # the save-state slot of the spot the child pinned (T-508)
ASKED_SLOT = "asked"  # where the game was when it was asked whether its start listens (T-1100)
RACE_SLOT = "race"  # where the game was when a race was started (T-1256)
PLAY_SLOT = "play"  # where a go found the AI on the screen, to start the goes from (T-1124)
# Where nothing on the screen moves with the AI's buttons at the start (a title), it
# presses each button once and lets the game run on, looking for itself after these
# steps (T-1139): a title's menu and a stage's card come between a press and play.
WAY_IN_WAITS = (30, 120, 240)
# What found after one press is taken for play: something that answers to this many
# buttons. A menu's cursor answers to the two directions of its row or column (and a
# confirm button at most); a player to its directions and its action buttons.
WAY_IN_BUTTONS = 3
# Looks, 4 steps apart, for a player already known where the goes start (T-1208): a
# fade, a card or a flicker hides it for a moment; a menu does not show it at all.
IN_SIGHT_LOOKS = 8
# Where no single press leads into play, the new screens the presses led to that are
# pressed from again (T-1140): a black screen before a title, a title before a menu.
WAY_IN_DEEPER = 3
WAY_FORMAT = 1  # of the file a remembered way is written down in (T-1064)


def _digests(regions: Mapping[str, bytes]) -> dict[str, str]:
    """A digest of each region of a game's memory: what a saved spot is told by."""
    return {
        name: hashlib.blake2b(data, digest_size=16).hexdigest()
        for name, data in sorted(regions.items())
    }


def _screen_key(frame: Frame | None) -> bytes:
    """A short key that two identical pictures share (T-1140); no picture, a key of its
    own each time (never the same as one seen)."""
    if frame is None:
        return os.urandom(16)
    return hashlib.blake2b(frame.pixels, digest_size=16).digest()


def _changed_share(shown: Frame | None, alone: Frame | None) -> float:
    """The share of the picture a press and a wait led to that differs from the picture
    waiting alone as long showed (T-1158): what the press changed, and not what the
    game came to by itself. Pictures of different sizes differ wholly; with a picture
    missing nothing is known, and nothing is said to have changed."""
    if shown is None or alone is None:
        return 0.0
    if (shown.width, shown.height, shown.channels) != (alone.width, alone.height, alone.channels):
        return 1.0
    a = np.frombuffer(shown.pixels, dtype=np.uint8).reshape(-1, shown.channels)
    b = np.frombuffer(alone.pixels, dtype=np.uint8).reshape(-1, alone.channels)
    return float(np.any(a != b, axis=1).mean())


def _plays(best: tuple[PlayerFinding, object] | None) -> bool:
    """Whether what was found after the presses answers to enough buttons to be play."""
    return best is not None and len(best[0].buttons) >= WAY_IN_BUTTONS


def _sure_of_its_looks(finding: PlayerFinding) -> bool:
    """Fairly sure it is the AI, and it knows its colours."""
    return finding.confidence >= Confidence.MEDIUM and finding.colours is not None


def _same_moves(written: object, space: ActionSpace) -> bool:
    """Are the moves a way was written with the AI's moves now: as many, and each the
    same buttons? The buttons of a move are a set, written in no order that lasts
    from one run of the app to the next."""
    if not isinstance(written, list) or len(written) != len(space):
        return False
    for index, buttons in enumerate(written):
        if not isinstance(buttons, list) or any(not isinstance(b, str) for b in buttons):
            return False
        if frozenset(buttons) != space.buttons_for(index):
            return False
    return True


def way_slot(game_id: str) -> str:
    """The save-state slot of the game's own in which the spot its goes start from is
    kept (T-1064). The checkpoint's slot is one for every game, and the next game's
    Start saves over it; a way written down needs its start to stay."""
    return "way_" + hashlib.sha1(game_id.encode("utf-8")).hexdigest()[:12]


# At a life lost the AI goes back to a moment saved a little earlier and tries small
# changes to what it did until one gets past (T-1009). The moments of a go are kept
# in these slots; the numbers are the prototype's.
BACK_SLOTS = ("back0", "back1", "back2", "back3", "back4", "back5")
WAYS_PER_GO = 3  # searches a go may make
# How much of the game's time going back may take, as a share of what the goes played
# (T-1233). Without it the searches took 77 to 85% of an hour of the free console game.
SEARCH_SHARE = 1.0
WAY_SECONDS = 15.0  # the longest a search may hold a step up, on any machine
# Times a go may go back by the life count alone, where the AI is not sure which
# thing on the screen is itself (T-1099). Such a search is two dozen short plays at
# the most, so a go may make many: on the real game it was tried on, a go lost a
# life twenty times and kept eighteen of them.
KEEPS_PER_GO = 30
# One go in so many is the AI's own in the app: nothing remembered, no going back
# (T-1180), so how well it plays by itself is seen apart from the way it remembers.
OWN_EVERY = 5
WHOLE_GOES = 5  # goes of practice at the start of a session that are whole (T-1265)
WHOLE_GO_EVERY = 20  # and one in so many after them
GIVE_UP_AFTER = 8  # searches in a row for nothing before it stops going back in a game
# Steps a go may be paid nothing before it presses on with its best-paid button, where
# it goes back (T-1011): one short of the unchanged steps that end a go as stuck.
PRESS_AFTER = 24
# The most a go that lasts until the game is over may last (T-1044): 30 minutes of
# console time, at 60 frames a second. A game may pay a little for ever.
UNTIL_OVER_MOST_FRAMES = 108_000
DEFAULT_HISTORY = 200
DEFAULT_PROMOTE_AT = 1000  # known situations before an "auto" brain moves to a network


@dataclass(frozen=True, slots=True)
class TrainingStateChanged:
    status: Status
    mode: Mode
    reason: str


@dataclass(frozen=True, slots=True)
class EpisodeFinished:
    record: EpisodeRecord


@dataclass(frozen=True, slots=True)
class TrainingStepped:
    """One step happened: what was pressed and, for the AI's own moves, why."""

    frame: int
    buttons: frozenset[str]
    decision: Decision | None  # None when the child played or Start was pressed to unstick
    step: int = 0  # the step's number within the go (1-based)
    reward: float = 0.0  # what the step collected
    situation: str = ""  # the state key the move was chosen in


F = TypeVar("F", bound=Callable[..., Any])


def _locked(method: F) -> F:
    """Run ``method`` under the service's lock (T-903).

    The Learning panel steps the AI on a worker thread while the person's
    buttons (Stop, Pause, a mode change) arrive on the GUI thread; each of
    those waits for the step in flight instead of changing the go under it.
    The lock is re-entrant, so a step that records a go and saves the brain
    takes it again freely.
    """

    @wraps(method)
    def inside(self: TrainingService, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return inside  # type: ignore[return-value]


class TrainingService:
    def __init__(
        self,
        connection: ConnectionService,
        observation: ObservationService,
        discovery: DiscoveryService,
        bus: EventBus,
        *,
        frames_per_step: int = DEFAULT_FRAMES_PER_STEP,
        max_steps: int = DEFAULT_MAX_STEPS,
        history: int = DEFAULT_HISTORY,
        checkpoint: bool = True,
        unstick_after: int | None = DEFAULT_UNSTICK_AFTER,
        settings: Settings | None = None,
        seed: int | None = None,
        store: BrainStore | None = None,
        algorithm: str = AUTO,
        promote_at: int = DEFAULT_PROMOTE_AT,
        goals: GoalService | None = None,
        lookahead: int = LOOKAHEAD_STEPS,
        rewards: RewardService | None = None,
        ways_per_go: int = WAYS_PER_GO,
        search_share: float | None = SEARCH_SHARE,
        way_seconds: float | None = WAY_SECONDS,
        way_clock: Callable[[], float] | None = None,
        remember: bool = True,
        stand_after: int = STAND_AFTER,
        look_ahead: bool = False,
        ways: WayStore | None = None,
        keeps_per_go: int = 0,
        own_every: int = 0,
        ask_before_waking: bool = False,
        practise: bool = False,
    ) -> None:
        _check_algorithm(algorithm)
        if not isinstance(remember, bool):
            raise ConfigurationError("remember must be True or False.")
        if not isinstance(look_ahead, bool):
            raise ConfigurationError("look_ahead must be True or False.")
        if not isinstance(practise, bool):
            raise ConfigurationError("practise must be True or False.")
        if not isinstance(ask_before_waking, bool):
            raise ConfigurationError("ask_before_waking must be True or False.")
        if isinstance(ways_per_go, bool) or not isinstance(ways_per_go, int) or ways_per_go < 0:
            raise ConfigurationError("ways_per_go must be a whole number, 0 or more.")
        if search_share is not None and (
            isinstance(search_share, bool)
            or not isinstance(search_share, (int, float))
            or not search_share >= 0
        ):
            raise ConfigurationError("search_share must be 0 or more (or None).")
        if isinstance(keeps_per_go, bool) or not isinstance(keeps_per_go, int) or keeps_per_go < 0:
            raise ConfigurationError("keeps_per_go must be a whole number, 0 or more.")
        if (
            isinstance(own_every, bool)
            or not isinstance(own_every, int)
            or own_every < 0
            or own_every == 1
        ):
            raise ConfigurationError("own_every must be 0 or a whole number of at least 2.")
        if isinstance(stand_after, bool) or not isinstance(stand_after, int) or stand_after < 0:
            raise ConfigurationError("stand_after must be a whole number, 0 or more.")
        if way_seconds is not None and (
            isinstance(way_seconds, bool)
            or not isinstance(way_seconds, (int, float))
            or not way_seconds > 0
        ):
            raise ConfigurationError("way_seconds must be a number above 0 (or None).")
        if way_clock is not None and not callable(way_clock):
            raise ConfigurationError("way_clock must give the time when called.")
        if lookahead < 1:
            raise ConfigurationError("lookahead must be at least 1.")
        if promote_at < 1:
            raise ConfigurationError("promote_at must be at least 1.")
        if frames_per_step < 1:
            raise ConfigurationError("frames_per_step must be at least 1.")
        if max_steps < 1:
            raise ConfigurationError("max_steps must be at least 1.")
        if history < 1:
            raise ConfigurationError("history must keep at least one go.")
        self._connection = connection
        self._observation = observation
        self._discovery = discovery
        self._bus = bus
        self._frames_per_step = frames_per_step
        self._max_steps = max_steps
        self._lookahead = lookahead  # steps a return spans when the AI learns (T-963)
        self._search_share = search_share
        self._ways_per_go = ways_per_go  # going back for a way past a life lost (T-1009)
        self._way_seconds = way_seconds
        self._way_clock = way_clock  # what going back is timed on, None for real time (T-1084)
        self._remember = remember  # begin each go with the best way played (T-1015)
        # Going back where a go stays about one spot with no life lost (T-1018); 0 never.
        self._stand_after = stand_after
        # Looking ahead when a thing of a kind that has cost a life comes near (T-1052).
        # The app asks for it; a service made without saying so trains as before.
        self._look_ahead = look_ahead
        # Going back by the life count alone where the AI has not found itself on the
        # screen (T-1099). The app asks for it too; without, a service trains as before.
        self._keeps_per_go = keeps_per_go
        self._own_every = own_every  # one go in so many is the brain's alone (T-1180)
        self._handover_dice = random.Random(seed)  # where a go is handed over (T-1185)
        self._said_stale = False  # the log has said the way is stale (T-1185)
        self._can_save = False  # the console has save states
        self._holding = Holding()  # the game's answers about holding buttons (T-1112)
        self._idle = Idle()  # and which buttons do nothing (T-1231)
        self._dead_screens = DeadScreens()  # what came after its dead screens (T-1238)
        self._diagonals = Diagonals()  # its answers about two directions together (T-1194)
        self._shooting = FireAnswers()  # and about what its buttons fire (T-1213)
        self._where = Whereabouts()  # and where on the screen the player is (T-1240)
        self._before_play: BeforePlay | None = None  # the screens before play (T-1216)
        # Where the way, played as it is, ends the game: its moves then, and the step
        # (T-1201). Handovers are drawn before it while the way is the same.
        self._way_over: tuple[tuple[int, ...], int] | None = None
        # Before anything is pressed to wake a game, it is asked whether it listens at
        # the spot the goes start from (T-1100). The app asks for it; without, a service
        # wakes the game as before, which tests of what its goes come to rely on.
        self._ask_before_waking = ask_before_waking
        # The game was asked there and its buttons matter; False again wherever the
        # start is saved anew.
        self._start_listens = False
        self._back_said = False  # the log has said the AI will go back, for this game
        # The best go played from the spot goes start from (T-1015): one for the
        # connected game, so it outlives a runner being rebuilt.
        self._route = Route()
        self._default_max_steps = max_steps  # a game with no choice of its own uses these (T-873)
        self._default_unstick_after = unstick_after
        self._until_over = False  # a go lasts until the game is over (T-1044)
        self._use_checkpoint = checkpoint
        self._unstick_after = unstick_after
        self._settings = settings or Settings()
        self._seed = seed
        self._algorithm = algorithm
        self._promote_at = promote_at
        self._last_change = ""
        self._demonstrations = Demonstrations(seed=seed)
        self._goals = goals
        self._rewards = rewards  # whose own rewards say what a death is (T-964)
        self._way_out = self._new_way_out()  # when to look for a room's way out (T-1251)
        self._store = store
        # Where the remembered way is written down beside the brain (T-1064), and the
        # spot kept for it: the start a way from it has (the checkpoint's slot and the
        # harness's count of saves) when the game's own slot was saved, and a digest of
        # each region of the game's memory read just then.
        self._ways = ways
        self._kept: tuple[tuple[str, int], dict[str, str]] | None = None
        # No Start has prepared the AI's goes since the game was connected: a way
        # written down may be taken up at the next one (T-1065).
        self._way_untried = False
        self._history: deque[EpisodeRecord] = deque(maxlen=history)
        self._deaths = DeathWatch(DEFAULT_WINDOW)  # what the AI saw before dying (T-968)
        self._policies: deque[tuple[int, dict[str, int]]] = deque(maxlen=DEFAULT_WINDOW + 1)
        self._game_id: str | None = None
        self._saves = 0
        self._fresh_start = ""
        self._agent: Learner | None = None
        self._pupil: Pupil | None = None  # of lessons (T-1247)
        self._practise = practise  # goes are practice where a score pays (T-1263)
        self._practice: Practice | None = None  # the network's, for the game it is on
        self._practice_moves: ActionSpace | None = None  # what its moves were at the last go
        self._practice_said = False
        self._practised = 0  # goes of practice begun since the game was connected
        self._lessons_lead = False  # whether its choosing the moves was said
        self._encoder: StateEncoder | None = None
        self._closer_kept: tuple[tuple[str, int], ...] = ()  # a saved brain's (T-981)
        self._harness: ExperimentHarness | None = None
        self._runner: EpisodeRunner | None = None
        self._status = Status.IDLE
        self._mode = Mode.GUIDED
        self._speed = Speed.LIVE
        self._fast_applied = False  # the emulator is running at FAST_SPEED for us (T-836)
        self._enabled = False
        self._episodes = 0
        self._total_steps = 0
        self._manual_frames = 0
        self._last_frame = 0
        self._busy = False
        self._lock = threading.RLock()  # the worker's step and the GUI's buttons (T-903)
        self._spot_pinned = False
        # The harness whose checkpoint is the pinned spot, and its count of saves when
        # it was saved from there (T-1063); None when the checkpoint is not the spot.
        self._pin_held: tuple[ExperimentHarness, int] | None = None
        self._wake_button: str | None = None
        self._needs_wake = False
        self._probe_listening = False  # ask the game directly at the next go start (T-848)
        self._player_checked = False  # looked for itself on the screen since Start (T-974)
        # The goes start where nothing moves with the AI's buttons (a title, a menu): the
        # goes look for the AI on the screen as they play, and where it is found, saved
        # in PLAY_SLOT, becomes the goes' start before the next go (T-1124).
        self._seek_play = False
        self._play_found: tuple[PlayerFinding, int, int] | None = None  # (it, go, step)
        self._passed_over: int | None = None  # the go a cursor was last passed over in (T-1143)
        self._watch: ScreenWatch | None = None  # what the AI makes of the screen (T-976)
        self._can_see = False
        self._last_go: tuple[tuple[str, ...], bool] | None = None
        self._short_resets: list[tuple[str, ...]] = []
        self._early_losses: list[int] = []  # first-loss steps of restored goes (T-961)
        self._doomed_suspect: int | None = None  # check the start at the next go (T-961)
        self._doomed_cleared: int | None = None  # a step the start was cleared of (T-961)
        self._start_moves = 0  # times the start moved since the checkpoint (T-965)
        bus.subscribe(EmulatorConnected, self._on_connected)
        bus.subscribe(EmulatorDisconnected, self._on_disconnected)
        bus.subscribe(MemoryObserved, self._on_memory)

    # ------------------------------------------------------------ queries

    @property
    def algorithm(self) -> str:
        """How the AI learns: a registered algorithm, or ``auto`` (table first, then network)."""
        return self._algorithm

    @property
    def promote_at(self) -> int:
        """Known situations at which an ``auto`` brain moves from the table to a network."""
        return self._promote_at

    @property
    def demonstrations(self) -> Demonstrations:
        """The child's moves kept for this game (empty between games)."""
        return self._demonstrations

    @property
    def last_change(self) -> str:
        """The last promotion or conversion of the brain, in plain words ("" if none)."""
        return self._last_change

    @property
    def enabled(self) -> bool:
        """True while the connected emulator lets the AI see, press and step."""
        return self._enabled

    @property
    def status(self) -> Status:
        return self._status

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def speed(self) -> Speed:
        return self._speed

    @property
    def ai_in_control(self) -> bool:
        """True while a go is running or paused in a mode where the AI plays."""
        return self._status is not Status.IDLE and self._mode.ai_plays

    @property
    def practising_fast(self) -> bool:
        """True while the AI plays on its own at "Practise fast" (T-944): the emulator runs
        flat out and the window rests, since nobody needs to watch."""
        return self._status is Status.RUNNING and self._mode.ai_plays and self._speed is Speed.FAST

    @property
    def agent(self) -> Learner | None:
        return self._agent

    @property
    def pupil(self) -> Pupil | None:
        """The AI's learner of lessons (T-1247)."""
        return self._pupil

    @property
    def practises(self) -> bool:
        """Whether goes are practice for the network where a score pays for every rise."""
        return self._practise

    @property
    def practice(self) -> Practice | None:
        """The practice of this game (T-1263), None before its first go of it."""
        return self._practice

    @property
    def space(self) -> ActionSpace | None:
        return self._agent.space if self._agent is not None else None

    @property
    def diagonals(self) -> Diagonals:
        """The game's answers about two directions held together, this connection (T-1194)."""
        return self._diagonals

    @property
    def shooting(self) -> FireAnswers:
        """The game's answers about what its buttons fire, counted (T-1213)."""
        return self._shooting

    @property
    def before_play(self) -> BeforePlay | None:
        """The screens the way into play led through, this connection (T-1216)."""
        return self._before_play

    @property
    def encoder(self) -> StateEncoder | None:
        return self._encoder

    @property
    def watch(self) -> ScreenWatch | None:
        """The AI's look at the screen, once it knows which thing is itself (T-976)."""
        return self._watch

    @property
    def episode(self) -> EpisodeRunner | None:
        """The go in progress, if one is."""
        return self._runner if self._runner is not None and self._runner.running else None

    @property
    def history(self) -> tuple[EpisodeRecord, ...]:
        return tuple(self._history)

    @property
    def episodes(self) -> int:
        """Goes finished since connect."""
        return self._episodes

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @property
    def last(self) -> EpisodeRecord | None:
        return self._history[-1] if self._history else None

    @property
    def frames_per_step(self) -> int:
        return self._frames_per_step

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def unstick_after(self) -> int | None:
        """Steps with nothing changing before a go gives up (None: never)."""
        return self._unstick_after

    @property
    def go_until_over(self) -> bool:
        """Whether a go lasts until the game is over instead of for a set time (T-1044)."""
        return self._until_over

    @property
    def go_limits(self) -> tuple[int, int | None]:
        """What the next go is built with: the most steps of its own it may last, and
        the steps it may be paid nothing before it ends (None: for as long as it lasts).

        For a set time that is the time. Until the game is over (T-1044) the time is
        how long the go may be paid nothing, which is how the AI tells a game that is
        over and does not say so by starting again, and the most it may last is
        ``UNTIL_OVER_MOST_FRAMES``."""
        if not self._until_over:
            return self._max_steps, None
        return until_over_most_steps(self._frames_per_step), self._max_steps

    @property
    def go_left(self) -> GoLeft | None:
        """What the go in progress has left before it ends for its length (T-1046):
        the fewer of the steps on its timer and the steps it may still be paid
        nothing. Before a go's first step that is all of it, as the summary says
        "step 0". None while training is stopped."""
        if not self._enabled or self._status is Status.IDLE:
            return None
        runner = self.episode
        timer, unpaid = (
            self.go_limits if runner is None else (runner.steps_left, runner.unpaid_steps_left)
        )
        if unpaid is not None and unpaid < timer:  # on the same step the timer ends it
            return GoLeft(unpaid, True)
        return GoLeft(timer, False)

    @_locked
    def set_go_until_over(self, on: bool) -> None:
        """Whether a go lasts until the game is over, for this game from now on; idle
        only (T-1044). The time chosen with :meth:`set_go_length` is kept: it is then
        how long a go may be paid nothing, and the timer again when this is off."""
        if not isinstance(on, bool):
            raise ConfigurationError("A go lasts until the game is over, or it does not.")
        self._change_go_settings(until_over=on)

    @_locked
    def set_go_length(self, steps: int) -> None:
        """How many steps a go lasts at most, for this game from now on; idle only (T-873)."""
        if not isinstance(steps, int) or steps < 1:
            raise ConfigurationError("A go must last at least one step.")
        self._change_go_settings(max_steps=steps)

    @_locked
    def set_give_up_after(self, steps: int | None) -> None:
        """Steps with nothing changing before a go gives up (None: never); idle only (T-873)."""
        if steps is not None and (not isinstance(steps, int) or steps < 1):
            raise ConfigurationError("Giving up takes at least one step, or never.")
        self._change_go_settings(unstick_after=steps)

    def _change_go_settings(self, **changes: int | bool | None) -> None:
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before changing how long a go lasts.")
        for name, value in changes.items():
            setattr(self, f"_{name}", value)
        self._runner = None  # the next go is built with the new settings
        if self.brain() is not None:
            self.save()
        self._announce("go settings")

    @property
    def harness(self) -> ExperimentHarness | None:
        """The checkpoint harness for the connected game (None without save states)."""
        return self._harness

    @property
    def looks_ahead(self) -> bool:
        """Whether a go that can go back looks ahead when a thing of a kind that has
        cost a life comes near (T-1052): what the service was made with."""
        return self._look_ahead

    @property
    def ask_before_waking(self) -> bool:
        """Whether a game that looks as if it ignored the AI is first asked, at the spot
        the goes start from, if it listens there (T-1100): what the service was made with."""
        return self._ask_before_waking

    @property
    def own_every(self) -> int:
        """One go in this many is played by the AI on its own, where it can go back;
        0 for none (T-1180)."""
        return self._own_every

    @property
    def next_go_own(self) -> bool:
        """Whether the next go is the AI's own: nothing remembered, no going back (T-1180),
        from the start or handed over part of the way along (T-1185)."""
        return self.next_go_kind != "route"

    @property
    def next_go_kind(self) -> str:
        """What the next go is (T-1185): ``"route"`` (the way remembered first, going
        back as ever), ``"own"`` (the brain alone from the start) or ``"handover"``
        (the way up to a step drawn along it, then the brain alone).

        Only where ``own_every`` is set and the go can go back. Of every ``own_every``
        goes the last is the AI's own; where the way is stale (T-1184) and has two
        steps or more, the first stays route-led, so that the way can still get
        better, and the others are handed over. A go of practice (T-1263) is the AI's
        own from the start."""
        if self._can_practise():
            return "own"
        if not (
            self._own_every > 0 and self._mode.ai_plays and self._can_save and self._ways_per_go > 0
        ):
            return "route"
        place = (self._episodes + 1) % self._own_every
        if place == 0:
            return "own"
        if place != 1 and self._way_is_stale():
            return "handover"
        return "route"

    def _way_is_stale(self) -> bool:
        route = self._route if self._remember else None
        return route is not None and route.stale and len(route.moves) >= 2

    def _next_handover(self, kind: str) -> int:
        """The step the next go is handed over at, drawn along the way: never its first
        nor past its last but one (T-1185)."""
        if kind != "handover" or self._route is None:
            return 0
        moves = self._route.moves
        last = len(moves) - 1
        over = self._way_over
        if over is not None and over[0] == moves:
            # Never at or past the step at which the way ends the game (T-1201).
            last = max(1, min(last, over[1] - 1))
        return self._handover_dice.randint(1, last)

    def _note_way_over(self, result: EpisodeResult, *, own_steps: int) -> None:
        """A go that played nothing but the way and ended by the game starting over
        shows where the way, as it is, ends the game (T-1201): the handovers are drawn
        before that step while the way is the same. Said once for a way."""
        if result.ended_by not in ("game_over", "reset") or own_steps != 0:
            return
        moves = self._route.moves
        if not moves:
            return
        known = self._way_over
        self._way_over = (moves, result.steps)
        if known is None or known != self._way_over:
            log.info(
                "The way the AI remembers ends the game at step %d, so goes are handed "
                "over before it.",
                result.steps,
            )

    def _say_balance(self) -> None:
        """Say once when the way becomes stale, and once when it is no longer (T-1185)."""
        if self._own_every <= 0:
            return
        stale = self._way_is_stale()
        if stale == self._said_stale:
            return
        self._said_stale = stale
        if stale:
            log.info(
                "The way the AI remembers has not got better in its last %d goes, so from "
                "now on it plays most goes itself: it plays the way up to a point picked at "
                "random and carries on from there on its own, with no going back.",
                STALE_AFTER,
            )
        else:
            log.info(
                "The way the AI remembers got better again, so it goes back to beginning "
                "most goes with all of it."
            )

    @property
    def keeps_per_go(self) -> int:
        """Times a go that can go back may do so by the life count alone, while it has
        no watch of the screen (T-1099): what the service was made with; 0 never."""
        return self._keeps_per_go

    @property
    def remembered(self) -> int:
        """Steps of the way the AI remembers from the spot goes start from (T-1015)."""
        return len(self._route.moves)

    @property
    def store(self) -> BrainStore | None:
        return self._store

    @property
    def wake_button(self) -> str | None:
        """The button the AI found gets this game going (T-844), if it has looked."""
        return self._wake_button

    @property
    def spot_pinned(self) -> bool:
        """True while a pinned spot (DESIGN.md §9 checkpoint training) is in force."""
        return self._spot_pinned

    @property
    def game_id(self) -> str | None:
        return self._game_id

    @property
    def saves(self) -> int:
        """Times the brain was written to disk since connect."""
        return self._saves

    @property
    def fresh_start(self) -> str:
        """Why a saved brain wasn't used this time (empty when it was, or there was none)."""
        return self._fresh_start

    def brain(self) -> Brain | None:
        """What the AI knows about the connected game; None when disconnected."""
        if not self._enabled or self._agent is None or self._game_id is None:
            return None
        return Brain(
            self._game_id,
            self._agent,
            tuple(self._history),
            self._episodes,
            self._total_steps,
            self._demonstrations,
            self._max_steps if self._max_steps != self._default_max_steps else None,
            self._unstick_after if self._unstick_after != self._default_unstick_after else None,
            self._encoder.closer if self._encoder is not None else self._closer_kept,
            until_over=self._until_over,
            pupil=self._pupil,
            network=self._network(),
        )

    def curve(self, window: int = DEFAULT_WINDOW) -> LearningCurve:
        """How the goes kept in the history have been going."""
        return LearningCurve(self._history, window)

    def behaviour_changes(
        self, window: int = DEFAULT_WINDOW
    ) -> tuple[tuple[BehaviourChange, ...], int, int]:
        """(changes, goes compared over, situations known now) against the policy
        ``window`` goes ago, or the oldest snapshot kept.

        "Now" is the snapshot taken at the end of the last go (T-910): the
        Learning panel asks on the GUI thread at every go's end, and a fresh
        policy of a network over 10,000 remembered situations cost the user's
        window close to a second each time.
        """
        if self._agent is None or not self._policies:
            return (), 0, 0
        now = self._policies[-1][1]
        candidates = [p for p in self._policies if p[0] <= self._episodes - window]
        then_number, then = candidates[-1] if candidates else self._policies[0]
        goes_ago = self._episodes - then_number
        if goes_ago <= 0:
            return (), 0, len(now)
        return compare_policies(then, now), goes_ago, len(now)

    def experiments(
        self,
        warning: ExploitWarning | None = None,
        goal: Goal | None = None,
        profile: RewardProfile | None = None,
    ) -> tuple[Experiment, ...]:
        """Things worth trying next, from the curve, the agent and what the caller knows.

        A confirmed guess the discovery service questions (T-895) is first after
        a farming warning.
        """
        return suggest_experiments(
            self.curve(), self._agent, warning, goal, profile, self._discovery.questions
        )

    def summary(self) -> str:
        if not self._enabled:
            return "Connect a game to start training."
        if self._status is Status.IDLE:
            if self._episodes:
                return f"Resting after {self._episodes} {_goes(self._episodes)}."
            return "Ready to train."
        doing = "watching you play" if self._mode is Mode.MANUAL else "playing"
        if self._status is Status.PAUSED:
            doing = "paused"
        go = self._episodes + 1
        runner = self._runner
        steps = runner.steps if runner is not None and runner.running else 0
        points = runner.reward if runner is not None and runner.running else 0.0
        text = f"Go {go}: {doing}, step {steps}, {points:+.0f} points so far."
        if self._mode is Mode.MANUAL and self._demonstrations.shown:
            n = self._demonstrations.shown
            text += f" You have shown the AI {n} move{'s' if n != 1 else ''}."
        return text

    # ------------------------------------------------------------ controls

    @_locked
    def pin_spot(self) -> None:
        """Keep the game's current position: every go and every Start restarts here.

        DESIGN.md §9 "Checkpoint Training": the child plays to the hard part once, pins
        it, and the AI practises that section until the spot is forgotten.
        """
        if not self._enabled:
            raise ConfigurationError("Connect a game before picking a spot to practise.")
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before picking a spot to practise.")
        harness = self._harness
        if harness is None or not harness.available():
            raise UnsupportedCapabilityError(
                "save_states", "This console can't keep a spot: it has no save states."
            )
        self._connection.call(lambda a: a.save_state(PRACTISE_SLOT))
        self._spot_pinned = True
        self._pin_held = None  # another spot, for all the app knows: saved at the next Start
        self._announce("spot pinned")

    @_locked
    def unpin_spot(self) -> None:
        """Forget the pinned spot; goes start wherever the game is again."""
        if not self._spot_pinned:
            return
        self._spot_pinned = False
        self._pin_held = None
        self._announce("spot forgotten")

    def _restore_spot(self) -> None:
        if self._spot_pinned and self._connection.is_connected:
            self._connection.call(lambda a: a.load_state(PRACTISE_SLOT))
            self._observation.expect_jump()  # the jump back is not a change (T-935)

    @_locked
    def set_mode(self, mode: Mode) -> None:
        if not isinstance(mode, Mode):
            raise ConfigurationError("mode must be a Mode.")
        if mode is self._mode:
            return
        was_running = self._status is not Status.IDLE
        if was_running:
            self._close_episode("mode change")
        self._mode = mode
        if was_running:
            self._prepare_checkpoint()
        self._apply_speed()
        self._announce("mode change")

    @property
    def settings(self) -> Settings:
        """The learning settings the brain in use learns with (new brains start from them)."""
        if self._agent is not None:
            found = getattr(self._agent, "settings", None)
            if isinstance(found, Settings):
                return found
        return self._settings

    @_locked
    def set_settings(self, settings: Settings) -> None:
        """Learn with these settings from now on; idle only. Applied to the brain in use."""
        if not isinstance(settings, Settings):
            raise ConfigurationError("Learning settings must be a Settings.")
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before changing the learning settings.")
        self._settings = settings
        if self._agent is not None:
            self._agent.configure(settings)
            self.save()
        self._announce("settings")

    def current_state(self) -> State | None:
        """The situation the game is in now, as the AI sees it (None without a game)."""
        if not self._enabled or self._encoder is None:
            return None
        snapshot = self._observation.latest
        if snapshot is None:
            return None
        self._encoder.refresh()  # discoveries may have changed since the last go
        return self._encoder.encode(snapshot)

    @_locked
    def set_algorithm(self, algorithm: str) -> str:
        """Choose how the AI learns; converts the current brain when the choice differs.

        Returns what happened to the brain in plain words ("" when nothing changed).
        """
        _check_algorithm(algorithm)
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before changing how the AI learns.")
        self._algorithm = algorithm
        if self._agent is None or algorithm == AUTO or self._agent.algorithm == algorithm:
            return ""
        was = describe_algorithm(self._agent.algorithm)[0].lower()
        kept = carries_over(self._agent, algorithm)
        self._agent = convert(self._agent, algorithm, seed=self._seed)
        self._runner = None
        now = describe_algorithm(algorithm)[0].lower()
        self._last_change = f"The AI moved from the {was} to the {now}, " + (
            "keeping what it learned."
            if kept
            else "and starts learning afresh: what it had learned could not be taken along."
        )
        self.save()
        self._announce("algorithm change")
        return self._last_change

    def starts_afresh(self, algorithm: str) -> bool:
        """Whether choosing ``algorithm`` now would lose what the AI has learned
        (T-1055): the screen network and the others cannot take each other's
        learning along. False while it has learned nothing."""
        _check_algorithm(algorithm)
        agent = self._agent
        if agent is None or agent.updates == 0:
            return False
        return not carries_over(agent, algorithm)

    @_locked
    def rehearse(self, passes: int = 1) -> int:
        """Let the AI learn from the child's moves again; returns the steps learned."""
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before the AI rehearses your moves.")
        if self._agent is None or not self._enabled:
            return 0
        steps = self._demonstrations.rehearse(self._agent, passes=passes)
        if steps:
            self.save()
        return steps

    @_locked
    def set_speed(self, speed: Speed) -> None:
        if not isinstance(speed, Speed):
            raise ConfigurationError("speed must be a Speed.")
        if speed is self._speed:
            return
        self._speed = speed
        self._apply_speed()
        self._announce("speed")

    def _apply_speed(self) -> None:
        """Run the emulator flat out while the AI practises fast, at 1x otherwise (T-836).

        Each training step is a round trip whose frames run at the emulator's own
        throttle, so "Practise fast" was no faster than watching. An emulator
        without speed control (mGBA) is left alone; a refused call is logged.
        """
        wanted = self.practising_fast
        if wanted == self._fast_applied or not self._connection.is_connected:
            return
        try:
            if not self._connection.call(lambda a: a.capabilities().speed_control):
                return
            self._connection.call(lambda a: a.set_speed(FAST_SPEED if wanted else 1.0))
        except (EmulatorError, UnsupportedCapabilityError) as exc:
            log.warning("Could not change the emulator's speed: %s", exc)
            return
        self._fast_applied = wanted

    @_locked
    def start(self, mode: Mode | None = None) -> None:
        if not self._enabled:
            raise ConfigurationError(
                "Can't train yet: connect a game whose memory, buttons and frames the app can see."
            )
        if self._status is not Status.IDLE:
            raise ConfigurationError("Training is already going; pause or stop it first.")
        if mode is not None:
            if not isinstance(mode, Mode):
                raise ConfigurationError("mode must be a Mode.")
            self._mode = mode
        self._prepare_checkpoint(opening=True)
        if not self._enabled:  # the link dropped while the checkpoint was being taken
            raise ConfigurationError("The game went away just as training was starting.")
        self._probe_listening = True  # the first go asks whether the game listens (T-848)
        self._player_checked = False
        self._seek_play = False
        self._play_found = None
        self._status = Status.RUNNING
        self._discovery.set_experiments_allowed(False)  # not over the game's link (T-839)
        self._apply_speed()
        self._announce("start")

    @_locked
    def pause(self) -> None:
        if self._status is not Status.RUNNING:
            raise ConfigurationError("Nothing is running to pause.")
        self._status = Status.PAUSED
        self._apply_speed()
        self._announce("pause")

    @_locked
    def resume(self) -> None:
        if self._status is not Status.PAUSED:
            raise ConfigurationError("Training isn't paused.")
        self._status = Status.RUNNING
        self._apply_speed()
        self._announce("resume")

    @_locked
    def stop(self) -> None:
        if self._status is Status.IDLE:
            raise ConfigurationError("Nothing is running to stop.")
        self._close_episode("stopped")
        self._status = Status.IDLE
        self._discovery.set_experiments_allowed(True)
        if self._discovery.pending_save:
            self._discovery.save()  # the AI's changes it had not written yet (T-949)
        self._apply_speed()
        self._announce("stop")

    def save(self) -> Path | None:
        """Write the brain to disk now. None without a store or a brain."""
        brain = self.brain()
        if self._store is None or brain is None:
            return None
        path = self._store.save(brain.to_dict())
        self._saves += 1
        self._write_way(brain)
        return path

    def _checkpoint(self, harness: ExperimentHarness) -> None:
        """Save the checkpoint the goes start from, and keep the same state where it
        outlives the app (T-1064)."""
        harness.checkpoint()
        self._start_listens = False  # another spot: the game has not been asked there
        if self._runner is not None:
            self._runner.set_start_listens(False)
        self._keep_start(harness)

    def _keep_start(self, harness: ExperimentHarness) -> None:
        """The checkpoint was saved just now: save the same state in the slot of the
        game's own, and note what the game's memory holds there to tell the spot by.
        Only where a way can be written down; where the memory cannot be read, the
        spot cannot be told and nothing is kept."""
        self._kept = None
        game = self._game_id
        if self._ways is None or self._store is None or game is None or not self._remember:
            return
        self._drop_way()  # what is written starts from another spot than this one
        try:
            snapshot = MemoryCapture(self._connection).capture(0)
        except (ConfigurationError, UnsupportedCapabilityError):
            return
        spot = _digests(snapshot.regions)
        slot = way_slot(game)
        self._connection.call(lambda a: a.save_state(slot))
        self._connection.call(lambda a: a.keep_state(slot))
        self._kept = ((harness.slot, harness.taken), spot)

    def _write_way(self, brain: Brain) -> None:
        """The brain was written: write the remembered way down beside it, where there
        is one and it starts from the spot kept; otherwise nothing on disk says there
        is (T-1064).

        Not before a Start has had its say (T-1067): from the game being connected
        until then a way from before is on disk only, to be taken up, and nothing in
        memory can speak for or against it."""
        ways, kept, route = self._ways, self._kept, self._route
        if ways is None or kept is None or not route.moves or route.start != kept[0]:
            if not self._way_untried:
                self._drop_way()
            return
        space = brain.agent.space
        data = {
            "format": WAY_FORMAT,
            "game_id": brain.game_id,
            "slot": way_slot(brain.game_id),
            "spot": dict(kept[1]),
            "frames_per_step": self._frames_per_step,
            "actions": [list(space.buttons_for(i)) for i in range(len(space))],
            "way": route.to_dict(),
        }
        try:
            ways.save(data)
        except ConfigurationError as exc:
            log.warning("Couldn't write down the way the AI remembers: %s", exc)

    def _take_up_way(self, harness: ExperimentHarness) -> bool:
        """Take up the way written down for this game, if its start can be found again
        (T-1065). True when the checkpoint is now that start and the route holds the way.

        The checkpoint is saved where the game is first, to come back to. Then the
        game's own slot is loaded and its memory read: the spot is the one the way was
        played from where every region has the digest written down with the way.
        Anything else puts the game back and says why; the caller then starts from
        where the game is, as it always has, and keeping that spot removes the file.
        A link that drops fails the putting back, and that goes up to the caller as
        from a checkpoint.
        """
        ways, brain = self._ways, self.brain()
        if ways is None or self._store is None or brain is None or not self._remember:
            return False
        game = brain.game_id
        if not ways.exists(game):
            return False
        try:
            spot, way = self._way_written(ways.load(game), game, brain.agent.space)
        except ConfigurationError as exc:
            self._way_not_taken(f"what is written cannot be used ({exc})")
            return False
        harness.checkpoint()
        slot = way_slot(game)
        try:
            self._connection.call(lambda a: a.load_state(slot))
            snapshot = MemoryCapture(self._connection).capture(0)
        except (ConfigurationError, EmulatorError) as exc:
            harness.restore()  # a link that has dropped fails here, as from a checkpoint
            self._way_not_taken(
                f"the saved spot it starts from could not be loaded and read ({exc})"
            )
            return False
        now = _digests(snapshot.regions)
        differ = sorted(
            name for name in now.keys() | spot.keys() if now.get(name) != spot.get(name)
        )
        if differ:
            harness.restore()
            self._way_not_taken(
                "the saved spot it starts from is not as it was when the way was played: "
                "the game's memory differs in " + ", ".join(differ)
            )
            return False
        harness.checkpoint()  # the checkpoint the goes start from is the way's start
        start = (harness.slot, harness.taken)
        self._kept = (start, now)
        self._route.take_up(way, start)
        harness.restore()  # the same state: tells the observation of the jump
        steps = len(self._route.moves)
        log.info(
            "Took up the way the AI remembered for this game from before: %d step%s. The "
            "goes start from the spot that way starts from, not from where the game was.",
            steps,
            "" if steps == 1 else "s",
        )
        return True

    def _way_written(
        self, data: dict[str, Any], game: str, space: ActionSpace
    ) -> tuple[dict[str, str], object]:
        """The spot and the way a file holds, or a ``ConfigurationError`` that says in
        plain words why this game's AI cannot play it."""
        if data.get("format") != WAY_FORMAT:
            raise ConfigurationError("it is written in another format")
        if data.get("game_id") != game:
            raise ConfigurationError("it is another game's")
        if data.get("slot") != way_slot(game):
            raise ConfigurationError("it names another save state")
        frames = data.get("frames_per_step")
        if frames != self._frames_per_step:
            raise ConfigurationError(
                f"it was played at {frames!r} frames a step and the AI now plays at "
                f"{self._frames_per_step}"
            )
        if not _same_moves(data.get("actions"), space):
            raise ConfigurationError("the AI's moves are not the ones it was played with")
        spot = data.get("spot")
        if (
            not isinstance(spot, dict)
            or not spot
            or any(not isinstance(digest, str) for digest in spot.values())
        ):
            raise ConfigurationError("it does not say what the game's memory held")
        way = data.get("way")
        if not Route.from_dict(way, ("written", 0)).moves:
            raise ConfigurationError("it holds no moves")
        return spot, way

    def _way_not_taken(self, why: str) -> None:
        """Say why. The file goes when the Start saves its own spot over the slot."""
        log.info(
            "A way is written down for this game from before, but it is not taken up: %s. "
            "The goes start from where the game is, with no way.",
            why,
        )

    def _drop_way(self) -> None:
        """Remove the game's way from disk, if one is written down."""
        ways, game = self._ways, self._game_id
        if ways is None or game is None:
            return
        try:
            ways.delete(game)
        except OSError as exc:
            log.warning("Couldn't remove the way written down for this game: %s", exc)

    @_locked
    def replace_brain(self, data: dict[str, Any]) -> Brain:
        """Swap in a brain for the connected game (loading a saved AI); idle only."""
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before loading another brain.")
        if self.brain() is None or self._agent is None or self._game_id is None:
            raise ConfigurationError("Connect to a game before loading a brain.")
        brain = Brain.from_dict(data, space=self._agent.space)
        if brain.game_id != self._game_id:
            raise ConfigurationError(
                f"That brain is for {brain.game_id!r}, not the connected game."
            )
        self._history.clear()
        self._policies.clear()
        self._runner = None
        self._fresh_start = ""
        self._adopt(brain)
        self.save()
        self._announce("loaded")
        return brain

    def _adopt(self, brain: Brain) -> None:
        self._agent = brain.agent
        self._use_pupil(brain.pupil or Pupil(brain.agent.space, seed=self._seed))
        self._practice = self._practice_of(brain.network) if brain.network is not None else None
        self._demonstrations = (
            brain.demonstrations
            if brain.demonstrations is not None
            else Demonstrations(seed=self._seed)
        )
        self._history.extend(brain.goes)
        self._episodes = brain.episodes
        self._total_steps = brain.total_steps
        if brain.go_length is not None:
            self._max_steps = brain.go_length
        if brain.give_up_after is not None:
            self._unstick_after = brain.give_up_after
        self._until_over = brain.until_over
        self._closer_kept = brain.closer  # applied once the encoder exists (T-981)
        if self._encoder is not None:
            self._keep_closer()

    def _keep_closer(self) -> None:
        """The saved brain's closer looks are the encoder's again (T-981): the fine
        states in its table would be dead weight until the deaths named the sight afresh."""
        if self._encoder is None:
            return
        self._encoder.forget_closer()
        kept = self._encoder.look_closer(self._closer_kept)
        if kept:
            log.info(
                "The AI keeps looking closer at %d sight%s where it kept dying.",
                len(kept),
                "" if len(kept) == 1 else "s",
            )

    @_locked
    def forget(self) -> None:
        """Start the AI from scratch for this game and delete what was saved."""
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before starting the AI from scratch.")
        if self.brain() is None or self._agent is None or self._game_id is None:
            raise ConfigurationError("There is no brain to forget.")
        self._agent = self._new_agent(self._agent.space)
        self._use_pupil(Pupil(self._agent.space, seed=self._seed))
        self._practice = None
        self._route.forget()  # from scratch is from scratch (T-1015)
        self._demonstrations.clear()
        self._history.clear()
        self._policies.clear()
        self._episodes = 0
        self._total_steps = 0
        self._runner = None
        self._fresh_start = ""
        self._closer_kept = ()
        if self._encoder is not None:
            self._encoder.forget_closer()
        if self._store is not None:
            self._store.delete(self._game_id)
        self._drop_way()
        log.info("The AI forgot this game at your request: its brain and the saved copy are gone.")
        self._announce("forget")

    @_locked
    def step(self) -> bool:
        """One act-advance-learn step in an AI mode. Returns True if a step was taken.

        Begins a new go when none is running and closes one that has just ended.
        """
        if self._status is not Status.RUNNING or not self._mode.ai_plays:
            return False
        runner = self._ensure_runner()
        if runner is None:
            return False
        self._pick_skill()
        before = runner.steps
        with app_work.timed("ai step"):  # the emulator's share is in the link log (T-894)
            went_on = runner.step()
        if runner.steps > before:
            self._total_steps += 1
            decision = self._agent.last_decision if self._agent is not None else None
            if runner.last_action is None:
                decision = None
            self._bus.publish(_stepped(self._observation.frame, runner, decision))
        # Link loss closes the go from the disconnect handler, so check it's still open.
        if not went_on and runner.state is not None:
            self._record(runner.finish())
        return True

    @_locked
    def run_for(self, seconds: float, *, max_steps: int | None = None) -> int:
        """Take as many steps as fit in ``seconds`` (fast training). Returns the count."""
        if seconds < 0:
            raise ConfigurationError("seconds must be >= 0.")
        if max_steps is not None and max_steps < 1:
            raise ConfigurationError("max_steps must be at least 1 (or None).")
        deadline = time.monotonic() + seconds
        taken = 0
        while (max_steps is None or taken < max_steps) and self.step():
            taken += 1
            if time.monotonic() >= deadline:
                break
        return taken

    @_locked
    def compete(
        self,
        entrants: Sequence[tuple[str, Learner]],
        *,
        goes: int,
        max_steps: int | None = None,
        frames_per_step: int | None = None,
        pupils: Mapping[str, Pupil] | None = None,
        networks: Mapping[str, Policy] | None = None,
    ) -> dict[str, tuple[EpisodeResult, ...]]:
        """Race ``entrants`` from where the game is now, learning nothing.

        Every entrant plays its best known move for ``goes`` goes from the same
        save state; goal progress is reset before each go so each AI meets the
        same goal; the game is put back at the end. Each go looks at the screen
        as the goes of training do, with eyes of its own that know what the
        training's have learned (T-1224): a brain plays by what it sees, and
        without them it played blind. ``pupils`` holds, by the entrants' names, what
        they learned from lessons (T-1247): where that is trusted it chooses, as in
        training. ``networks`` holds, by name too, what they learned from practice
        (T-1264): it chooses every move of theirs. Nothing here touches the AI being
        trained, its brain, its eyes or the spot its goes start from, which the way it
        remembers starts from too: the race is run from a save state of its own (T-1256).
        """
        if goes < 1:
            raise ConfigurationError("goes must be at least 1.")
        if self._status is not Status.IDLE:
            raise ConfigurationError("Stop training before a race.")
        if not self._enabled or self._encoder is None:
            raise ConfigurationError("Connect a game the AI can learn before a race.")
        if self._harness is None or not self._harness.available():
            raise UnsupportedCapabilityError(
                "save_states", "This console can't race: it has no save states."
            )
        harness = ExperimentHarness(
            self._connection, slot=RACE_SLOT, on_restore=self._observation.expect_jump
        )
        names = [name for name, _ in entrants]
        if len(set(names)) != len(names):
            raise ConfigurationError("Each entrant needs its own name.")
        for name, learner in entrants:
            network = networks.get(name) if networks is not None else None
            if network is not None and network.moves != len(learner.space):
                raise ConfigurationError(
                    f"{name}'s practice was on {network.moves} moves and it has "
                    f"{len(learner.space)}."
                )
        harness.checkpoint()
        results: dict[str, tuple[EpisodeResult, ...]] = {}
        encoder, eyes = self._encoder, self._eyes()
        read = encoder.screen
        self._busy = True
        try:
            for name, learner in entrants:
                player = GreedyPlayer(learner)
                # Its moves may be its own; what to tap and what does nothing is the game's
                # (T-1229, T-1231).
                known = {b for move in player.space for b in move.buttons}
                player.space.tap(self._holding.tapped & known)
                player.space.rest(self._idle.idle & known)
                taught = None
                if pupils is not None and name in pupils and self._rewards is not None:
                    pupils[name].follow(player.space)
                    taught = Taught(pupils[name], self._rewards.paid_score, learns=False)
                practice = None
                if networks is not None and name in networks:
                    practice = self._practice_of(networks[name], learns=False)
                outcomes = []
                for _ in range(goes):
                    if self._goals is not None and self._goals.enabled:
                        self._goals.reset_progress()
                    runner = EpisodeRunner(
                        self._connection,
                        self._observation,
                        self._bus,
                        player,
                        self._encoder,
                        frames_per_step=frames_per_step or self._frames_per_step,
                        max_steps=max_steps or self._max_steps,
                        harness=harness,
                        unstick_after=self._unstick_after,
                        taught=taught,
                        practice=practice,
                    )
                    watch = eyes.twin() if eyes is not None else None
                    runner.set_watch(watch)
                    encoder.set_screen(watch.parts if watch is not None else None)
                    outcomes.append(runner.run_episode())
                results[name] = tuple(outcomes)
            harness.restore()
            self._restore_spot()
        finally:
            encoder.set_screen(read)
            self._busy = False
            self._runner = None
        return results

    @_locked
    def train(self, episodes: int) -> tuple[EpisodeRecord, ...]:
        """Run whole goes with no GUI: start if needed, stop at the end."""
        if episodes < 1:
            raise ConfigurationError("episodes must be at least 1.")
        if not self._mode.ai_plays:
            raise ConfigurationError("The AI can't train by itself while you are the player.")
        if self._status is Status.IDLE:
            self.start()
        elif self._status is Status.PAUSED:
            self.resume()
        before = self._episodes
        while self._episodes < before + episodes and self.step():
            pass
        if self._status is not Status.IDLE:
            self.stop()
        return self.history[-(self._episodes - before) :] if self._episodes > before else ()

    # ------------------------------------------------------------- events

    def _on_connected(self, event: EmulatorConnected) -> None:
        caps = event.capabilities
        knowledge = self._discovery.knowledge
        self._history.clear()
        self._policies.clear()
        self._episodes = 0
        self._total_steps = 0
        self._runner = None
        self._status = Status.IDLE
        self._enabled = (
            caps.memory_read and caps.input and caps.frame_advance and knowledge is not None
        )
        if not self._enabled or knowledge is None:
            self._agent = None
            self._encoder = None
            self._harness = None
            self._game_id = None
            return
        info = event.game_info
        self._game_id = game_id_for(info.system, info.title, info.rom_hash)
        self._saves = 0
        narrow = ActionSpace.from_buttons(event.buttons)
        # Where the game has said it uses diagonals, they are among the moves (T-1194).
        space = narrow.with_diagonals() if knowledge.diagonals else narrow
        self._holding = Holding()  # the game's answers about holding buttons (T-1112)
        self._idle = Idle()  # and which do nothing (T-1231)
        self._dead_screens = DeadScreens()
        self._diagonals = Diagonals()
        self._shooting = self._saved_fires(knowledge)
        self._where = Whereabouts()
        self._before_play = None
        self._way_out = self._new_way_out()
        self._agent = self._new_agent(space)
        self._use_pupil(Pupil(space, seed=self._seed))
        self._practice, self._practice_said, self._practised = None, False, 0
        self._demonstrations = Demonstrations(seed=self._seed)
        self._max_steps = self._default_max_steps  # a saved brain may bring its own (T-873)
        self._unstick_after = self._default_unstick_after
        self._until_over = False
        self._fresh_start = ""
        self._last_change = ""
        self._closer_kept = ()
        if self._store is not None and self._store.exists(self._game_id):
            try:
                brain = self._saved_brain(space, narrow)
            except ConfigurationError as exc:
                self._fresh_start = f"Couldn't use the saved brain, so starting afresh: {exc}"
                log.warning("%s", self._fresh_start)
            else:
                self._adopt(brain)
                if self._agent is not None and self._agent.space != space:
                    self._widen(space)  # learned before the diagonals were found (T-1194)
                log.info(
                    "Picked up the saved brain for this game: %d go%s and %d step%s learned so "
                    "far; exploring %.0f%% of the time.",
                    brain.episodes,
                    "" if brain.episodes == 1 else "es",
                    brain.agent.updates,
                    "" if brain.agent.updates == 1 else "s",
                    brain.agent.epsilon * 100,
                )
        else:
            log.info("No saved brain for this game yet: the AI starts with a new one.")
        self._encoder = StateEncoder(knowledge)
        if self._closer_kept:
            self._keep_closer()
        self._harness = (
            ExperimentHarness(
                self._connection, slot=CHECKPOINT_SLOT, on_restore=self._observation.expect_jump
            )
            if self._use_checkpoint and caps.save_states
            else None
        )
        self._wake_button = knowledge.wake_button
        self._can_save = caps.save_states
        self._back_said = False
        self._route = Route()  # a way belongs to the game it was played in (T-1015)
        self._kept = None
        self._way_untried = True
        self._watch = None  # a new game: things on its screen are looked at afresh (T-976)
        self._can_see = caps.screen_capture
        self._needs_wake = False
        self._probe_listening = False
        self._last_go = None
        self._short_resets = []
        self._early_losses = []
        self._doomed_suspect = None
        self._doomed_cleared = None
        self._start_moves = 0

    def _on_disconnected(self, event: EmulatorDisconnected) -> None:
        was_running = self._status is not Status.IDLE
        if was_running:
            self._close_episode("disconnected")
        if self._enabled:
            self.save()
        self._enabled = False
        self._harness = None
        self._can_save = False
        self._fast_applied = False  # the script puts the speed back itself
        self._spot_pinned = False  # save states don't outlive the link
        self._status = Status.IDLE
        if was_running:
            self._announce("disconnected")

    def _on_memory(self, event: MemoryObserved) -> None:
        """In manual mode the play clock drives the frames; learn every few of them."""
        if (
            self._busy
            or self._status is not Status.RUNNING
            or self._mode.ai_plays
            or not self._enabled
        ):
            self._last_frame = event.snapshot.frame
            return
        frame = event.snapshot.frame
        if self.episode is None:
            if self._ensure_runner() is None:
                return
            # The frame this event reports is the first one of the new go.
            self._manual_frames = 0
            self._last_frame = frame - 1
        runner = self._runner
        assert runner is not None
        self._manual_frames += max(0, frame - self._last_frame)
        self._last_frame = frame
        if self._manual_frames < self._frames_per_step:
            return
        held = self._observation.inputs.held_at(frame)
        frames, self._manual_frames = self._manual_frames, 0
        self._pick_skill()
        with app_work.timed("learn"):
            went_on = runner.observe_step(held, frames)
        self._total_steps += 1
        self._bus.publish(_stepped(frame, runner, None))
        if not went_on and runner.state is not None:
            self._record(runner.finish())

    # ------------------------------------------------------------ helpers

    def active_skill(self) -> str | None:
        """The goal step the AI is working on (its id), or None without one."""
        if self._goals is None or not self._goals.enabled:
            return None
        goal = self._goals.goal
        if goal is None or goal.is_complete:
            return None
        nxt = goal.next()
        return nxt.id if nxt is not None else None

    def _pick_skill(self) -> None:
        if isinstance(self._agent, SkillsLearner):
            self._agent.set_skill(self.active_skill())

    def _on_learned(self, transition: Transition) -> None:
        if transition.source == CHILD:
            self._demonstrations.add(transition)

    def _saved_brain(self, space: ActionSpace, narrow: ActionSpace) -> Brain:
        """The saved brain, on ``space``; or one learned on the moves without the
        diagonals, from before the game said it uses them (T-1194)."""
        assert self._store is not None and self._game_id is not None
        data = self._store.load(self._game_id)
        try:
            return Brain.from_dict(data, space=space)
        except ConfigurationError:
            if space == narrow:
                raise
            try:
                return Brain.from_dict(data, space=narrow)
            except ConfigurationError:
                pass
            raise

    def _widen(self, space: ActionSpace) -> None:
        """Play on ``space``, the moves with the diagonals after them (T-1194): a Q-table
        keeps what it learned; another learner starts afresh on them."""
        agent = self._agent
        if agent is None:
            return
        if isinstance(agent, QLearningAgent):
            agent.widen(space)
        else:
            self._agent = self._new_agent(space)
            log.info(
                "The %s learner cannot take new moves and keep what it learned, so it "
                "starts afresh on the new moves.",
                agent.algorithm,
            )
        if self._pupil is not None:
            self._use_pupil(self._pupil.on(space))
        self._runner = None  # a go is built on the moves it began with

    def _settle_diagonals(self) -> None:
        """At a go's end: once the game's answers settle whether it uses diagonals, keep
        the finding with what the AI knows of the game; where it does, the AI can now
        press them (T-1194). A shot that flies the way of two directions held shows that
        it does whatever the player's walk said: it may run one way and shoot between
        two (T-1218)."""
        knowledge = self._discovery.knowledge
        shots = self._shooting.crosses
        uses = True if shots else self._diagonals.uses
        if (
            knowledge is None
            or self._agent is None
            or uses is None
            or knowledge.diagonals
            or (knowledge.diagonals is False and not shots)
        ):
            return
        knowledge.diagonals = uses
        self._discovery.save()
        if not uses:
            log.info(
                "Holding two directions together moves the player as one of them alone "
                "does, so the AI keeps its moves."
            )
            return
        before = self._agent.space
        wide = before.with_diagonals()
        if wide is before:
            return
        self._widen(wide)
        log.info(
            "%s, so the AI can now press diagonals (%d more moves).",
            "With two directions held together a shot flew both ways at once"
            if shots
            else "Holding two directions together moves the player both ways at once",
            len(wide) - len(before),
        )

    def _check_looks(self) -> None:
        """At a go's end: where the pictures the game showed the player in say that the
        AI goes by something else's looks, it goes by the player's from the next go on
        (T-1240). The new watch that brings learns afresh what hurts: what the old one
        learned was about the other thing's touches."""
        knowledge = self._discovery.knowledge
        known = knowledge.player if knowledge is not None else None
        if knowledge is None or known is None or known.colours is None:
            return
        new = self._where.better(known.colours)
        if new is None:
            return
        log.info(
            "What the AI went by was not itself: it lay on the player on %d of %d pictures. "
            "From those it knows itself by %s, found on it on %d.",
            self._where.right(known.colours),
            self._where.pictures,
            new.describe(),
            self._where.right(new),
        )
        knowledge.player = replace(known, colours=new, checked=True)
        self._discovery.save()

    def _saved_fires(self, knowledge: Knowledge) -> FireAnswers:
        """What the game answered about its buttons' shots, as saved with it (T-1213);
        a record that cannot be read is set aside."""
        if knowledge.fires is None:
            return FireAnswers()
        try:
            return FireAnswers.from_dict(knowledge.fires)
        except ConfigurationError:
            knowledge.fires = None
            log.info(
                "The record of what the AI's buttons fire, as saved with this game, could "
                "not be read, so it asks the game afresh."
            )
            return FireAnswers()

    def _keep_fires(self) -> None:
        """At a go's end: the game's answers about its buttons' shots are kept with what
        the AI knows of it, when they changed and a shot was seen. A game that showed
        none is asked again in the next run: a weapon may come later (T-1213)."""
        knowledge = self._discovery.knowledge
        if knowledge is None or not self._shooting.any:
            return
        fires = self._shooting.to_dict()
        if fires == knowledge.fires:
            return
        knowledge.fires = fires
        self._discovery.save()

    def _diagonals_open(self) -> bool:
        """Whether the game has yet to say if it uses diagonals."""
        knowledge = self._discovery.knowledge
        return knowledge is not None and knowledge.diagonals is None

    def _new_agent(self, space: ActionSpace) -> Learner:
        name = Q_TABLE if self._algorithm == AUTO else self._algorithm
        return make_learner(name, space, self._settings, seed=self._seed)

    def _maybe_promote(self) -> None:
        """Under ``auto``, move a table that has grown big to a network."""
        agent = self._agent
        if (
            self._algorithm != AUTO
            or not isinstance(agent, QLearningAgent)
            or agent.known < self._promote_at
        ):
            return
        self._agent, _ = promote(agent, seed=self._seed)
        self._runner = None
        self._last_change = (
            f"The game got big ({agent.known} situations), so the AI moved from the simple "
            "table to a neural network, keeping what it learned."
        )
        self._announce("promoted")

    def _ensure_runner(self) -> EpisodeRunner | None:
        if self._runner is not None and self._runner.running:
            return self._runner
        if self._agent is None or self._encoder is None or not self._connection.is_connected:
            return None
        if self._runner is None:
            goes_back = self._can_save and self._ways_per_go > 0
            if goes_back and not self._back_said:
                self._back_said = True
                log.info(
                    "When the AI loses a life it goes back a little and tries small changes "
                    "to find a way past, up to %d time%s a go.",
                    self._ways_per_go,
                    "" if self._ways_per_go == 1 else "s",
                )
                if self._remember:
                    log.info(
                        "It remembers the best go it has played from the spot the goes "
                        "start from, by the rewards you set, and begins each go by playing "
                        "that way again."
                    )
                if self._stand_after:
                    log.info(
                        "It also goes back where it stays about one spot for %d steps "
                        "without losing a life (at a wall none is lost), to look for a "
                        "way on.",
                        self._stand_after,
                    )
                if self._look_ahead:
                    log.info(
                        "And when a thing of a kind that has cost it a life comes near, it "
                        "looks ahead: it plays what it is about to do off the record, and "
                        "where that would cost a life it goes back and looks for the way "
                        "past before the life is lost."
                    )
                if self._keeps_per_go:
                    log.info(
                        "All of that takes an AI that is sure which thing on the screen is "
                        "itself. Until it is, it still goes back after a life lost, up to "
                        "%d time%s a go: it plays other moves from a little before until "
                        "the life is kept, which needs only the life count.",
                        self._keeps_per_go,
                        "" if self._keeps_per_go == 1 else "s",
                    )
            self._runner = EpisodeRunner(
                self._connection,
                self._observation,
                self._bus,
                self._agent,
                self._encoder,
                frames_per_step=self._frames_per_step,
                max_steps=self.go_limits[0],
                gain_within=self.go_limits[1],
                harness=self._harness,
                unstick_after=self._unstick_after,
                unstick_buttons=(self._wake_button,) if self._wake_button else (),
                on_learned=self._on_learned,
                lookahead=self._lookahead,
                watched_setbacks=self._penalised,
                deaths=self._deaths,
                moments=Moments(BACK_SLOTS) if goes_back else None,
                route=self._route if goes_back and self._remember else None,
                ways_per_go=self._ways_per_go if goes_back else 0,
                search_share=self._search_share,
                keeps_per_go=self._keeps_per_go if goes_back else 0,
                way_seconds=self._way_seconds,
                way_clock=self._way_clock,
                give_up_after=GIVE_UP_AFTER,
                press_after=PRESS_AFTER if goes_back else 0,
                stand_after=self._stand_after if goes_back else 0,
                flat_out=self._flat_out,
                last_chance=goes_back,
                rise_worth_asking=self._discovery.rise_worth_asking if goes_back else None,
                rise_answered=self._discovery.rise_answered if goes_back else None,
                fall_worth_asking=self._discovery.fall_worth_asking if goes_back else None,
                fall_answered=self._discovery.fall_answered if goes_back else None,
                look_ahead=goes_back and self._look_ahead,
                holding=self._holding if goes_back else None,
                idle=self._idle if goes_back else None,
                dead_screens=self._dead_screens,
                diagonals=self._diagonals if goes_back and self._diagonals_open() else None,
                shooting=self._shooting if goes_back else None,
                where=self._where if goes_back else None,
                fell_at_once=self._discovery.fell_at_once,
                control_worth_asking=self._discovery.control_worth_asking if goes_back else None,
                control_answered=self._discovery.control_answered if goes_back else None,
                # A still screen is asked about before it is woken or the go given
                # up (T-1164), where the start is (T-1100) and saves can be made.
                ask_still=self._ask_before_waking and self._can_save,
                taught=self._taught() if goes_back else None,
                way_out=self._way_out if goes_back else None,
            )
            self._runner.set_start_listens(self._start_listens)
        self._busy = True
        try:
            # Between goes is the moment for a due button experiment (T-839): the
            # game is about to go back to the checkpoint anyway, and no go is mid-step.
            if self._mode.ai_plays and self._harness is not None:
                self._discovery.run_due_experiment()
                if self._probe_listening and not self._needs_wake:
                    with self._flat_out():
                        self._needs_wake = not self._listens()
                self._probe_listening = False
            if self._needs_wake and self._mode.ai_plays:
                with self._flat_out():
                    woken = self._wake_up_or_wait()
                if not woken:
                    return None  # training stopped: no go on a game that ignores the AI
            if self._mode.ai_plays and self._harness is not None and not self._player_checked:
                self._player_checked = True
                with self._flat_out():
                    self._find_player()
            if self._play_found is not None and self._mode.ai_plays:
                with self._flat_out():
                    self._start_in_play()
            self._update_watch()
            if self._doomed_suspect is not None and self._mode.ai_plays:
                suspect, self._doomed_suspect = self._doomed_suspect, None
                with self._flat_out():
                    self._move_start_past_loss(suspect)
            seeking = self._seek_play and self._mode.ai_plays and not self._spot_pinned
            self._runner.set_play_seeker(self._look_for_play if seeking else None)
            self._runner.set_before_play(self._before_play)
            practice = self._practice_now()
            if practice is not None:
                self._practised += 1
            self._runner.set_practice(practice, light=self._practised_go_is_light())
            self._say_balance()
            kind = self.next_go_kind
            self._runner.begin(
                restore=self._mode.ai_plays,
                own=kind != "route",
                handover=self._next_handover(kind),
            )
            self._discovery.begin_go()  # what moves from here on was moved by play (T-870)
        except EmulatorError:
            return None
        finally:
            self._busy = False
        return self._runner

    def _use_pupil(self, pupil: Pupil) -> None:
        self._pupil = pupil
        self._lessons_lead = pupil.trusted

    def _can_practise(self) -> bool:
        """Whether the AI's next go is practice (T-1263): asked for, on a console that
        shows its screen, in a game where a score pays for every rise. The rewards give
        that row only where lessons made sense too, not where ground is what pays."""
        return (
            self._practise
            and self._mode.ai_plays
            and self._can_see
            and self._rewards is not None
            and self._rewards.paid_score() is not None
        )

    def _practice_now(self) -> Practice | None:
        """The practice the next go is for, made where there is none for these moves."""
        if not self._can_practise() or self._agent is None or self._rewards is None:
            return None
        space = self._agent.space
        moves = len(space)
        if self._practice is not None and self._practice.policy.moves != moves:
            network, had = self._practice.policy, self._practice_moves
            likes = space.grown_from(had) if had is not None else None
            if likes and isinstance(network, Policy):
                log.info(
                    "The AI has %d more moves now. What it learned by practice stays, and "
                    "it begins with each of them as with the moves it is made of.",
                    len(likes),
                )
                self._practice = self._practice_of(network.wider(likes))
            else:
                log.info("The AI has other moves now, so its practice begins afresh on them.")
                self._practice = None
        self._practice_moves = space
        if self._practice is None:
            screen = grey(self._connection.call(lambda a: a.capture_frame()))
            rows, columns = screen.shape
            self._practice = self._practice_of(Policy((rows, columns), moves, seed=self._seed))
        if not self._practice_said:
            self._practice_said = True
            log.info(
                "A score pays in this game, so the AI practises: it plays every go by "
                "itself from what it sees, and learns from every step. It plays nothing "
                "remembered and goes back for nothing while it does."
            )
        return self._practice

    def _practised_go_is_light(self) -> bool:
        """Most goes of practice are light (T-1265). The first of a session and one now
        and then are whole: the app goes on finding out about buttons and values."""
        return self._practised > WHOLE_GOES and self._practised % WHOLE_GO_EVERY != 0

    def _practice_of(self, network: Policy, *, learns: bool = True) -> Practice:
        paid = self._rewards.paid_score if self._rewards is not None else lambda: None
        return Practice(network, score=paid, seed=self._seed, learns=learns)

    def _network(self) -> Policy | None:
        """What practice has learned, to be saved with the AI (T-1264)."""
        network = self._practice.policy if self._practice is not None else None
        return network if isinstance(network, Policy) and network.steps else None

    def _say_practice(self) -> None:
        practice = self._practice
        if practice is not None:
            log.info(
                "Practice after go %d: %s steps studied, %s waiting for the next round.",
                self._episodes,
                f"{practice.policy.steps:,}",
                f"{practice.waiting:,}",
            )

    def _new_way_out(self) -> WayOut | None:
        """Where the reward service can say which score pays, None without one."""
        return WayOut(self._rewards.paid_score) if self._rewards is not None else None

    def _taught(self) -> Taught | None:
        """Lessons for the goes (T-1247): where the reward service can say which score
        pays, with the AI's own learner of them."""
        if self._rewards is None or self._pupil is None or self._agent is None:
            return None
        self._pupil.follow(self._agent.space)
        return Taught(self._pupil, self._rewards.paid_score, seed=self._seed)

    def _say_lessons(self, result: EpisodeResult) -> None:
        """After a go: how the learner of lessons does, and once each time it begins or
        stops choosing the moves (T-1247)."""
        pupil = self._pupil
        if pupil is None or not (result.lessons or result.taught_steps):
            return
        log.info("Lessons after go %d: %s", self._episodes, pupil.describe())
        if pupil.trusted and not self._lessons_lead:
            log.info(
                "What the AI learned by trying its moves from the same moment has proved "
                "better than what it would do otherwise, so from the next go on that "
                "chooses its moves."
            )
        elif self._lessons_lead and not pupil.trusted:
            log.info(
                "What the AI learned from lessons no longer does better than what it would "
                "do otherwise, so it chooses as before again, and goes on learning from them."
            )
        self._lessons_lead = pupil.trusted

    @contextmanager
    def _flat_out(self) -> Iterator[None]:
        """Run the emulator at FAST_SPEED for a probe or search, then put it back (T-853).

        Nobody needs to watch the search at normal speed, and at normal speed its
        five-second steps are slow. Left alone when the emulator has no speed
        control, when it is already fast, or when the call is refused.
        """
        changed = False
        if not self._fast_applied and self._connection.is_connected:
            try:
                if self._connection.call(lambda a: a.capabilities().speed_control):
                    self._connection.call(lambda a: a.set_speed(FAST_SPEED))
                    changed = True
            except (EmulatorError, UnsupportedCapabilityError) as exc:
                log.warning("Could not speed the emulator up for the search: %s", exc)
        try:
            yield
        finally:
            if changed and self._connection.is_connected and not self._fast_applied:
                try:
                    self._connection.call(lambda a: a.set_speed(1.0))
                except (EmulatorError, UnsupportedCapabilityError) as exc:
                    log.warning("Could not put the emulator's speed back: %s", exc)

    def _listens(self) -> bool:
        """From the spot goes start from: do the AI's buttons change anything? (T-848)

        Asked at the first go after Start and after a go that ended stuck or by a
        reset, instead of waiting for goes to prove the game is ignoring the AI
        (a title demo keeps the screen moving for minutes). True when the probe
        can't be run, so nothing changes for an emulator without save states.
        """
        harness = self._harness
        if harness is None or not harness.has_checkpoint or not harness.available():
            return True
        harness.restore()
        try:
            probe = probe_inputs(self._connection, self._playing_buttons())
        except ConfigurationError as exc:
            log.info("Could not check whether the game listens: %s", exc)
            return True
        if not probe.matters:
            # A title demo moves everything by itself and ignores the pad, the real
            # score included: nothing the probe saw says anything about play (T-868).
            return False
        try:  # the same probe shows what moves by itself: doubt those guesses (T-855)
            self._discovery.doubt_self_moving(
                probe.self_moving,
                frame=self._observation.frame,
                start=(harness.slot, harness.taken),  # the spot it was played from (T-1188)
            )
        except (ConfigurationError, UnsupportedCapabilityError) as exc:
            log.info("Could not note the values that move by themselves: %s", exc)
        return True

    def _playing_buttons(self) -> tuple[str, ...]:
        """The buttons the AI plays with (its action space), else all of them."""
        names = tuple(b.name for b in self._connection.call(lambda a: a.buttons()))
        space = self._agent.space if self._agent is not None else None
        if space is None:
            return names
        return tuple(dict.fromkeys(n for i in range(len(space)) for n in space.buttons_for(i)))

    def _wake_up_or_wait(self) -> bool:
        """Get a deaf game going, or stop training rather than play a demo (T-852).

        A failed search is followed by a few seconds of letting the game run (an
        intro may still be playing) and another look; after ``DEAF_TRIES`` searches
        training ends with ``NOT_LISTENING``. Returns False when it ended.
        """
        for attempt in range(1, DEAF_TRIES + 1):
            if self._wake_up() or self._harness is None:
                return True
            if attempt == DEAF_TRIES:
                break
            self._connection.call(lambda a: a.step(DEAF_WAIT))
            self._checkpoint(self._harness)
            if self._listens():
                return True
        log.warning(NOT_LISTENING)
        self._status = Status.IDLE
        self._discovery.set_experiments_allowed(True)
        self._apply_speed()
        self._announce("not listening")
        return False

    def _eyes(self) -> ScreenWatch | None:
        """The training's watch, or a new one where it has none for the player as it is
        known now; None where the AI is not fairly sure which thing on the screen it is,
        or the console can't show its screen (T-976)."""
        knowledge = self._discovery.knowledge
        player = knowledge.player if knowledge is not None else None
        if player is None or player.confidence < Confidence.MEDIUM or not self._can_see:
            return None
        if self._watch is not None and self._watch.player == player:
            return self._watch
        watch = ScreenWatch(player)
        # Its firing lines are what the game answers, as it answers (T-1214).
        watch.lines = FiringLines(self._shooting)
        return watch

    def _update_watch(self) -> None:
        """Look at the screen during goes once the AI is fairly sure which thing it is (T-976)."""
        runner = self._runner
        if runner is None:
            return
        watch = self._eyes() if self._mode.ai_plays else None
        if watch is None:
            runner.set_watch(None)
            if self._encoder is not None:
                self._encoder.set_screen(None)
            return
        if self._watch is not watch:
            self._watch = watch
            log.info(
                "The AI will look at the screen every %d steps to learn what things are.",
                DEFAULT_LOOK_EVERY,
            )
        runner.set_watch(self._watch)
        if self._encoder is not None:
            # The brain reads the nearest moving thing and the nearest thing found to
            # hurt off the screen, beside the memory values (T-978).
            told = self._encoder.sees_screen
            self._encoder.set_screen(self._watch.parts)
            if not told:
                log.info("The AI's brain now also sees how far moving things are from it.")

    def _tell_roles(self) -> None:
        """Log what the AI now makes of things on the screen, when that changed (T-976)."""
        if self._watch is None:
            return
        for role in self._watch.news():
            log.info("On the screen: %s", role.describe())

    def _find_player(self) -> None:
        """Which thing on the screen is the AI? Found by pressing buttons (T-974).

        Runs once after Start, from the spot goes start from, in a game that
        listens; skipped when the game's knowledge already holds a fairly sure
        answer that says what the player looks like, and when the emulator can't
        show the screen from a save state. A sure answer saved before the AI
        learnt its own colours (T-987) is looked for once more, and kept if the
        second look is no better.
        """
        knowledge = self._discovery.knowledge
        if knowledge is None:
            return
        known = knowledge.player
        sure = known is not None and known.confidence >= Confidence.MEDIUM
        harness = self._harness
        if harness is None or not harness.has_checkpoint or not harness.available():
            return
        unseen = False  # known, but not in sight where the goes start (T-1208)
        if sure and known is not None and known.colours is not None:
            if self._spot_pinned or self._in_sight(harness, known):
                return
            unseen = True
            log.info(
                "The AI knows what it looks like, but it is not on the screen where the goes "
                "start: a title or a menu, most likely. It looks for where play begins."
            )
        harness.restore()
        try:
            found = find_player_in_game(self._connection, self._playing_buttons())
        except (ConfigurationError, UnsupportedCapabilityError) as exc:
            log.info("Could not look for itself on the screen: %s", exc)
            return
        if unseen and (found is None or len(found.buttons) < WAY_IN_BUTTONS):
            # Nothing, or a menu's cursor: play has not begun.
            if not self._way_in(harness):
                self._seek_play = True
            return
        if found is None:
            if not sure:
                log.info(
                    "Pressing the buttons moved nothing on the screen; the AI can't see itself yet."
                )
                # A title or a menu, most likely: one press of a button and a wait may
                # start the game (T-1139); else the goes look for it as they play, and
                # start where it is found (T-1124).
                if self._spot_pinned or not self._way_in(harness):
                    self._seek_play = True
            return
        if sure and (found.confidence < Confidence.MEDIUM or found.colours is None):
            return  # what it had is at least as good: kept
        if found.confidence >= Confidence.MEDIUM:
            log.info("Found itself on the screen. %s", found.describe())
        else:  # one button only: kept, and looked for again at the next Start
            log.info("Not sure yet which thing on the screen is the AI. %s", found.describe())
        if found.colours is not None:
            log.info(
                "It knows what it looks like (%s) and will pick itself out of every screen.",
                found.colours.describe(),
            )
        else:
            log.info(
                "It has no colours of its own to know itself by; it will follow itself "
                "from screen to screen instead."
            )
        if knowledge.player != found:
            knowledge.player = found
            self._discovery.save()

    def _in_sight(self, harness: ExperimentHarness, player: PlayerFinding) -> bool:
        """Is the known ``player`` on the screen where the goes start (T-1208)? The game
        runs on from there with nothing held, and its colours are looked for
        ``IN_SIGHT_LOOKS`` times. True too where that cannot be told. The game is put
        back at the start."""
        if player.colours is None:
            return True
        try:
            harness.restore()
            for _ in range(IN_SIGHT_LOOKS):
                shown = self._press_and_wait(None, 3)  # and the step it presses nothing for
                if shown is None or player.colours.find(shown) is not None:
                    return True
            return False
        except (ConfigurationError, UnsupportedCapabilityError, EmulatorError) as exc:
            log.info("Could not look for itself where the goes start: %s", exc)
            return True
        finally:
            with contextlib.suppress(EmulatorError):
                harness.restore()

    def _know_itself(self, finding: PlayerFinding) -> None:
        """Keep what was found of the AI on the screen with the game, unless what it
        knew is surer: fairly sure and with colours, and the finding not (T-1208)."""
        knowledge = self._discovery.knowledge
        if knowledge is None or knowledge.player == finding:
            return
        known = knowledge.player
        if known is not None and _sure_of_its_looks(known) and not _sure_of_its_looks(finding):
            return
        if known is not None and known.checked:
            # Its looks were learned in play, among what may wear others (T-1240).
            finding = replace(finding, colours=known.colours, checked=True)
        knowledge.player = finding
        self._discovery.save()

    def _way_in(self, harness: ExperimentHarness) -> bool:
        """From a start where nothing moves with the AI's buttons, press each button of
        the pad once and let the game run on (T-1139). Where, after a press and a wait,
        something answers to ``WAY_IN_BUTTONS`` buttons or more, play has begun: the
        goes start there from now on, and True. The press that leads to the thing
        answering to the most buttons is taken (the first button and the shortest wait
        among equals); a thing that answers to fewer (a menu's cursor) is waited past
        to the longer waits. Otherwise the start is put back as it was, and False.

        Where no single press leads into play, each new screen the presses led to
        (``WAY_IN_DEEPER`` at most; those the press changed most against waiting alone
        as long first, T-1158) is pressed from again the same way (T-1140); the first
        that leads into play ends the search. A screen already
        looked at (the same picture) is not looked at again: its answer stands.

        On Boss's Batman the goes started on the title, where one press of a button
        begins the game. Random presses went into the password screen instead, its
        letter cursor was taken for the AI (T-1124 takes what answers to one button),
        and every go after started on the password screen and never played. The start
        was in fact a black screen before the title: one press brings the title on,
        and Start pressed there begins the game.
        """
        caps = self._connection.call(lambda a: a.capabilities())
        if not caps.screen_capture:
            return False  # it could not see itself after a press anyway
        buttons = self._playing_buttons()
        # Every button of the pad is pressed, Start and Select too: they are left out
        # of play (the action space) but are what a title most often waits for.
        pad = tuple(self._connection.call(lambda a: a.buttons()))
        looked: dict[bytes, PlayerFinding | None] = {}
        # First presses that led to a screen not seen, each with the share of its
        # picture the press changed against waiting alone as long (T-1158).
        new: list[tuple[Button, int, float]] = []
        best: tuple[PlayerFinding, tuple[tuple[Button, int], ...]] | None = None
        try:
            harness.restore()
            looked[self._screen_now()] = None  # the start: nothing moves there
            alone: dict[int, Frame | None] = {}
            for waited in WAY_IN_WAITS:
                harness.restore()
                alone[waited] = self._press_and_wait(None, waited)
            best = self._press_each(harness, (), pad, buttons, looked, new, best, alone)
            # Pressed from again: the screens a press changed most, first (T-1158). A
            # screen the game came to by itself (a demo after a press that did nothing)
            # and a cursor moved differ little from waiting alone; the order reached
            # among equals.
            for button, waited, _ in sorted(new, key=lambda lead: -lead[2])[:WAY_IN_DEEPER]:
                if _plays(best):
                    break
                lead = ((button, waited),)
                best = self._press_each(harness, lead, pad, buttons, looked, None, best)
        except (ConfigurationError, UnsupportedCapabilityError, EmulatorError) as exc:
            log.info("Could not try the buttons one at a time: %s", exc)
            best = None
        finally:
            harness.restore()
        if best is None or not _plays(best):
            if best is not None:
                log.info(
                    "It pressed each button once and waited: at most %d button%s moved "
                    "anything (%s), a menu's cursor more likely than itself. The goes look "
                    "for it as they play.",
                    len(best[0].buttons),
                    "" if len(best[0].buttons) == 1 else "s",
                    ", ".join(sorted(best[0].buttons)),
                )
            else:
                log.info(
                    "It pressed each button once and waited, and again on %d new screen%s "
                    "that led to: nothing on the screen moved with its buttons. The goes "
                    "look for it as they play.",
                    min(len(new), WAY_IN_DEEPER),
                    "" if min(len(new), WAY_IN_DEEPER) == 1 else "s",
                )
            return False
        finding, presses = best
        self._note_before_play(harness, presses[:-1])
        self._connection.call(lambda a: a.load_state(PLAY_SLOT))
        self._checkpoint(harness)
        said = ", then ".join(f"{b.name} and {w} steps" for b, w in presses[:-1])
        last, waited = presses[-1]
        log.info(
            "It pressed each button once and waited: after pressing %s%s and %d steps of "
            "waiting it found itself. %s The goes start there from now on, where it plays.",
            f"{said}, then " if said else "",
            last.name,
            waited,
            finding.describe(),
        )
        if finding.colours is not None:
            log.info(
                "It knows what it looks like (%s) and will pick itself out of every screen.",
                finding.colours.describe(),
            )
        self._know_itself(finding)
        return True

    def _note_before_play(
        self, harness: ExperimentHarness, leads: Sequence[tuple[Button, int]] = ()
    ) -> None:
        """Before the goes' start is moved to PLAY_SLOT, where play begins: note what
        the start shows as the game runs on with nothing held, and the screen each of
        the presses ``leads`` led to (T-1216). The game is left anywhere."""
        try:
            harness.restore()
            shown = [self._press_and_wait(None, 3) for _ in range(IN_SIGHT_LOOKS)]
            harness.restore()
            shown += [self._press_and_wait(button, waited) for button, waited in leads]
            self._connection.call(lambda a: a.load_state(PLAY_SLOT))
            play = self._press_and_wait(None, 1)
            screens = self._before_play or BeforePlay()
            screens.saw([frame for frame in shown if frame is not None], play)
        except (ConfigurationError, UnsupportedCapabilityError, EmulatorError) as exc:
            log.info("Could not note what the screens before play look like: %s", exc)
            return
        self._before_play = screens if len(screens) else None

    def _press_each(
        self,
        harness: ExperimentHarness,
        lead: tuple[tuple[Button, int], ...],
        pad: tuple[Button, ...],
        buttons: tuple[str, ...],
        looked: dict[bytes, PlayerFinding | None],
        new: list[tuple[Button, int, float]] | None,
        best: tuple[PlayerFinding, tuple[tuple[Button, int], ...]] | None,
        alone: dict[int, Frame | None] | None = None,
    ) -> tuple[PlayerFinding, tuple[tuple[Button, int], ...]] | None:
        """From the start, the presses of ``lead`` and then each button of ``pad`` once,
        at each wait, and a look for the AI on a screen not looked at before (T-1139,
        T-1140). Notes in ``new`` the presses that led to a new screen, each with the
        share of the picture it changed against ``alone``, the pictures waiting alone as
        long showed (T-1158); returns the best of ``best`` and what was found, the spot
        of which is saved in PLAY_SLOT."""
        for button in pad:
            for waited in WAY_IN_WAITS:
                harness.restore()
                for b, w in lead:
                    self._press_and_wait(b, w)
                shown = self._press_and_wait(button, waited)
                screen = _screen_key(shown)
                if screen in looked:
                    found = looked[screen]
                else:
                    found = find_player_in_game(self._connection, buttons)
                    looked[screen] = found
                    if new is not None:
                        share = _changed_share(shown, (alone or {}).get(waited))
                        new.append((button, waited, share))
                if found is None:
                    continue
                if best is None or len(found.buttons) > len(best[0].buttons):
                    best = (found, (*lead, (button, waited)))
                    self._connection.call(lambda a: a.save_state(PLAY_SLOT))
                if len(found.buttons) >= WAY_IN_BUTTONS:
                    break  # play after this press: waiting longer adds nothing
        return best

    def _press_and_wait(self, button: Button | None, steps: int) -> Frame | None:
        """Hold ``button`` for one step (None: nothing, for as long), let go, and let
        the game run ``steps`` steps. Returns the picture the screen shows then."""
        frames = self._frames_per_step
        held = () if button is None else (button,)
        self._connection.call(lambda a: a.step(frames, pressed=held))
        self._connection.call(lambda a: a.set_input(()))
        result = self._connection.call(
            lambda a: a.step(steps * frames, pressed=(), screenshot=True)
        )
        return result.frame

    def _screen_now(self) -> bytes:
        return _screen_key(self._connection.call(lambda a: a.capture_frame()))

    def _look_for_play(self) -> bool:
        """Called by a go at the steps it looks for the AI on the screen (T-1124): from
        where the game is now, does a thing on the screen move with the AI's buttons?
        At the start nothing did: where something does, play has begun. The spot is
        saved, to start the goes from before the next go, and True tells the go to
        look no more. The game is left where it was either way."""
        runner, harness = self._runner, self._harness
        if runner is None or harness is None or not harness.available():
            return False
        try:
            found = find_player_in_game(self._connection, self._playing_buttons())
        except (ConfigurationError, UnsupportedCapabilityError) as exc:
            log.info("Could not look for itself on the screen: %s", exc)
            return False
        if found is None:
            return False
        if found.still and found.alone and len(found.buttons) < WAY_IN_BUTTONS:
            # On a screen where nothing moves by itself (a menu, a pause), a thing that
            # moves alone and answers to one button or two is a cursor more likely than
            # the AI: its row's two directions and a confirm. No start of play (T-1143):
            # the go looks on. Where the game goes on by itself, or the button moves the
            # world too (a racer's road rolls on when it speeds up), it is taken.
            go = self._episodes + 1
            if self._passed_over != go:
                self._passed_over = go
                log.info(
                    "%d steps into go %d one thing moved alone, with %s only (%d of %d "
                    "buttons), where nothing else moves: a menu's cursor more likely than "
                    "the AI. It looks on.",
                    runner.steps,
                    go,
                    ", ".join(sorted(found.buttons)),
                    len(found.buttons),
                    found.tried,
                )
            return False
        self._connection.call(lambda a: a.save_state(PLAY_SLOT))
        self._play_found = (found, self._episodes + 1, runner.steps)
        return True

    def _start_in_play(self) -> None:
        """A go found the AI on the screen (T-1124): the spot it was found at becomes the
        start of the goes, and what it found is what the AI knows of itself."""
        found, self._play_found = self._play_found, None
        harness = self._harness
        if found is None or harness is None or not harness.available():
            return
        finding, go, step = found
        self._note_before_play(harness)
        self._connection.call(lambda a: a.load_state(PLAY_SLOT))
        self._checkpoint(harness)
        self._seek_play = False
        log.info(
            "The goes started where nothing on the screen moved with the AI's buttons (a "
            "title or a menu, most likely). %d steps into go %d it found itself: %s The goes "
            "start there from now on, where it plays.",
            step,
            go,
            finding.describe(),
        )
        if finding.colours is not None:
            log.info(
                "It knows what it looks like (%s) and will pick itself out of every screen.",
                finding.colours.describe(),
            )
        self._know_itself(finding)

    def _wake_up(self) -> bool:
        """The game stopped listening: find the button that gets it going (T-844).

        Runs from where the game is now (the screen that ignores the AI). When a
        button works the game is left running after it and that spot becomes the
        checkpoint, so the goes after this one start inside the game. Returns
        False only when the search ran and found nothing.
        """
        self._needs_wake = False
        self._last_go = None
        harness = self._harness
        if harness is None or not harness.available():
            log.info("The game is not listening to the AI, and this emulator can't try buttons.")
            return True
        names = tuple(b.name for b in self._connection.call(lambda a: a.buttons()))
        playing = self._playing_buttons()
        if self._ask_before_waking and self._awake_at_start(harness, playing):
            return True
        log.info("The game is not listening to the AI; trying each button to get it going.")
        found = find_wake_button(self._connection, names, playing, first=self._wake_button)
        if found is None:
            return False
        self._wake_button = found
        knowledge = self._discovery.knowledge
        if knowledge is not None and knowledge.wake_button != found:
            knowledge.wake_button = found
            self._discovery.save()
        if self._runner is not None:
            self._runner.set_unstick_buttons((found,))
        self._checkpoint(harness)
        return True

    def _awake_at_start(self, harness: ExperimentHarness, playing: tuple[str, ...]) -> bool:
        """Before anything is pressed to wake the game: does it listen at the spot the
        goes start from (T-1100)?

        That the game ignores the AI is worked out from the goes: one in which nothing
        the AI sees changed from its first step, or two that ran alike. Both happen in
        a game that is listening too. An AI that believes nothing yet sees nothing
        change; two goes that lose a life at once run alike. Waking such a game pressed
        buttons from wherever the go had left it and made that the start of every go
        after: a spot a step from a crash, or the title screen behind a game over. So
        the game is asked first, from the start itself. Where its buttons matter there,
        nothing is pressed and the start stays; the game is left at the start. Where
        they do not, the game is put back to where it was and the search runs as before.
        """
        if not harness.has_checkpoint:
            return False
        try:
            self._connection.call(lambda a: a.save_state(ASKED_SLOT))
            harness.restore()
            listens = inputs_matter(self._connection, playing)
            if not listens:
                self._connection.call(lambda a: a.load_state(ASKED_SLOT))
        except (ConfigurationError, UnsupportedCapabilityError) as exc:
            log.info("Could not ask the game whether it listens where the goes start: %s", exc)
            return False
        if not listens:
            return False
        self._start_listens = True
        if self._runner is not None:
            self._runner.set_start_listens(True)
        log.info(
            "The last go looked as if the game were ignoring the AI. Asked at the spot the "
            "goes start from, the game does listen there, so nothing is pressed to get it "
            "going and the start stays where it is. Nothing the AI can see yet changes "
            "there: that is the AI's to learn, not the game's to be woken from."
        )
        return True

    def _prepare_checkpoint(self, *, opening: bool = False) -> None:
        """Every go in an AI mode restarts from where the child left the game.

        ``opening`` is a Start (not a change of mode while training runs): the first
        one since the game was connected takes up a way written down for the game,
        where there is one and its start can be found again (T-1065)."""
        if self._harness is None or not self._mode.ai_plays:
            return
        try:
            self._hold_the_game()
            harness = self._harness
            if not harness.available():
                return
            held = self._pin_held
            if (
                held is not None
                and held[0] is harness
                and harness.has_checkpoint
                and held[1] == harness.taken
            ):
                # The checkpoint is the pinned spot already, saved at the Start before
                # and not since (T-1063): the goes start where they did, and what was
                # worked out from there still holds, the way the AI remembers above all.
                harness.restore()
                return
            first = opening and self._way_untried and not self._spot_pinned
            if not (first and self._take_up_way(harness)):
                self._restore_spot()  # a pinned spot is where every go starts
                self._checkpoint(harness)
            # The Start has its spot: a way from before is taken up, or its spot is
            # saved over and its file gone. A link that dropped on the way here leaves
            # the file to the first Start on the next link (T-1067).
            self._way_untried = False
            self._pin_held = (harness, harness.taken) if self._spot_pinned else None
            self._early_losses = []
            self._doomed_cleared = None
            self._start_moves = 0
        except EmulatorError:
            pass  # link loss is announced by the connection service

    def _hold_the_game(self) -> None:
        """A link the play clock let run free (T-942) is held again before the AI's first
        step, so its steps stay one request per frame and restores land where they should."""
        if self._connection.call(lambda a: a.free_run):
            self._connection.call(lambda a: a.set_free_run(False))
            log.info("The game was running on its own for you; the AI holds it between steps.")

    def _close_episode(self, ended_by: str) -> None:
        runner = self._runner
        if runner is not None and runner.running:
            self._record(runner.finish(ended_by=ended_by))

    def _record(self, result: EpisodeResult) -> None:
        self._episodes += 1
        record = EpisodeRecord(self._episodes, self._mode, result, self._observation.frame)
        why = self._runner.last_reset if self._runner is not None else ""
        earners = describe_earned(result.earned, most=None)  # the whole breakdown (T-877)
        log.info(
            "Go %d ended by %s after %d steps (%d frames), %+.1f points%s%s%s%s%s%s%s%s%s",
            self._episodes,
            result.ended_by,
            result.steps,
            result.frames,
            result.reward,
            f", from {earners}" if earners else "",
            result.describe_own(),  # the brain's alone (T-1180)
            result.describe_remembered(),  # the way it began with (T-1015)
            result.describe_losses(),  # survival in the log (T-934)
            result.describe_ways(),  # and what going back came to (T-1009)
            result.describe_pressing(),  # and how often it pressed on (T-1011)
            result.describe_aim(),  # and how often it aimed at what it could hit (T-1222)
            result.describe_lessons(),  # and what it had of lessons (T-1246)
            f": {why}" if result.ended_by in ("reset", "game_over") and why else "",
        )
        if self._agent is not None and self._encoder is not None:
            # Which brain, how much it still guesses and what it sees (T-913): the user's
            # logs could not say why the AI played the same way go after go.
            log.info(
                "The brain after go %d: %s. %s It sees %s.",
                self._episodes,
                describe_algorithm(self._agent.algorithm)[0],
                self._agent.stats(),
                self._encoder.describe(),
            )
        self._say_lessons(result)
        if self._runner is not None and self._runner.practises:
            self._say_practice()
        self._history.append(record)
        if result.own and result.handover:
            log.info("%s", describe_handover(self._history))  # T-1185
        elif result.own:
            log.info("%s", describe_own(self._history))  # T-1180
        # Every tenth go from the twentieth: is the AI surviving longer? (T-934)
        if self._episodes >= 2 * DEFAULT_WINDOW and self._episodes % DEFAULT_WINDOW == 0:
            log.info("%s", describe_survival(tuple(self._history), DEFAULT_WINDOW))
            knowledge = self._discovery.knowledge
            seen = self._deaths.describe(knowledge)  # T-968
            if seen:
                log.info("%s", seen)
            if self._encoder is not None:
                # A sight before most deaths is read in fine steps from now on (T-979):
                # the user's AI died at one stretch of ground that shared its bucket
                # with the safe ground before it.
                for vid, b in self._encoder.look_closer(self._deaths.standouts()):
                    log.info(
                        "Where it keeps dying the AI now looks closer: %s around %d, "
                        "in steps of %d instead of %d.",
                        part_name(vid, knowledge),
                        b,
                        FINE_STEP,
                        bucket_span(b, self._encoder.bins),
                    )
            if self._watch is not None:
                log.info("%s", self._watch.describe())  # T-977
        self._deaths.end_go()
        self._note_listening(result)
        if not self._needs_wake:  # a go the game ignored says nothing about play (T-870)
            self._discovery.credit_played(frame=self._observation.frame)
        self._note_short_reset(result)
        self._note_doomed_start(result)
        if self._runner is not None:
            self._note_way_over(result, own_steps=self._runner.own_steps)
        if result.ended_by in ("stuck", "reset"):
            self._probe_listening = True  # ask the game directly next time (T-848)
        if self._agent is not None:
            self._policies.append((self._episodes, policy_of(self._agent)))
        self._tell_roles()
        self._bus.publish(EpisodeFinished(record))
        self._settle_diagonals()
        self._keep_fires()
        self._check_looks()
        self._maybe_promote()
        if self._connection.is_connected:
            self.save()

    def _note_listening(self, result: EpisodeResult) -> None:
        """Did this go show the game ignoring the AI? Then the next go starts by waking it."""
        runner = self._runner
        if runner is None or not self._mode.ai_plays:
            return
        if result.remembered and not runner.stuck_from_start:
            # A go that began by playing the way it remembers begins like the last one
            # by design (T-1015): that says nothing about the game ignoring the AI, and
            # the remedy for that (wherever the game is becomes the new start) would
            # throw the level's start away. The game is still asked directly after a
            # go that ends stuck or by a reset (T-848).
            self._last_go = None
            return
        this = (runner.fingerprint, runner.actions_varied)
        if self._start_listens:
            # The game has been asked at this very spot and listens (T-1100): what the
            # goes look like says nothing against that.
            self._last_go = this
            return
        # A go stuck part-way (the lives ran out) just needs the checkpoint back, which
        # the next go does anyway. One stuck from its first step, or two goes that ran
        # identically, mean the place the goes start from is not listening.
        if runner.stuck_from_start or (
            self._last_go is not None and goes_look_identical(self._last_go, this)
        ):
            self._needs_wake = True
        self._last_go = this

    def _note_short_reset(self, result: EpisodeResult) -> None:
        """Three goes in a row ended at once by the same values: they cycle (T-845)."""
        runner = self._runner
        ids = runner.last_reset_ids if runner is not None else ()
        if result.ended_by != "reset" or result.steps > RESET_SUSPECT_STEPS or not ids:
            self._short_resets = []
            return
        if self._short_resets and self._short_resets[-1] != ids:
            self._short_resets = []
        self._short_resets.append(ids)
        if len(self._short_resets) < RESET_SUSPECT_GOES:
            return
        self._short_resets = []
        try:
            self._discovery.doubt_reset(ids)
        except (ConfigurationError, UnsupportedCapabilityError) as exc:
            log.warning("Couldn't note the cycling values: %s", exc)

    def _note_doomed_start(self, result: EpisodeResult) -> None:
        """Three restored goes in a row losing their first life at the same early step:
        the spot they start from may lose it by itself; check at the next go (T-961)."""
        if result.own:
            return  # the brain's own go: no way back, so its losses say nothing here (T-1180)
        runner = self._runner
        step = result.first_setback_step
        if (
            runner is None
            or not runner.restored
            or not self._mode.ai_plays
            or step is None
            or step > DOOMED_START_STEPS
        ):
            self._early_losses = []
            return
        if self._early_losses and abs(self._early_losses[-1] - step) > DOOMED_STEP_SLACK:
            self._early_losses = []
        self._early_losses.append(step)
        if len(self._early_losses) < DOOMED_GOES:
            return
        suspect = max(self._early_losses)
        self._early_losses = []
        cleared = self._doomed_cleared
        if cleared is not None and abs(cleared - suspect) <= DOOMED_STEP_SLACK:
            return  # the start was already cleared of a loss at this step
        self._doomed_suspect = suspect

    def _penalised(self) -> frozenset[str]:
        """The values the person's own rewards penalise: what a death is (T-964)."""
        return self._rewards.penalised() if self._rewards is not None else frozenset()

    def _move_start_past_loss(self, steps: int) -> None:
        """Does the goes' start spot lose a life whatever is held? Then start after it (T-961).

        Runs from the checkpoint, holding no button, for ``steps`` steps (plus the
        slack), reading the values the deaths are counted on each step. No drop
        means the loss the goes had is the AI's doing, and nothing changes. A drop
        is run again holding each of the AI's buttons in turn (T-965): a button that
        keeps the life says the loss is the AI's to avoid, and nothing changes. A
        loss that comes whatever is held means the checkpoint was taken in a dying
        moment: the game is stepped on, holding nothing, until the AI's buttons
        change something again, and that spot becomes the checkpoint. The go about
        to begin restores it. After ``DOOMED_MOVES_MOST`` moves from one checkpoint
        the start stays put: a game that takes a life again and again whatever is
        held is not escaped by moving on.
        """
        harness = self._harness
        knowledge = self._discovery.knowledge
        if (
            harness is None
            or knowledge is None
            or not harness.has_checkpoint
            or not harness.available()
        ):
            return
        yours = tuple(knowledge.get(i) for i in sorted(self._penalised()) if i in knowledge)
        best = (knowledge.best(VariableKind.LIVES), knowledge.best(VariableKind.HEALTH))
        watched = yours or tuple(v for v in best if v is not None)
        if not watched:
            return
        if self._start_moves >= DOOMED_MOVES_MOST:
            self._doomed_cleared = steps
            log.info(
                "The goes' start has been moved %d times since this checkpoint was taken and "
                "the last %d goes still lost a life %d steps in: the game takes lives here "
                "whatever is held, so the start stays and the loss is the AI's to learn around.",
                self._start_moves,
                DOOMED_GOES,
                steps,
            )
            return
        capture = MemoryCapture(self._connection)
        lost_at = self._loss_holding(capture, watched, (), steps + DOOMED_STEP_SLACK)
        if lost_at is None:
            self._doomed_cleared = steps
            log.info(
                "The spot the goes start from keeps its lives for %d steps holding nothing: "
                "the life the last %d goes lost at step %d is the AI's doing.",
                steps + DOOMED_STEP_SLACK,
                DOOMED_GOES,
                steps,
            )
            return
        playing = set(self._playing_buttons())
        buttons = [b for b in self._connection.call(lambda a: a.buttons()) if b.name in playing]
        for button in buttons:
            if self._loss_holding(capture, watched, (button,), lost_at + DOOMED_STEP_SLACK) is None:
                self._doomed_cleared = steps
                log.info(
                    "The spot the goes start from loses a life %d steps in holding nothing, "
                    "but keeps it holding %s: the life the last %d goes lost at step %d is "
                    "the AI's to avoid.",
                    lost_at,
                    button.label,
                    DOOMED_GOES,
                    steps,
                )
                return
        harness.restore()
        frames = self._frames_per_step
        self._connection.call(lambda a: a.step(frames * lost_at, pressed=()))
        waited = 0
        for _ in range(DOOMED_LISTEN_MOST):
            try:
                if probe_inputs(self._connection, self._playing_buttons()).matters:
                    break
            except ConfigurationError:
                break
            self._connection.call(lambda a: a.step(frames * DOOMED_LISTEN_STEPS, pressed=()))
            waited += DOOMED_LISTEN_STEPS
        self._checkpoint(harness)
        self._doomed_cleared = None  # a new start: its losses are its own to check
        self._start_moves += 1
        log.info(
            "The spot the goes start from loses a life by itself, %d steps in, whatever is "
            "held (the last %d goes all lost one there): the goes now start %d steps later, "
            "where the game listens to the AI again.",
            lost_at,
            DOOMED_GOES,
            lost_at + waited,
        )

    def _loss_holding(
        self,
        capture: MemoryCapture,
        watched: Sequence[Variable],
        held: tuple[Button, ...],
        steps: int,
    ) -> int | None:
        """From the checkpoint, holding ``held``: the step a watched value first drops at,
        within ``steps``; None when none does. Leaves the game where the run ended."""
        harness = self._harness
        assert harness is not None
        frames = self._frames_per_step
        harness.restore()
        values = [v.decode(capture.capture(0)) for v in watched]
        for step in range(1, steps + 1):
            self._connection.call(lambda a: a.step(frames, pressed=held))
            snapshot = capture.capture(step * frames)
            now = [v.decode(snapshot) for v in watched]
            if any(n < was for n, was in zip(now, values, strict=True)):
                return step
            values = now
        return None

    def _announce(self, reason: str) -> None:
        self._bus.publish(TrainingStateChanged(self._status, self._mode, reason))


class GoLeft(NamedTuple):
    """What a go in progress has left (T-1046)."""

    steps: int  # own steps before it ends for its length
    unpaid: bool  # whether those are steps with nothing paid: being paid puts the end off


def until_over_most_steps(frames_per_step: int) -> int:
    """The most steps of its own a go that lasts until the game is over may last
    (T-1044): ``UNTIL_OVER_MOST_FRAMES`` of console time, at least one step."""
    if (
        isinstance(frames_per_step, bool)
        or not isinstance(frames_per_step, int)
        or frames_per_step < 1
    ):
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    return max(1, UNTIL_OVER_MOST_FRAMES // frames_per_step)


def goes_look_identical(
    earlier: tuple[tuple[str, ...], bool], later: tuple[tuple[str, ...], bool]
) -> bool:
    """Same states step for step, both long enough, both with the AI varying its buttons."""
    states_a, varied_a = earlier
    states_b, varied_b = later
    return varied_a and varied_b and len(states_a) >= IDENTICAL_GO_STEPS and states_a == states_b


def _stepped(frame: int, runner: EpisodeRunner, decision: Decision | None) -> TrainingStepped:
    state = runner.last_state
    return TrainingStepped(
        frame,
        runner.last_buttons,
        decision,
        step=runner.steps,
        reward=runner.last_reward,
        situation=state.key if state is not None else "",
    )


def _check_algorithm(name: str) -> None:
    if name not in algorithm_choices():
        raise ConfigurationError(
            f"There is no learning algorithm called {name!r} "
            f"(choices: {', '.join(algorithm_choices())})."
        )


def _goes(n: int) -> str:
    return "go" if n == 1 else "goes"


__all__ = [
    "BACK_SLOTS",
    "CHECKPOINT_SLOT",
    "GIVE_UP_AFTER",
    "IDENTICAL_GO_STEPS",
    "KEEPS_PER_GO",
    "PRESS_AFTER",
    "RESET_SUSPECT_GOES",
    "RESET_SUSPECT_STEPS",
    "SEARCH_SHARE",
    "UNTIL_OVER_MOST_FRAMES",
    "WAYS_PER_GO",
    "WAY_FORMAT",
    "WAY_SECONDS",
    "EpisodeFinished",
    "TrainingService",
    "TrainingStateChanged",
    "TrainingStepped",
    "goes_look_identical",
    "until_over_most_steps",
    "way_slot",
]
