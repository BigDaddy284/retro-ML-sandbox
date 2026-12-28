"""Reward service: the live reward profile for the connected game.

While a game is connected it keeps one :class:`RewardProfile` (loaded from
the :class:`RewardStore` or started fresh), fills it from the knowledge as
discoveries arrive (DESIGN.md §5.4), turns every detected event into a
reward (:class:`RewardEarned`) that the learner and the UI can use, keeps
a :class:`RewardTally`, and offers the child's controls, which save the
profile and announce :class:`RewardProfileChanged`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

from retro_ai_lab.core import ConfigurationError, UnsupportedCapabilityError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards.buttons import ensure_button_rows
from retro_ai_lab.rewards.exploitation import ExploitDetector, ExploitWarning
from retro_ai_lab.rewards.ground import GROUND_ID, ensure_ground_row
from retro_ai_lab.rewards.model import Behaviour, RewardProfile
from retro_ai_lab.rewards.own import is_own, own_behaviour, own_id
from retro_ai_lab.rewards.personalities import Personality, apply_personality
from retro_ai_lab.rewards.score_rises import (
    SCORE_FIRES_NOTE,
    SCORE_RISES_ID,
    SCORE_RISES_NOTE,
    ensure_score_rises_row,
    in_jumps,
    round_sums,
    seldom_falls,
)
from retro_ai_lab.rewards.suggestions import (
    RelationshipWatch,
    SuggestionReport,
    apply_suggestions,
    rule_key,
)
from retro_ai_lab.rewards.tally import RewardTally
from retro_ai_lab.services.connection import (
    ConnectionService,
    EmulatorConnected,
    EmulatorDisconnected,
)
from retro_ai_lab.services.discovery import DiscoveryService, DiscoveryUpdated, game_id_for
from retro_ai_lab.services.observer import ButtonsHeld, GroundCovered
from retro_ai_lab.storage.rewards import RewardStore
from retro_ai_lab.understanding.events import EventKind, GameEvent
from retro_ai_lab.understanding.knowledge import (
    DIGIT_ENCODINGS,
    Variable,
    VariableKind,
    belief_rank,
    is_mover,
    plain_names,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RewardEarned:
    frame: int
    amount: float
    behaviour_ids: tuple[str, ...]
    event: GameEvent
    names: tuple[str, ...] = ()  # the behaviours' names, same order as the ids (T-857)
    shares: tuple[float, ...] = ()  # what each behaviour gave, same order as the ids


@dataclass(frozen=True, slots=True)
class PaidAgain:
    """What a go played straight through would be paid here and this go is not
    (T-1028): it was put back to a saved moment and is getting again what it was paid
    for before (ground, a progress number or the score up to the go's best, a switch
    flipped the first time). Nobody is paid. It is for whoever keeps the story of
    the go, so that a go that went back can be held against one that did not."""

    frame: int
    amount: float
    behaviour_ids: tuple[str, ...]
    shares: tuple[float, ...] = ()  # what each behaviour would give, same order


@dataclass(frozen=True, slots=True)
class MomentSaved:
    """The runner saved the game to go back to (T-1028). ``step`` is how many steps of
    the go's story had been played, and names the moment."""

    step: int


@dataclass(frozen=True, slots=True)
class WentBack:
    """The runner put the game back to the moment saved at ``step`` (T-1028): the
    story of the go is what had been played by then."""

    step: int


@dataclass(frozen=True, slots=True)
class GoStarted:
    """A go began (T-878): progress and score start earning from scratch.

    ``in_play`` is False where the go starts on a screen where nothing moves with the
    AI's buttons (a title, a menu) and looks for play as it goes (T-1124, T-1145).

    ``still`` says the screen has not been seen to scroll for a good while as the go
    starts (T-1152, ``Ground.still``): there is no new ground to be got to by going
    anywhere, whatever scrolled before.

    ``fires`` says the game has shown that the AI's buttons fire shots (T-1226).
    """

    frame: int
    in_play: bool = True
    still: bool = False
    fires: bool = False


# Events that pay only past the go's best so far (T-878): a step back and forward
# again is not progress, and a value that resets on death is not progress either.
PAST_BEST_KINDS = frozenset({EventKind.PROGRESS, EventKind.SCORE_GAIN})
# Events that pay the first time in a go (T-994). A switch has no "further", only a
# first time: paid at every flip, the two flags a jump button flips earned about 80
# points a go on the practice game, for jumping on the spot.
ONCE_A_GO_KINDS = frozenset({EventKind.FLAG_ON, EventKind.FLAG_OFF})


@dataclass(frozen=True, slots=True)
class RewardProfileChanged:
    """The profile changed: new suggestions, or a person used a control.

    ``stopped`` holds rows still in the profile that no longer pay for what they paid
    before (T-1134): one pointed at another value (the score row following a new
    best score guess) or switched off. What they paid until now counts no longer,
    as with a row removed.
    """

    added: tuple[str, ...]
    updated: tuple[str, ...]
    removed: tuple[str, ...]
    reason: str  # "suggestions", "control", "personality", "loaded"
    stopped: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExploitSuspected:
    """The AI looks like it is farming rewards instead of progressing."""

    frame: int
    warning: ExploitWarning


class RewardService:
    def __init__(
        self,
        connection: ConnectionService,
        discovery: DiscoveryService,
        bus: EventBus,
        *,
        store: RewardStore | None = None,
        tally_capacity: int = 1000,
        exploit_window: int = 3600,
        exploit_min_reward: float = 20.0,
    ) -> None:
        self._connection = connection
        self._discovery = discovery
        self._bus = bus
        self._store = store
        self._profile: RewardProfile | None = None
        self._tally = RewardTally(tally_capacity)
        self._enabled = False
        self._saves = 0
        self._exploit_window = exploit_window
        self._exploit_min_reward = exploit_min_reward
        self._detector: ExploitDetector | None = None
        self._warnings: list[ExploitSuspected] = []
        self._watch = RelationshipWatch()
        self._current: ExploitSuspected | None = None
        self._held: frozenset[str] = frozenset()  # the step before's buttons (T-874)
        # Goes begun in play (T-1145) and whether any ground was covered since the game
        # was connected (T-1089): after a whole go with none, every rise of the score pays. Ground
        # walked on a screen that never scrolls does not count here (T-1144): in a game
        # played on one screen the score is the game's own measure of doing well.
        self._goes = 0
        self._in_play = False  # the go now started in play (T-1148)
        self._fires = False  # the last go began with buttons known to fire (T-1226)
        self._ground = False
        self._best: dict[str, int] = {}  # per go: the best each progress/score reached
        self._happened: set[tuple[EventKind, str | None]] = set()  # per go: switches paid
        # The same two for the story of the go (T-1028): they go back with the game
        # when it is put back to a saved moment, where the go's own stay. What they
        # were at each saved moment is kept by the moment's step.
        self._story_best: dict[str, int] = {}
        self._story_happened: set[tuple[EventKind, str | None]] = set()
        self._moments: dict[int, tuple[dict[str, int], frozenset[tuple[EventKind, str | None]]]]
        self._moments = {}
        bus.subscribe(MomentSaved, self._on_moment_saved)
        bus.subscribe(WentBack, self._on_went_back)
        bus.subscribe(EmulatorConnected, self._on_connected)
        bus.subscribe(EmulatorDisconnected, self._on_disconnected)
        bus.subscribe(ButtonsHeld, self._on_buttons_held)
        bus.subscribe(GroundCovered, self._on_ground_covered)
        bus.subscribe(GoStarted, self._on_go_started)
        bus.subscribe(DiscoveryUpdated, self._on_discovery)

    # ------------------------------------------------------------ queries

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def profile(self) -> RewardProfile | None:
        """The connected game's profile (kept readable after disconnect)."""
        return self._profile

    @property
    def tally(self) -> RewardTally:
        return self._tally

    @property
    def store(self) -> RewardStore | None:
        return self._store

    @property
    def saves(self) -> int:
        return self._saves

    @property
    def warnings(self) -> tuple[ExploitSuspected, ...]:
        """Every exploitation warning raised since connect."""
        return tuple(self._warnings)

    @property
    def current_warning(self) -> ExploitSuspected | None:
        """The warning still in force, if play has not moved on since."""
        return self._current

    def summary(self) -> str:
        if self._profile is None or not self._enabled:
            return "No game to reward."
        n = self._profile.active_count()
        return f"{n} reward{'s' if n != 1 else ''} switched on; {self._tally.total:+.1f} earned."

    # ------------------------------------------------------------ controls

    def increase(self, behaviour_id: str) -> Behaviour:
        return self._control(self._require().increase(behaviour_id))

    def decrease(self, behaviour_id: str) -> Behaviour:
        return self._control(self._require().decrease(behaviour_id))

    def set_value(self, behaviour_id: str, value: float) -> Behaviour:
        return self._control(self._require().set_value(behaviour_id, value))

    def set_enabled(self, behaviour_id: str, enabled: bool) -> Behaviour:
        profile = self._require()
        was = profile.get(behaviour_id).enabled
        behaviour = profile.set_enabled(behaviour_id, enabled)
        stopped = (behaviour.id,) if was and not behaviour.enabled else ()
        self._announce(RewardProfileChanged((), (behaviour.id,), (), "control", stopped))
        return behaviour

    def reset_to_suggested(self, behaviour_id: str | None = None) -> None:
        profile = self._require()
        profile.reset_to_suggested(behaviour_id)
        ids = (behaviour_id,) if behaviour_id is not None else profile.ids()
        self._announce(RewardProfileChanged((), ids, (), "control"))

    def own(self) -> tuple[Behaviour, ...]:
        """The rewards a person added themselves (T-860)."""
        profile = self._profile
        if profile is None:
            return ()
        return tuple(b for b in profile if is_own(b.id))

    def paid_score(self) -> Variable | None:
        """The value every rise of which pays (T-1089): None while no row does so, or it
        is switched off or pays nothing. What lessons go by (T-1247)."""
        profile, knowledge = self._profile, self._discovery.knowledge
        row = profile.find(SCORE_RISES_ID) if self._enabled and profile is not None else None
        if row is None or not row.enabled or row.value <= 0 or knowledge is None:
            return None
        paid = row.trigger.variable_id
        return knowledge.get(paid) if paid is not None and paid in knowledge else None

    def penalised(self) -> frozenset[str]:
        """The values a person's own rewards penalise most: what a death is to them (T-964).

        An own reward with a value below zero on a value going down (or up) names
        a byte the person watches for harm. Of those, the life counts and health
        values (by the AI's kind guess) are the deaths; when none is life-like, the
        value with the heaviest penalty is (T-967: the user's "x position goes down"
        at -2 beside "Lifes goes down" at -20 made every step back a death). The
        survival count and the check of a start spot that loses a life by itself
        follow the answer before any guess.
        """
        penalties: dict[str, float] = {}
        for b in self.own():
            variable_id = b.trigger.variable_id
            if b.enabled and b.value < 0 and variable_id:
                penalties[variable_id] = min(penalties.get(variable_id, 0.0), b.value)
        if not penalties:
            return frozenset()
        knowledge = self._discovery.knowledge
        life_like = frozenset(
            i
            for i in penalties
            if knowledge is not None
            and i in knowledge
            and knowledge.get(i).kind in (VariableKind.LIVES, VariableKind.HEALTH)
        )
        if life_like:
            return life_like
        heaviest = min(penalties.values())
        return frozenset(i for i, value in penalties.items() if value == heaviest)

    def add_own(
        self, variable_id: str, *, goes_up: bool, value: float, name: str | None = None
    ) -> Behaviour:
        """Reward ``variable_id`` going up (or down) by ``value`` every step it does (T-860)."""
        profile = self._require()
        knowledge = self._discovery.knowledge
        if knowledge is None or variable_id not in knowledge:
            raise ConfigurationError("The AI does not know that value.")
        var = knowledge.get(variable_id)
        if profile.find(own_id(variable_id, goes_up)) is not None:
            raise ConfigurationError("That reward is already there.")
        if name is None:
            offered = knowledge.offered()
            name = plain_names(offered).get(variable_id, var.display_name)
        behaviour = own_behaviour(var, name, goes_up, value)
        profile.add(behaviour)
        self._ask_for_own()
        self._announce(RewardProfileChanged((behaviour.id,), (), (), "control"))
        return behaviour

    def remove_own(self, behaviour_id: str) -> None:
        """Take out a reward a person added (only those)."""
        profile = self._require()
        if not is_own(behaviour_id):
            raise ConfigurationError("Only a reward you added can be removed.")
        profile.remove(behaviour_id)
        self._ask_for_own()
        self._announce(RewardProfileChanged((), (), (behaviour_id,), "control"))

    def dismiss(self, behaviour_id: str) -> str:
        """Take a row out for good (T-943): the rule behind it is remembered, so the AI's
        next guess of the same kind brings no row of that name back. Returns the key."""
        profile = self._require()
        behaviour = profile.get(behaviour_id)
        if is_own(behaviour_id):
            raise ConfigurationError("A reward you added is removed, not dismissed.")
        key = behaviour_id
        var_id = behaviour.trigger.variable_id
        knowledge = self._discovery.knowledge
        # The score's every rise (T-1089) is no rule kept for memory: its own id is.
        if var_id is not None and behaviour_id == SCORE_RISES_ID:
            var_id = None
        if var_id is not None and knowledge is not None and var_id in knowledge:
            key = rule_key(behaviour.trigger.kind, knowledge.get(var_id).kind)
        profile.dismiss(key)
        profile.remove(behaviour_id)
        self._ask_for_own()
        self._announce(RewardProfileChanged((), (), (behaviour_id,), "control"))
        return key

    def suggest_again(self) -> SuggestionReport:
        """Forget every dismissal (T-943) and bring the suggested rows back."""
        profile = self._require()
        profile.bring_back()
        session = self._connection.session
        buttons: tuple[str, ...] = ()
        if session is not None:
            buttons, _ = ensure_button_rows(profile, session.buttons)
            if buttons:
                self._announce(RewardProfileChanged(buttons, (), (), "control"))
        report = self.refresh_suggestions()
        return replace(report, added=buttons + report.added) if buttons else report

    def _ask_for_own(self) -> None:
        """Tell the detector which values the person's own rewards watch."""
        profile = self._profile
        ids: set[str] = set()
        if profile is not None:
            for b in profile:
                if b.trigger.kind in (EventKind.UP, EventKind.DOWN) and b.trigger.variable_id:
                    ids.add(b.trigger.variable_id)
        self._discovery.ask_for(ids)

    def choose_personality(self, which: str | Personality) -> Personality:
        profile = self._require()
        chosen = apply_personality(profile, which)
        self._announce(RewardProfileChanged((), profile.ids(), (), "personality"))
        return chosen

    def refresh_suggestions(self) -> SuggestionReport:
        """Bring the profile in line with the knowledge now."""
        profile = self._require()
        knowledge = self._discovery.knowledge
        if knowledge is None or knowledge.game_id != profile.game_id:
            return SuggestionReport((), (), ())
        was_on = {b.id for b in profile if b.enabled}
        report = apply_suggestions(profile, knowledge)
        if profile.find(SCORE_RISES_ID) is not None or self._may_add_score_row():
            # The row follows the AI's best score guess; and it is added as soon as the
            # score guess has risen in jumps, not at the next go's start (T-1148).
            self._score_by_rises()
        if not report.is_empty:
            # A person's row whose value is gone is switched off, not removed (T-1134).
            off = tuple(
                bid for bid in report.updated if bid in was_on and not profile.get(bid).enabled
            )
            self._announce(
                RewardProfileChanged(
                    report.added, report.updated, report.removed, "suggestions", off
                )
            )
        return report

    def replace(self, profile: RewardProfile) -> None:
        """Swap in another profile for the same game (loading a saved AI)."""
        current = self._require()
        if profile.game_id != current.game_id:
            raise ConfigurationError(
                f"Those rewards are for {profile.game_id!r}, not the connected game."
            )
        self._profile = profile
        self._detector = ExploitDetector(
            profile,
            self._tally,
            window=self._exploit_window,
            min_reward=self._exploit_min_reward,
        )
        self._warnings.clear()
        self._current = None
        self._ask_for_own()
        self._announce(RewardProfileChanged((), profile.ids(), (), "loaded"))

    def save(self) -> Path | None:
        if self._store is None or self._profile is None:
            return None
        path = self._store.save(self._profile)
        self._saves += 1
        return path

    # ------------------------------------------------------------- events

    def _on_connected(self, event: EmulatorConnected) -> None:
        info = event.game_info
        game_id = game_id_for(info.system, info.title, info.rom_hash)
        self._tally.reset()
        self._best.clear()
        self._happened.clear()
        self._forget_story()
        self._goes = 0
        self._in_play = False
        self._ground = False
        self._enabled = event.capabilities.memory_read
        if not self._enabled:
            self._profile = None
            return
        if self._store is not None:
            try:
                self._profile = self._store.load_or_new(game_id)
            except ConfigurationError:
                self._profile = RewardProfile(game_id)  # a damaged file: start over
        else:
            self._profile = RewardProfile(game_id)
        self._detector = ExploitDetector(
            self._profile,
            self._tally,
            window=self._exploit_window,
            min_reward=self._exploit_min_reward,
        )
        self._warnings.clear()
        self._current = None
        self._watch.reset()
        self._held = frozenset()
        ensure_button_rows(self._profile, event.buttons)  # a row per button (T-874)
        self._ask_for_own()
        self._bus.publish(RewardProfileChanged((), self._profile.ids(), (), "loaded"))
        self.refresh_suggestions()

    def _on_disconnected(self, event: EmulatorDisconnected) -> None:
        if self._enabled:
            self.save()
        self._enabled = False

    def _on_discovery(self, update: DiscoveryUpdated) -> None:
        if not self._enabled or self._profile is None:
            return
        if update.added or update.changed or self._relationships_moved(update):
            self.refresh_suggestions()
        for game_event in update.events:
            self._score(game_event)
        if update.events:
            self._watch_for_exploits(max(e.frame for e in update.events))

    # ------------------------------------------------------------ helpers

    def _relationships_moved(self, update: DiscoveryUpdated) -> bool:
        """Only a change among the confident relationships is worth a rebuild (T-842)."""
        knowledge = self._discovery.knowledge
        if not update.relationships or knowledge is None:
            return False
        return self._watch.changed(knowledge)

    def _on_go_started(self, event: GoStarted) -> None:
        # Only goes that start in play count (T-1145): what rises on a title the AI
        # cannot get past (a menu's counter) is no measure of playing well.
        self._goes += int(event.in_play)
        self._in_play = event.in_play
        self._fires = event.fires
        # Where the screen has stood still for a good while, the ground covered on it
        # once is no ground to be had now (T-1152): a game of one screen that slid in
        # a new round while the player could not be steered, or a scroller's room
        # that stands still. The score is how to tell there, as on one screen.
        if event.still:
            self._ground = False
        if self._may_add_score_row():
            self._score_by_rises()
        self._best.clear()
        self._happened.clear()
        self._forget_story()
        # A go starts from its checkpoint with nothing held the step before: its first
        # step is not a repeat of the last go's last buttons (T-983 turned this up).
        self._held = frozenset()

    def _forget_story(self) -> None:
        self._story_best.clear()
        self._story_happened.clear()
        self._moments.clear()

    def _on_moment_saved(self, event: MomentSaved) -> None:
        self._moments[event.step] = (dict(self._story_best), frozenset(self._story_happened))

    def _on_went_back(self, event: WentBack) -> None:
        """The story's counts are what they were at the moment gone back to (T-1028);
        the go's stay. Moments saved after it are no longer the story. A moment nobody
        named changes nothing: the story then earns nothing the go does not."""
        kept = self._moments.get(event.step)
        if kept is None:
            return
        self._story_best, self._story_happened = dict(kept[0]), set(kept[1])
        for step in [step for step in self._moments if step > event.step]:
            del self._moments[step]

    @staticmethod
    def _beats_best(best: dict[str, int], game_event: GameEvent) -> bool:
        """Remember the value and say whether it is the best so far (T-878)."""
        key, value = game_event.variable_id, game_event.after
        if key is None or value is None:
            return True
        had = best.get(key)
        if had is None or value > had:
            best[key] = value
            return True
        return False

    @staticmethod
    def _first_time(happened: set[tuple[EventKind, str | None]], game_event: GameEvent) -> bool:
        """Remember the switch and say whether it went this way before (T-994)."""
        key = (game_event.kind, game_event.variable_id)
        if key in happened:
            return False
        happened.add(key)
        return True

    def _score(self, game_event: GameEvent, *, again: bool = False) -> None:
        """Pay for ``game_event``. ``again``: the go has been paid for it before it was
        put back, and only its story has it coming (T-1028): announced, not paid."""
        assert self._profile is not None
        if self._is_score_rise(game_event):
            # A rise of the score pays past the go's best, as a jump does (T-1089); its
            # own key, so that a jump and the rise it is are both judged.
            rise = replace(game_event, variable_id=f"{SCORE_RISES_ID}:{game_event.variable_id}")
            told = self._beats_best(self._story_best, rise)
            if not self._beats_best(self._best, rise):
                if not told:
                    return
                again = True
        if game_event.kind in PAST_BEST_KINDS:
            # Both counts see every event; the story's is never ahead of the go's.
            told = self._beats_best(self._story_best, game_event)
            if not self._beats_best(self._best, game_event):
                if not told:
                    return
                again = True
        if game_event.kind in ONCE_A_GO_KINDS:
            told = self._first_time(self._story_happened, game_event)
            if not self._first_time(self._happened, game_event):
                if not told:
                    return
                again = True
        matched = self._profile.matching(game_event)
        if not matched:
            return
        amount = float(sum(b.value for b in matched))
        ids = tuple(b.id for b in matched)
        shares = tuple(float(b.value) for b in matched)
        if again:
            if amount != 0.0:
                self._bus.publish(PaidAgain(game_event.frame, amount, ids, shares))
            return
        self._tally.record(game_event.frame, amount, ids, shares=shares)
        if amount != 0.0:
            names = tuple(b.name for b in matched)
            self._bus.publish(
                RewardEarned(game_event.frame, amount, ids, game_event, names, shares)
            )

    def _is_score_rise(self, game_event: GameEvent) -> bool:
        if game_event.kind is not EventKind.UP or self._profile is None:
            return False
        row = self._profile.find(SCORE_RISES_ID)
        return row is not None and row.trigger.variable_id == game_event.variable_id

    def _may_add_score_row(self) -> bool:
        """In a go begun in play, after a whole go begun in play, with no ground covered
        on a screen that scrolls (T-1089, T-1144, T-1145) since the screen last stood
        still at a go's start (T-1152); or, ground or not, where the AI's buttons fire
        shots (T-1226): there the score says which of them were any good."""
        return self._in_play and self._goes >= 2 and (self._fires or not self._ground)

    def _paid_as_score(self, score: Variable) -> bool:
        """May the score row pay this guess (T-1157)? One a person confirmed, always;
        else one that rose in jumps (T-1089), fell seldom in play, and rose in round
        sums (T-1159). A guess held as decimal digits is the number as the screen
        shows it, and a game may leave the last nought it shows out of memory: its
        rises need not be round."""
        if score.confirmed:
            return True
        rises, in_a_row = self._discovery.score_rises(score.id)
        if not in_jumps(rises, in_a_row):
            return False
        # Over steps not looked at it rose too (T-1281): no telling how, but it did.
        rises += self._discovery.score_rises_apart(score.id)
        if not seldom_falls(rises, self._discovery.score_falls(score.id)):
            return False
        return score.encoding in DIGIT_ENCODINGS or round_sums(
            rises, self._discovery.score_odd_rises(score.id)
        )

    def _score_by_rises(self) -> None:
        """Pay every rise of the AI's best score guess (T-1089), once a whole go has
        covered no ground: the row is added, or follows a new best guess. Only a guess
        that a person confirmed or that seldom falls in play is paid (T-1157)."""
        profile = self._profile
        knowledge = self._discovery.knowledge
        if not self._enabled or profile is None or knowledge is None:
            return
        # The first score guess in seat order that a person confirmed, or that has risen
        # in jumps and seldom falls in play (T-1157): a guess that falls again and again
        # is a count of something else, whatever seat it holds, and one just watched as
        # a score has shown nothing yet. The row is added for it, and follows only it.
        believed = sorted(knowledge.believed(), key=belief_rank)
        scores = [
            v
            for v in believed
            if v.kind is VariableKind.SCORE and not is_mover(v) and self._paid_as_score(v)
        ]
        if not scores:
            return
        had = profile.find(SCORE_RISES_ID)
        score = scores[0]
        if had is not None:
            # The one that pays keeps its place against one that is ahead by its place in
            # memory alone (T-1282): the last two parts of the order.
            paid = next((v for v in scores if v.id == had.trigger.variable_id), score)
            if belief_rank(paid)[:-2] == belief_rank(score)[:-2]:
                score = paid
        if had is None:
            if SCORE_RISES_ID in profile.dismissed:
                return
            rises, in_a_row = self._discovery.score_rises(score.id)
            logger.info(
                "%s rose %d times, %d of them straight after another, and %s: from now on "
                "each rise of it pays.",
                score.display_name,
                rises,
                in_a_row,
                "the AI's buttons fire shots"
                if self._ground
                else "no new ground was found in a whole go",
            )
        if not ensure_score_rises_row(
            profile,
            score,
            plain_names((score,))[score.id],
            SCORE_FIRES_NOTE if self._ground else SCORE_RISES_NOTE,
        ):
            return
        self._ask_for_own()
        if had is None:
            self._announce(RewardProfileChanged((SCORE_RISES_ID,), (), (), "suggestions"))
            return
        # The row now pays for another value (T-1134): what the old one paid is not what
        # it pays now, and the way the AI remembers must not be held to it.
        old = had.trigger.variable_id or ""
        logger.info(
            "The AI now takes %s for the score, not %s: from now on each rise of it pays, "
            "and what the old guess paid no longer counts.",
            score.display_name,
            knowledge.get(old).display_name if old in knowledge else "its old guess",
        )
        self._announce(
            RewardProfileChanged((SCORE_RISES_ID,), (), (), "suggestions", (SCORE_RISES_ID,))
        )

    def _on_buttons_held(self, event: ButtonsHeld) -> None:
        """Score the buttons a step held (T-874): a press each, a repeat for those held before."""
        profile = self._profile
        if not self._enabled or profile is None:
            return
        before, self._held = self._held, event.buttons
        for name in sorted(event.buttons):
            press = GameEvent(EventKind.PRESS, event.frame, name, f"{name} held")
            if profile.reward_for(press) != 0.0:
                self._score(press)
            if name in before:
                again = GameEvent(EventKind.REPEAT, event.frame, name, f"{name} held again")
                if profile.reward_for(again) != 0.0:
                    self._score(again)

    def _on_ground_covered(self, event: GroundCovered) -> None:
        """Pay each step of new ground the AI's look at the screen found (T-993). The
        row is added the first time there is ground to pay for, unless a person removed
        it; from then on it is theirs to change like any other. Steps covered again
        after the game was put back are announced and not paid (T-1028)."""
        profile = self._profile
        if not self._enabled or profile is None or (event.steps < 1 and event.again < 1):
            return
        self._ground = self._ground or event.scrolls
        if ensure_ground_row(profile):
            self._announce(RewardProfileChanged((GROUND_ID,), (), (), "suggestions"))
        step = GameEvent(EventKind.NEW_GROUND, event.frame, None, "a step of new ground")
        if profile.reward_for(step) == 0.0:
            return
        for _ in range(event.steps):
            self._score(step)
        for _ in range(event.again):
            self._score(step, again=True)

    def _watch_for_exploits(self, now: int) -> None:
        if self._detector is None:
            return
        warning = self._detector.check(now)
        if warning is None:
            if self._current is not None and now - self._current.frame >= self._exploit_window:
                self._current = None  # play moved on: the warning no longer applies
            return
        current = self._current
        if (
            current is not None
            and current.warning.key == warning.key
            and now - current.frame < self._exploit_window
        ):
            return  # already said so for this window
        suspected = ExploitSuspected(now, warning)
        self._current = suspected
        self._warnings.append(suspected)
        self._bus.publish(suspected)

    def _require(self) -> RewardProfile:
        if self._profile is None or not self._enabled:
            raise UnsupportedCapabilityError(
                "memory_read", "Connect to a game that shares its memory first."
            )
        return self._profile

    def _control(self, behaviour: Behaviour) -> Behaviour:
        self._announce(RewardProfileChanged((), (behaviour.id,), (), "control"))
        return behaviour

    def _announce(self, change: RewardProfileChanged) -> None:
        self.save()
        self._bus.publish(change)


__all__ = [
    "ExploitSuspected",
    "MomentSaved",
    "PaidAgain",
    "RewardEarned",
    "RewardProfileChanged",
    "RewardService",
    "WentBack",
]
