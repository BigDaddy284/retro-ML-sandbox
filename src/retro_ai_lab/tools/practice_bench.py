"""The practice bench (T-986): the whole app on Toy Hopper, measured against the truth.

``python -m retro_ai_lab.tools.practice_bench`` connects the same services the
window drives to the practice platform game, plays a first go the way a child
would so discovery has something to learn from, trains for a number of goes
with nobody watching, and reports how well the AI sees, what it reads from
memory and how it plays. Toy Hopper knows where the player really is and what
really killed it, so every number has the truth beside it.

Only this tool reads the game's truth. The app it measures learns everything
itself, as it must with a real game.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from retro_ai_lab.core import Button, ConfigurationError, StepResult
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter, ToyHopper, toy_hopper
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.learning import algorithm_choices, describe_algorithm
from retro_ai_lab.observation import surroundings
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    GoalService,
    ObservationService,
    RewardService,
)
from retro_ai_lab.storage import GoalStore, KnowledgeStore, RewardStore
from retro_ai_lab.training import Mode, TrainingService
from retro_ai_lab.training.episode import STAND_AFTER
from retro_ai_lab.training.service import KEEPS_PER_GO, WAY_SECONDS
from retro_ai_lab.understanding import VariableKind

PROG = "python -m retro_ai_lab.tools.practice_bench"
DEFAULT_GOES = 40
DEFAULT_STEPS = 300
DEFAULT_PLAY_FRAMES = 3000
DEFAULT_ALGORITHM = "dqn"
ON_PLAYER = 12  # pixels the watch's "me" may be from the real player's centre and still be it
WINDOW = 10  # goes in the first and last stretches the report compares
# The plan's targets for the eyes (Stage 2).
FOLLOWED_TARGET = 95
EXPLAINED_TARGET = 80
MOST_KINDS = 30
FLOOR_TARGET = 95  # the floor either side read as the game's level has it (T-989)
CAMERA_TARGET = 90  # the camera's move between two looks measured right (T-992)
MOST_CAMERA = 32  # further than this between two looks is a cut to another place
GROUND_TARGET = 90  # goes whose counted ground is the game's own furthest, to a step (T-993)
MOST_DICE = 0xFFFF  # the highest number the learner's other dice can have (T-1037)
# What the emulator's calls cost on Boss's PC (T-1084), from his log of 27 November:
# a play that settles a loss took 0.164 s for 44.0 steps and a load, a play of a
# search 0.263 s for 44.5 steps, 1.77 of them with a screenshot, and a load. A load
# is taken as 10 ms and a save as the same (neither is in his log on its own). His
# PC's times are from before T-1076 to T-1083 made a look at the screen faster.
PC_STEP = 0.0035  # seconds a step, with what the app does around it
PC_SHOT = 0.055  # seconds more for a step whose screenshot the app looks at
PC_LOAD = 0.010  # seconds to put the game back to a saved moment
PC_SAVE = 0.010  # seconds to save a moment


class PcClock:
    """Time as it passes on Boss's PC while the practice game is played (T-1084).

    Read like ``time.monotonic``: the seconds since it began. It stands still
    between the emulator's calls and moves on by what each costs there, so a
    search timed on it stops after as many tries as his PC makes in the time,
    and the bench stays repeatable. Only the step, the save and the load are
    costed: they are the calls going back makes.
    """

    def __init__(self) -> None:
        self.steps = 0
        self.shots = 0
        self.loads = 0
        self.saves = 0

    def __call__(self) -> float:
        return (
            self.steps * PC_STEP
            + self.shots * PC_SHOT
            + self.loads * PC_LOAD
            + self.saves * PC_SAVE
        )

    def attach(self, adapter: FakeEmulatorAdapter) -> None:
        """Have ``adapter``'s steps, saves and loads move this clock on."""
        step, save, load = adapter._do_step, adapter._do_save_state, adapter._do_load_state

        def stepped(
            frames: int,
            pressed: frozenset[Button] | None,
            reads: Sequence[tuple[str, int, int]],
            screenshot: bool,
            watch: bool = False,
        ) -> StepResult:
            self.steps += 1
            self.shots += bool(screenshot)
            return step(frames, pressed, reads, screenshot, watch)

        def saved(slot: str) -> None:
            self.saves += 1
            save(slot)

        def loaded(slot: str) -> None:
            self.loads += 1
            load(slot)

        adapter._do_step = stepped  # type: ignore[method-assign]
        adapter._do_save_state = saved  # type: ignore[method-assign]
        adapter._do_load_state = loaded  # type: ignore[method-assign]


@dataclass
class Report:
    """What one run of the bench measured."""

    seed: int
    goes: int
    max_steps: int
    algorithm: str
    remember: bool = True  # goes began with the best way played (T-1015)
    stand: bool = True  # a go that stood still went back to look for a way on (T-1018)
    # Frames the game's dying pause was set to; None is the game's own (T-1030).
    dying_frames: int | None = None
    # Added to the level's number to seed the learner's dice; 0 is the usual dice (T-1037).
    dice: int = 0
    # Eyes.
    looks: int = 0
    followed: int = 0  # looks in which the watch had what it calls itself in sight
    right: int = 0  # ... and that thing really was the player
    kinds: int = 0
    around: int = 0  # looks in which it read what is around it (T-989)
    floor_right: int = 0  # ... and the floor either side was as the game's level has it
    hurts: int = 0
    items: int = 0
    # The camera's move between two looks of a go, against the game's (T-992).
    camera_moved: int = 0
    camera_moved_right: int = 0
    camera_still: int = 0
    camera_still_right: int = 0
    camera_cuts: int = 0  # the game put the camera somewhere else (a life lost)
    camera_skipped: int = 0  # looks not compared: the game had just been put back (T-1015)
    # The new ground the watch counted, against how far the game's own camera went (T-993).
    ground_steps: int = 0  # steps of new ground counted over the run
    ground_goes: int = 0  # goes in which the watch looked at the screen
    ground_right: int = 0  # ... and its furthest to the right was the game's, to a step
    # ... of which goes that began before the game's camera had moved since the AI
    # started: until it does the watch can only go by where the player stands on the
    # screen, and the game's own figure is how far the player itself went (T-998).
    ground_before: int = 0
    # Deaths, by the game's account, and what the watch made of them.
    falls: int = 0
    walkers: int = 0
    # Deaths that had begun when their go ended, with the life not gone yet (T-1018):
    # the game was put back to the start first, so no life was lost for the eyes to
    # explain. They are in neither count above.
    unfinished: int = 0
    blamed: int = 0  # lives the watch put down to touching something
    fell: int = 0  # lives the watch put down to falling off the bottom of the screen (T-988)
    # Memory.
    own_position: str = "nothing"  # where the encoder measures distances from
    own_position_right: bool = False
    lives_found: bool = False
    score_found: bool = False
    # Brain, one entry per go.
    furthest: list[int] = field(default_factory=list)
    lost: list[int] = field(default_factory=list)
    finished: list[int] = field(default_factory=list)
    clean: int = 0  # goes that finished a level before losing any life (T-1015)
    # Going back at a life lost to look for a way past (T-1009), over the run.
    ways_sought: int = 0
    ways_found: int = 0
    ways_stood: int = 0  # of those sought, the ones where it stood still (T-1018)
    # Looking ahead when a thing of a kind that has cost a life comes near (T-1052):
    # whether the run was asked to, the plays ahead, the searches for a life seen going
    # before it went, and those of them that found a way past. Counted apart from the
    # searches above.
    look_ahead: bool = False
    looked_ahead: int = 0
    pc_time: bool = False  # searches were timed as on Boss's PC (T-1084)
    ways_ahead: int = 0
    ways_ahead_found: int = 0

    @property
    def deaths(self) -> int:
        return self.falls + self.walkers

    def _describe_clean(self) -> str:
        """ ", in 34 goes, 33 of them before any life was lost", or "" with none finished."""
        goes = sum(1 for n in self.finished if n)
        if not goes:
            return ""
        return (
            f", in {goes} go{'' if goes == 1 else 'es'}, {self.clean} of them before any "
            "life was lost"
        )

    def _describe_pause(self) -> str:
        """ ", with a dying pause of 200 frames", or "" with the game's own (T-1030)."""
        if self.dying_frames is None:
            return ""
        frames = self.dying_frames
        return f", with a dying pause of {frames} frame{'' if frames == 1 else 's'}"

    def _describe_pc(self) -> str:
        """ ", each search given 15 seconds at the pace of the PC of 27 Nov", or "" (T-1084)."""
        if not self.pc_time:
            return ""
        return f", each search given {WAY_SECONDS:g} seconds at the pace of the PC of 27 Nov"

    def _describe_dice(self) -> str:
        """ ", with other dice (1000)", or "" with the usual ones (T-1037)."""
        return f", with other dice ({self.dice})" if self.dice else ""

    def lines(self) -> list[str]:
        """The report as the lines the tool prints."""
        label = describe_algorithm(self.algorithm)[0]
        out = [
            f"Practice bench: Toy Hopper level {self.seed}, {self.goes} goes of up to "
            f"{self.max_steps} steps, {label}"
            f"{'' if self.remember else ', without the way it remembers'}"
            f"{'' if self.stand else ', without going back where it stands still'}"
            f"{', looking ahead' if self.look_ahead else ''}"
            f"{self._describe_pause()}{self._describe_dice()}{self._describe_pc()}."
        ]
        if self.looks:
            out.append(
                f"Eyes: {self.looks:,} looks; followed what it takes for itself in "
                f"{_share(self.followed, self.looks)}% of them (target {FOLLOWED_TARGET}%), and "
                f"that really was the player in {_share(self.right, self.looks)}%; "
                f"{self.kinds} kinds of thing (target under {MOST_KINDS}); the floor to its "
                f"right and left read as the level has it in "
                f"{_share(self.floor_right, self.around)}% of the {self.around:,} looks in which "
                f"it read what is around it (target {FLOOR_TARGET}%)."
            )
        else:
            out.append(
                "Eyes: the AI never looked at the screen (it did not find itself in memory)."
            )
        if self.camera_moved or self.camera_still:
            out.append(
                f"Camera: it moved between two looks {self.camera_moved:,} times, measured "
                f"right in {_share(self.camera_moved_right, self.camera_moved)}% (target "
                f"{CAMERA_TARGET}%); it stood still {self.camera_still:,} times, read as still "
                f"in {_share(self.camera_still_right, self.camera_still)}%; {self.camera_cuts} "
                f"cuts to another place not counted."
            )
        else:
            out.append("Camera: not followed (the AI never looked at the screen twice in a go).")
        if self.ground_goes:
            out.append(
                f"Ground: {self.ground_steps:,} steps of new ground counted for pay; the "
                f"furthest it counted to the right was as far as the game's own camera went, "
                f"to within a step, in "
                f"{_share(self.ground_right, self.ground_goes)}% of the {self.ground_goes} goes "
                f"(target {GROUND_TARGET}%)."
            )
        else:
            out.append("Ground: none counted (the AI never looked at the screen).")
        explained = (
            f"{_share(self.fell + self.blamed, self.deaths)}% explained"
            if self.deaths
            else "none to explain"
        )
        more = (
            f", and {self.unfinished} more that had begun when a go ended, with no life gone"
            if self.unfinished
            else ""
        )
        out.append(
            f"Deaths: {self.deaths} ({self.falls} falls, {self.walkers} walkers){more}; "
            "the eyes put "
            f"{self.fell} down to a fall and {self.blamed} to touching something ({explained}, "
            f"target {EXPLAINED_TARGET}% and for the right reason); {self.hurts} kinds found to "
            f"hurt, {self.items} to pick up."
        )
        out.append(
            f"Memory: measures distances from {self.own_position} "
            f"({'the player' if self.own_position_right else 'not the player'}); "
            f"lives {'found' if self.lives_found else 'not found'}; "
            f"score {'found' if self.score_found else 'not found'}."
        )
        first, last = self.furthest[:WINDOW], self.furthest[-WINDOW:]
        flag = toy_hopper.FLAG_COL * toy_hopper.TILE
        if first:
            out.append(
                f"Brain: furthest reached {statistics.fmean(first):.0f} (best {max(first)}) in the "
                f"first {len(first)} goes and {statistics.fmean(last):.0f} (best {max(last)}) in "
                f"the last {len(last)}, of {flag:,} to the flag; lives lost a go "
                f"{statistics.fmean(self.lost[:WINDOW]):.2f} then "
                f"{statistics.fmean(self.lost[-WINDOW:]):.2f}; levels finished "
                f"{sum(self.finished)}{self._describe_clean()}."
            )
        if self.ways_stood:
            lost = self.ways_sought - self.ways_stood
            out.append(
                f"Ways past: it went back {self.ways_sought:,} "
                f"time{'' if self.ways_sought == 1 else 's'}, {lost:,} after losing a life and "
                f"{self.ways_stood:,} where it stood still with none lost, and found a way "
                f"past in {self.ways_found:,} "
                f"({_share(self.ways_found, self.ways_sought)}%)."
            )
        elif self.ways_sought:
            out.append(
                f"Ways past: after losing a life it went back {self.ways_sought:,} "
                f"time{'' if self.ways_sought == 1 else 's'} and found a way past in "
                f"{self.ways_found:,} ({_share(self.ways_found, self.ways_sought)}%)."
            )
        else:
            out.append("Ways past: it never went back to look for one.")
        if self.looked_ahead:
            out.append(
                f"Looking ahead: {self.looked_ahead:,} "
                f"time{'' if self.looked_ahead == 1 else 's'} a thing of a kind that had cost "
                f"a life came near and it played ahead what it was about to do; that would "
                f"have cost a life in {self.ways_ahead:,}"
                + (
                    f", and it went back and found a way past before the life went in "
                    f"{self.ways_ahead_found:,} of those "
                    f"({_share(self.ways_ahead_found, self.ways_ahead)}%)."
                    if self.ways_ahead
                    else "."
                )
            )
        return out


def _share(part: int, whole: int) -> int:
    return round(100 * part / whole) if whole else 0


def first_go(connection: ConnectionService, observation: ObservationService, frames: int) -> None:
    """A child's first go: runs right, jumps now and then, waits, turns back, starts again."""
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    by_name = {b.name: b for b in adapter.buttons()}
    for i in range(frames):
        if adapter.game.state.game_over:
            held = ["start"]
        elif i % 300 in range(200, 215):
            held = ["left"]
        else:
            held = ["right"] if i % 120 < 100 else []
            if i % 40 < 14:
                held = [*held, "a"]
        adapter.set_input([by_name[name] for name in held])
        observation.record_input(held)
        adapter.advance_frames(1)
        observation.advance(1)


def run(
    goes: int = DEFAULT_GOES,
    *,
    seed: int = 0,
    algorithm: str = DEFAULT_ALGORITHM,
    max_steps: int = DEFAULT_STEPS,
    play_frames: int = DEFAULT_PLAY_FRAMES,
    remember: bool = True,
    stand: bool = True,
    dying_frames: int | None = None,
    dice: int = 0,
    look_ahead: bool = False,
    pc_time: bool = False,
) -> Report:
    """Run the bench and return what it measured. Seeded: the same arguments, the same report.

    ``remember=False`` trains without the best way remembered (T-1015): every go
    is the brain's own from its first step, as all goes were before.
    ``stand=False`` trains without going back where a go stays about one spot with no
    life lost (T-1018): it goes back after a life lost only, as before.
    ``dying_frames`` sets the game's dying pause, the frames from the fatal touch to
    the life going (T-1030), before anything is played: a real game can take some
    two hundred over it, and the life counter then moves long after the mistake.
    ``dice`` gives the learner other dice on the same level (T-1037): it is seeded with
    ``seed + dice``, while the level, the game's noise and the scripted first go stay
    those of ``seed``. How well a build plays one level depends a good deal on its
    dice, so a build is measured on several.
    ``look_ahead=True`` trains as the app does since T-1052: when a thing of a kind that
    has cost a life comes near, the go plays ahead off the record, and a life seen
    going is searched for before it goes. And as the app does since T-1099: while the AI
    is not sure which thing on the screen is itself, a life lost is gone back for by
    the life count alone. Off unless asked: the bench's older measures were made
    without it.
    ``pc_time=True`` gives going back the time limits the app has (T-1084), timed on a
    ``PcClock``: a search stops where Boss's PC would have run out of time. Off, it
    may make all its tries, as before.
    """
    if not isinstance(remember, bool):
        raise ConfigurationError("The bench needs remember to be True or False.")
    if not isinstance(stand, bool):
        raise ConfigurationError("The bench needs stand to be True or False.")
    if not isinstance(look_ahead, bool):
        raise ConfigurationError("The bench needs look_ahead to be True or False.")
    if not isinstance(pc_time, bool):
        raise ConfigurationError("The bench needs pc_time to be True or False.")
    if dying_frames is not None and (
        isinstance(dying_frames, bool)
        or not isinstance(dying_frames, int)
        or not 1 <= dying_frames <= 0xFF
    ):
        raise ConfigurationError(
            "The bench needs the dying pause as a whole number of frames from 1 to 255."
        )
    if isinstance(dice, bool) or not isinstance(dice, int) or not 0 <= dice <= MOST_DICE:
        raise ConfigurationError(
            f"The bench needs the dice as a whole number from 0 to {MOST_DICE}."
        )
    for value, what in ((goes, "goes"), (max_steps, "steps"), (play_frames, "play frames")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigurationError(f"The bench needs a whole number of {what}, 1 or more.")
    if algorithm not in algorithm_choices():
        raise ConfigurationError(
            f"No way of learning called {algorithm!r} (choices: {', '.join(algorithm_choices())})."
        )
    report = Report(
        seed=seed,
        goes=goes,
        max_steps=max_steps,
        algorithm=algorithm,
        remember=remember,
        stand=stand,
        dying_frames=dying_frames,
        dice=dice,
        look_ahead=look_ahead,
        pc_time=pc_time,
    )
    clock = PcClock() if pc_time else None
    with tempfile.TemporaryDirectory() as scratch:
        data = Path(scratch)
        bus = EventBus()
        connection = ConnectionService(default_registry(), bus)
        observation = ObservationService(connection, bus)
        discovery = DiscoveryService(
            connection, observation, bus, store=KnowledgeStore(data / "knowledge")
        )
        rewards = RewardService(connection, discovery, bus, store=RewardStore(data / "rewards"))
        goals = GoalService(connection, discovery, bus, store=GoalStore(data / "goals"))
        training = TrainingService(
            connection,
            observation,
            discovery,
            bus,
            max_steps=max_steps,
            seed=seed + dice,  # the learner's dice; the level below has its own number
            goals=goals,
            rewards=rewards,
            # A search cut short by real time would not be repeatable: none, or the
            # app's on a clock that only the practice game moves (T-1084).
            way_seconds=None if clock is None else WAY_SECONDS,
            way_clock=clock,
            remember=remember,
            stand_after=STAND_AFTER if stand else 0,
            look_ahead=look_ahead,  # T-1052: the app asks for it
            # And with it, since T-1099, for going back by the life count alone while
            # the AI has not found itself on the screen.
            keeps_per_go=KEEPS_PER_GO if look_ahead else 0,
            ask_before_waking=look_ahead,  # and, since T-1100, not to wake a start that listens
        )
        training.set_algorithm(algorithm)
        connection.connect("fake", game="hopper", seed=seed)
        try:
            adapter = connection.adapter
            assert isinstance(adapter, FakeEmulatorAdapter)
            if clock is not None:
                clock.attach(adapter)
            game = adapter.game
            assert isinstance(game, ToyHopper)
            if dying_frames is not None:
                game.dying_frames = dying_frames  # before anything is learned (T-1030)
            first_go(connection, observation, play_frames)
            game.reset()  # the AI's goes start from the level's start, three lives in hand
            _train(training, game, report)
            _read_memory(training, discovery, report)
        finally:
            training.stop()
            connection.disconnect()
    return report


def _train(training: TrainingService, game: ToyHopper, report: Report) -> None:
    training.start(Mode.INDEPENDENT)
    looks = 0
    scrolled = False  # the game's camera has moved between two looks since the AI started
    seen_me = 0  # the watch's count of looks in which it had itself in sight, at the last look
    unchecked = 0  # of those, the looks the game was put back after, in the same step
    while training.episodes < report.goes:
        go = training.episodes
        # Levels are counted as they are finished (T-1015): the level read here is
        # the last go's, from before this go is put back to its start.
        furthest, lost, finished = 0, 0, 0
        before = game.state
        camera: int | None = None  # where the game's camera was at the go's last look
        began: int | None = None  # where the game's camera was at the go's first look
        stood = 0  # where the player was at the go's first look
        fresh = not scrolled  # the go began before the camera had ever moved
        got, counted, steps = 0, 0, 0  # furthest at a look: the game's, the watch's; its steps
        carried = 0  # the camera's travel in the levels this go has finished (T-1015)
        # What that was when each level of the go began, and whether the go's first
        # finish came before any life was lost: both go back when the game does (T-1024).
        carried_at = {before.level: 0}
        clean = False
        back = 0  # times the go has gone back to an earlier moment (T-1009)
        looked = 0  # times the go has played ahead off the record (T-1052)
        dying = ""  # the death now under way: "fall", "walker", or "" for none
        while training.episodes == go:
            training.step()
            runner = training.episode
            went_back = False
            if runner is not None:
                # (Read where the go has it: a stand-in for the service need not.)
                looked = max(looked, getattr(runner, "looked_ahead", 0))
            if runner is not None and runner.times_back != back:
                # The game was put back: where the camera is now against where it was
                # is the app's own jump, not a move for the watch to have measured.
                back = runner.times_back
                camera = None
                went_back = True
            now = game.state
            furthest = max(furthest, now.x)
            if now.mode == toy_hopper.DYING and before.mode != toy_hopper.DYING:
                fall = now.y >= toy_hopper.SCREEN_HEIGHT
                dying = "fall" if fall else "walker"
                report.falls += fall
                report.walkers += not fall
            elif now.mode != toy_hopper.DYING:
                dying = ""  # the pause is over and the life gone, or the game was put back
            lost += max(0, before.lives - now.lives)
            if now.level > before.level:
                if finished == 0:
                    clean = lost == 0
                finished += now.level - before.level
                # The next level starts with the camera back at 0: what it travelled
                # in this one is ground the go has been over all the same.
                carried += before.scroll
                carried_at[now.level] = carried
            elif now.level < before.level:
                # The game is at an earlier level than a step ago. Its ground is what
                # the go had been over when that level began: finished again, it is
                # the same ground, not a level's length more (T-1024; the network's
                # goes were held a level out for it, with the watch right).
                carried = carried_at.get(now.level, 0)
                if went_back:
                    # Put back across a flag: those levels are not finished in the
                    # go as it now stands. The game starting over by itself takes
                    # nothing off: what it had finished, it finished.
                    finished -= before.level - now.level
                    clean = clean and finished > 0
            before = now
            watch = training.watch
            if watch is not None and watch.looks != looks:
                looks = watch.looks
                if went_back and watch.me is None:
                    # The look was taken, the life went and the game was put back, all in
                    # this step (T-1015): what the look followed is no longer in the game
                    # to check, so it counts neither as followed nor as the player.
                    unchecked += watch.seen_me - seen_me
                else:
                    report.right += _on_the_player(training, game)
                seen_me = watch.seen_me
                if camera is not None:
                    _count_camera(report, now.scroll - camera, watch.tracker.scroll)
                elif began is not None:
                    report.camera_skipped += 1  # the first look after the game was put back
                first_move = camera is not None and now.scroll != camera
                camera = now.scroll
                if began is None:
                    began, stood = now.scroll, now.x
                # The camera's travel, once the camera has been seen to move. Up to the
                # look at which it first does, how far the player itself has gone:
                # nothing else has moved, and that is what the watch can count.
                got = max(got, carried + now.scroll - began if scrolled else now.x - stood)
                scrolled = scrolled or first_move
                counted = max(counted, watch.ground.reach[0])
                steps = max(steps, watch.ground.steps)
                if watch.around is not None:
                    report.around += 1
                    floor = (watch.around.floor_right, watch.around.floor_left)
                    report.floor_right += floor == _floor_either_side(game)
        if dying:
            # The go ended in the dying pause: the next go starts from its save, and
            # the life never goes. Not a death the eyes were given to explain.
            report.falls -= dying == "fall"
            report.walkers -= dying == "walker"
            report.unfinished += 1
        report.furthest.append(furthest)
        report.lost.append(lost)
        result = training.history[-1].result
        report.ways_sought += result.ways_sought
        report.ways_found += result.ways_found
        report.ways_stood += result.ways_stood
        report.ways_ahead += getattr(result, "ways_ahead", 0)
        report.ways_ahead_found += getattr(result, "ways_ahead_found", 0)
        report.looked_ahead += looked
        if began is not None and training.watch is not None:
            report.ground_goes += 1
            report.ground_before += fresh
            report.ground_steps += steps
            step = training.watch.ground.unit or toy_hopper.PLAYER_H
            report.ground_right += abs(counted - got) <= step
        report.finished.append(finished)
        report.clean += clean
    watch = training.watch
    if watch is None:
        return
    report.looks, report.followed = watch.looks, watch.seen_me - unchecked
    report.blamed = watch.lives_after_touch
    report.fell = watch.lives_after_fall
    report.kinds = len(watch.tracker.catalogue.kinds())
    tags = [role.tag.name for role in watch.roles()]
    report.hurts = sum(tag in ("ENEMY", "HAZARD") for tag in tags)
    report.items = tags.count("ITEM")


def _on_the_player(training: TrainingService, game: ToyHopper) -> bool:
    """Whether what the watch follows as itself is, just now, on the real player."""
    watch = training.watch
    if watch is None or watch.me is None:
        return False
    left, top, width, height = watch.me
    st = game.state
    x = st.x - st.scroll + toy_hopper.PLAYER_W // 2
    y = st.y + toy_hopper.PLAYER_H // 2
    mx, my = left + width // 2, top + height // 2
    return abs(mx - x) <= ON_PLAYER and abs(my - y) <= ON_PLAYER


def _count_camera(report: Report, moved: int, measured: tuple[int, int]) -> None:
    """Set the tracker's measure of the camera's move since the last look against the
    game's (which only ever moves across)."""
    if abs(moved) > MOST_CAMERA:
        report.camera_cuts += 1
    elif moved:
        report.camera_moved += 1
        report.camera_moved_right += measured == (moved, 0)
    else:
        report.camera_still += 1
        report.camera_still_right += measured == (0, 0)


def _floor_either_side(game: ToyHopper) -> tuple[int, int]:
    """The steps of floor to the player's right and left before a gap, by the game's
    own level, counted as the reading counts them: from one pixel past its edge and
    outline, 8 pixels a step, as far as 48 pixels or the edge of the screen."""
    st = game.state
    holes = {col for first, wide in game.gaps for col in range(first, first + wide)}
    reach = surroundings.MOST * surroundings.STEP
    x = st.x - st.scroll

    def steps(first: int, way: int) -> int:
        for d in range(reach):
            column = first + way * d
            if not 0 <= column < toy_hopper.SCREEN_WIDTH:
                break
            if (column + st.scroll) // toy_hopper.TILE in holes:
                return d // surroundings.STEP
        return surroundings.MOST

    right = steps(x + toy_hopper.PLAYER_W + surroundings.MARGIN, 1)
    left = steps(x - surroundings.MARGIN - 1, -1)
    return right, left


def _read_memory(training: TrainingService, discovery: DiscoveryService, report: Report) -> None:
    layout = toy_hopper.LAYOUT
    encoder = training.encoder
    if encoder is not None and encoder.pairs:
        mine = encoder.pairs[0][1]
        report.own_position = f"{mine.region}[{mine.offset}]"
        report.own_position_right = mine.offset in (layout.x_low, layout.x_page)
    knowledge = discovery.knowledge
    if knowledge is None:
        return
    kinds = {v.offset: v.kind for v in knowledge if not v.rejected}
    report.lives_found = kinds.get(layout.lives) is VariableKind.LIVES
    report.score_found = kinds.get(layout.score) is VariableKind.SCORE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Run the whole app on the practice platform game and measure it.",
    )
    parser.add_argument("--goes", type=_whole, default=DEFAULT_GOES, help="goes to train for")
    parser.add_argument("--steps", type=_whole, default=DEFAULT_STEPS, help="steps in a go")
    parser.add_argument("--seed", type=_level, default=0, help="which level (0 to 65535)")
    parser.add_argument(
        "--algorithm",
        choices=algorithm_choices(),
        default=DEFAULT_ALGORITHM,
        help="how the AI learns",
    )
    parser.add_argument(
        "--play-frames",
        type=_whole,
        default=DEFAULT_PLAY_FRAMES,
        help="frames of the scripted first go discovery learns from",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="do not begin each go with the best way played so far",
    )
    parser.add_argument(
        "--no-standstill",
        action="store_true",
        help="do not go back to look for a way on where a go stands still with no life lost",
    )
    parser.add_argument(
        "--look-ahead",
        action="store_true",
        help="look ahead when a thing of a kind that has cost a life comes near, and look "
        "for the way past before the life is lost (as the app trains)",
    )
    parser.add_argument(
        "--dying-frames",
        type=_pause,
        default=None,
        help="frames from the fatal touch to the life going, 1 to 255 (the game's own: "
        f"{toy_hopper.DYING_FRAMES})",
    )
    parser.add_argument(
        "--dice",
        type=_level,
        default=0,
        help=f"other dice for the learner on the same level (0 to {MOST_DICE}; 0 is the usual)",
    )
    parser.add_argument(
        "--pc-time",
        action="store_true",
        help="give each search 15 seconds, timed at the pace of the PC whose log of 27 Nov "
        "set it, instead of all its tries",
    )
    return parser


def _whole(text: str) -> int:
    try:
        number = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number.") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more.")
    return number


def _pause(text: str) -> int:
    try:
        number = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number.") from exc
    if not 1 <= number <= 0xFF:
        raise argparse.ArgumentTypeError("must be from 1 to 255.")
    return number


def _level(text: str) -> int:
    try:
        number = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number.") from exc
    if not 0 <= number <= 0xFFFF:
        raise argparse.ArgumentTypeError("must be from 0 to 65535.")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run(
        args.goes,
        seed=args.seed,
        algorithm=args.algorithm,
        max_steps=args.steps,
        play_frames=args.play_frames,
        remember=not args.no_memory,
        stand=not args.no_standstill,
        dying_frames=args.dying_frames,
        dice=args.dice,
        look_ahead=args.look_ahead,
        pc_time=args.pc_time,
    )
    for line in report.lines():
        print(line)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main() in the tests
    sys.exit(main())


__all__ = [
    "CAMERA_TARGET",
    "DEFAULT_ALGORITHM",
    "DEFAULT_GOES",
    "DEFAULT_PLAY_FRAMES",
    "DEFAULT_STEPS",
    "EXPLAINED_TARGET",
    "FLOOR_TARGET",
    "FOLLOWED_TARGET",
    "MOST_DICE",
    "MOST_KINDS",
    "ON_PLAYER",
    "PC_LOAD",
    "PC_SAVE",
    "PC_SHOT",
    "PC_STEP",
    "PcClock",
    "Report",
    "build_parser",
    "first_go",
    "main",
    "run",
]
