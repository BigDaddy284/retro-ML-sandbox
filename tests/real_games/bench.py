"""The real-game bench (T-1096): the app's own services on a real console game.

``python -m tests.real_games.bench <game> --minutes 90 --seed 0`` connects the
services the window drives to a console core (stable-retro: the same libretro
cores the emulators are built on), trains on its own for a set time of the
console's clock with goes that last until the game is over, and says how well
the AI played **by the game's own score**, which the app never sees.

Why it exists: until 2 December every build was measured on the two practice
games, and a change that was right for them could be wrong for a real game (the
score row that never let a go end, T-1092). The practice games are the app's;
this bench is the developer's, lives with the tests, and adds nothing to the
app. It needs ``pip install -e ".[realgames]"`` and a game stable-retro has the
ROM of (it comes with one free homebrew game, Airstriker for the Mega Drive;
no commercial ROM belongs here).

Two measures, both read from the game's score and lives as its integration
names them:

* **The goes as played.** What a go came to along the timeline that was kept:
  points, lives lost and frames. A search plays ahead and puts the game back;
  the count goes back with it (:class:`CoreAdapter` keeps the count with every
  save state), so a rewind is neither a game over nor points.
* **What it learned.** After training, the AI's best move with no learning, no
  searching and no rewinds, for a number of goes from the spot the goes start
  from, against random buttons through the very same controls. One move in
  twenty is random so that no two goes are the same.

Only this file reads the truth. The adapter hands the app the memory, the
screen and the buttons, as any emulator does.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from retro_ai_lab.core import Capabilities, ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.core.types import Button, Frame, GameInfo, MemoryRegion
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.emulator.registry import AdapterRegistry
from retro_ai_lab.learning.learner import Learner
from retro_ai_lab.learning.policy import Policy
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    GoalService,
    ObservationService,
    RewardService,
)
from retro_ai_lab.storage import BrainStore, GoalStore, KnowledgeStore, RewardStore, WayStore
from retro_ai_lab.training import Mode, TrainingService
from retro_ai_lab.training.episode import KILL_SOON
from retro_ai_lab.training.service import KEEPS_PER_GO, OWN_EVERY, RACE_SLOT
from retro_ai_lab.understanding import Encoding, Evidence, VariableKind

PROG = "python -m tests.real_games.bench"
FRAMES_A_MINUTE = 60 * 60
DEFAULT_MINUTES = 30.0
DEFAULT_EVAL_GOES = 30
DEFAULT_EVAL_STEPS = 1500
REPORT_KIND = "real-game bench"  # what a --json file says it is (T-1132)
EVAL_RANDOM = 0.05  # of the AI's moves in the evaluation are random ones
SCORE_MASK = 0xFFFF  # the points are read in 16 bits: above them a game may keep something else
MOST_LIVES = 99
NEEDS = (
    "The real-game bench needs stable-retro, which is not installed. "
    'Install it with: pip install -e ".[realgames]"'
)
ENCODINGS = {"u8": Encoding.U8, "u16le": Encoding.U16LE, "u16be": Encoding.U16BE}
KINDS = {"score": VariableKind.SCORE, "lives": VariableKind.LIVES}


Screen = tuple[int, int, int, bytes]  # width, height, channels, pixels


class Core(Protocol):
    """A console with a game in it, as little of one as the bench needs."""

    system: str
    buttons: tuple[str, ...]

    def step(self, held: frozenset[str]) -> None: ...  # one frame

    def ram(self) -> bytes: ...

    def screen(self) -> Screen: ...

    def save(self) -> bytes: ...

    def load(self, state: bytes) -> None: ...

    def truth(self, name: str) -> int | None: ...  # "score" or "lives", as the game has it

    def close(self) -> None: ...


# Where the console is when the app first sees it (T-1098). "game": inside the game,
# from the save stable-retro keeps with it, as a person has the game going before the
# AI is started. "power-on": from the title screen, menus and all.
STARTS = ("game", "power-on")
DEFAULT_START = "game"
START_WORDS = {"game": ", started inside the game", "power-on": ", started from power on"}


class RetroCore:
    """A stable-retro game, started inside the game or from power on (``start``)."""

    def __init__(self, game: str, start: str = DEFAULT_START) -> None:
        if start not in STARTS:
            raise ConfigurationError(f"start is one of {', '.join(STARTS)}; not {start!r}.")
        try:
            import stable_retro as retro
        except ImportError as exc:
            raise ConfigurationError(NEEDS) from exc
        try:
            self._env = retro.make(
                game,
                state=retro.State.DEFAULT if start == "game" else retro.State.NONE,
                use_restricted_actions=retro.Actions.ALL,
                render_mode=None,
            )
        except FileNotFoundError as exc:
            raise ConfigurationError(f"stable-retro has no ROM for {game!r}: {exc}") from exc
        self._env.reset()
        raw = self._env.unwrapped
        if start == "game" and not getattr(raw, "initial_state", None):
            self._env.close()
            raise ConfigurationError(
                f"stable-retro keeps no start inside the game for {game!r}; "
                "run it with --start power-on."
            )
        self.start = start
        self._raw = raw
        self._names = [str(b).lower() if b else "" for b in raw.buttons]
        self.buttons = tuple(n for n in self._names if n)
        self.system = str(raw.system)

    def step(self, held: frozenset[str]) -> None:
        mask = np.array([1 if n and n in held else 0 for n in self._names], dtype=np.uint8)
        self._raw.em.set_button_mask(mask, 0)
        self._raw.em.step()
        self._raw.data.update_ram()

    def ram(self) -> bytes:
        return bytes(self._raw.get_ram().tobytes())

    def screen(self) -> tuple[int, int, int, bytes]:
        image = self._raw.em.get_screen()
        height, width, channels = image.shape
        return width, height, channels, np.ascontiguousarray(image).tobytes()

    def save(self) -> bytes:
        return bytes(self._raw.em.get_state())

    def load(self, state: bytes) -> None:
        self._raw.em.set_state(state)
        self._raw.data.update_ram()

    def truth(self, name: str) -> int | None:
        try:
            return int(self._raw.data.lookup_value(name))
        except (KeyError, ValueError, RuntimeError):
            return None

    def close(self) -> None:
        self._env.close()


@dataclass(frozen=True, slots=True)
class Played:
    """What a stretch of play came to, by the game's own count."""

    points: int = 0
    lost: int = 0  # lives
    frames: int = 0
    games: int = 0  # times the score started again

    def __add__(self, other: Played) -> Played:
        return Played(
            self.points + other.points,
            self.lost + other.lost,
            self.frames + other.frames,
            self.games + other.games,
        )

    def __sub__(self, other: Played) -> Played:
        return Played(
            self.points - other.points,
            self.lost - other.lost,
            self.frames - other.frames,
            self.games - other.games,
        )

    def describe(self) -> str:
        lives = max(1, self.lost)
        return (
            f"{self.points} points, {self.lost} lives lost, {self.frames} frames: "
            f"{self.points / lives:.1f} points a life, {self.frames / lives:.0f} frames a life, "
            f"{1000 * self.points / max(1, self.frames):.2f} points per 1000 frames"
        )


def total(parts: Sequence[Played]) -> Played:
    out = Played()
    for part in parts:
        out = out + part
    return out


class TruthCount:
    """The game's score and lives, counted along the timeline being played.

    A rise of the score is points; a fall is the score starting again (a new
    game); the lives one fewer is a life lost. :meth:`mark` and :meth:`back`
    go with a save state and its load, so play that is put back is not counted.
    """

    def __init__(self) -> None:
        self.played = Played()
        self._last: tuple[int, int | None] | None = None

    def look(self, score: int | None, lives: int | None, frames: int) -> None:
        points = lost = games = 0
        if score is not None:
            score &= SCORE_MASK
            if lives is not None and not 0 <= lives <= MOST_LIVES:
                lives = None
            if self._last is not None:
                before, lives_before = self._last
                if score > before:
                    points = score - before
                elif score < before:
                    games = 1
                if lives is not None and lives_before is not None and lives == lives_before - 1:
                    lost = 1
            self._last = (score, lives)
        self.played = self.played + Played(points, lost, frames, games)

    def mark(self) -> tuple[Played, tuple[int, int | None] | None]:
        return self.played, self._last

    def back(self, mark: tuple[Played, tuple[int, int | None] | None]) -> None:
        self.played, self._last = mark


class CoreAdapter(EmulatorAdapter):
    """A :class:`Core` as the app's emulator. The truth count is the bench's own."""

    name = "core"
    display_name = "Console core (real-game bench)"

    def __init__(self, *, core: Callable[[], Core], game: str = "game") -> None:
        super().__init__()
        self._make = core
        self._game = game
        self._core: Core | None = None
        self._held: frozenset[str] = frozenset()
        self._slots: dict[str, tuple[bytes, Any, Screen]] = {}
        # The picture of the state last put back, until the console runs a frame (T-1223).
        self._put_back: Screen | None = None
        self.frames = 0  # of the console's clock, every one it ran
        self.loads = 0
        self.count = TruthCount()
        # While a list: every load, as (slot, played before it, played after it).
        self.capture: list[tuple[str, Played, Played]] | None = None

    @property
    def core(self) -> Core:
        if self._core is None:
            raise ConfigurationError("The console core is not connected.")
        return self._core

    def _do_connect(self, timeout_s: float) -> None:
        self._core = self._make()
        self._put_back = None
        self.frames = 0
        self.count = TruthCount()
        self.count.look(self._core.truth("score"), self._core.truth("lives"), 0)  # where it is

    def _do_disconnect(self) -> None:
        if self._core is not None:
            self._core.close()
            self._core = None

    def _do_capabilities(self) -> Capabilities:
        return Capabilities.all()

    def _do_game_info(self) -> GameInfo:
        return GameInfo(self.core.system, self._game, rom_hash=f"bench-{self._game}")

    def _do_buttons(self) -> Sequence[Button]:
        return tuple(Button(name, name.capitalize()) for name in self.core.buttons)

    def _do_memory_regions(self) -> Sequence[MemoryRegion]:
        return (MemoryRegion("ram", len(self.core.ram()), "Work RAM"),)

    def _do_read_memory(self, region: str, offset: int, length: int) -> bytes:
        return self.core.ram()[offset : offset + length]

    def _in_sight(self) -> Screen:
        """The picture an emulator would show now. A core draws nothing when a state is put
        back (stable-retro's screen is black until the next frame), where an emulator
        shows the picture it saved with the state. Without it every try the app plays
        from a saved moment began on a black screen, and it never got sure which thing
        on the screen it was (T-1223)."""
        return self.core.screen() if self._put_back is None else self._put_back

    def _do_capture_frame(self) -> Frame:
        width, height, channels, pixels = self._in_sight()
        return Frame(width, height, channels, pixels, self.frames)

    def _do_set_input(self, pressed: frozenset[Button]) -> None:
        self._held = frozenset(b.name for b in pressed)

    def _do_advance_frames(self, n: int) -> None:
        core = self.core
        for _ in range(n):
            core.step(self._held)
        self._put_back = None  # the console has drawn a picture of its own
        self.frames += n
        self.count.look(core.truth("score"), core.truth("lives"), n)

    def _do_watch_pad(self) -> frozenset[str]:
        return self._held

    def _do_set_speed(self, multiplier: float) -> None:
        pass  # a core runs as fast as it is stepped

    def _do_save_state(self, slot: str) -> None:
        self._slots[slot] = (self.core.save(), self.count.mark(), self._in_sight())

    def _do_load_state(self, slot: str) -> None:
        if slot not in self._slots:
            raise ConfigurationError(f"No save state in slot {slot!r}.")
        state, mark, self._put_back = self._slots[slot]
        self.core.load(state)
        self.loads += 1
        before = self.count.played
        self.count.back(mark)
        if self.capture is not None:
            self.capture.append((slot, before, self.count.played))


class Noisy:
    """A learner's best move, but a random one now and then; at 1.0, random buttons
    through the very same controls. Everything else is the learner's own."""

    def __init__(self, learner: Learner, random_share: float, seed: int) -> None:
        if not 0.0 <= random_share <= 1.0:
            raise ConfigurationError("random_share must be from 0 to 1.")
        self._learner = learner
        self._share = random_share
        self._rng = np.random.default_rng(seed)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._learner, name)

    def greedy(self, state: Any) -> int:
        if self._rng.random() < self._share:
            return int(self._rng.integers(len(self._learner.space)))
        return self._learner.greedy(state)


class NoisyPupil(Pupil):
    """A learner of lessons' best move, but a random one now and then: with none, every
    judged go it leads would be the same one."""

    share = 0.0
    chance = np.random.default_rng(0)

    @classmethod
    def of(cls, pupil: Pupil, random_share: float, seed: int) -> NoisyPupil:
        if not 0.0 <= random_share <= 1.0:
            raise ConfigurationError("random_share must be from 0 to 1.")
        made = cls.from_dict(pupil.to_dict(), space=pupil.space)
        assert isinstance(made, NoisyPupil)
        made.share, made.chance = random_share, np.random.default_rng(seed)
        return made

    def choose(self, row: Any) -> int:
        if self.chance.random() < self.share:
            return int(self.chance.choice(self.space.live))
        return super().choose(row)


def goes_from(capture: Sequence[tuple[str, Played, Played]], slot: str) -> tuple[Played, ...]:
    """What each go came to, from the loads of the slot the goes start from: a go
    is the play between one such load and the next. Loads of other slots are looks
    ahead that were put back; the count went back with them."""
    starts = [(before, after) for name, before, after in capture if name == slot]
    played = [starts[i + 1][0] - starts[i][1] for i in range(len(starts) - 1)]
    return tuple(p for p in played if p.frames > 0)


def evaluate(
    training: TrainingService,
    adapter: CoreAdapter,
    random_share: float,
    *,
    goes: int,
    steps: int,
    seed: int,
) -> tuple[tuple[Played, ...], tuple[int, int]]:
    """Goes with no learning, no searching and no rewinds, from where the game is, and
    how many of their steps were chosen by what lessons taught, of how many."""
    agent = training.agent
    if agent is None or training.harness is None:
        raise ConfigurationError("There is no brain to evaluate, or no save states.")
    adapter.capture, pupil = [], training.pupil
    practised = training.practice.policy if training.practice is not None else None
    try:
        results = training.compete(
            [("entrant", Noisy(agent, random_share, seed))],
            goes=goes,
            max_steps=steps,
            # The AI plays with what lessons taught it (T-1247); random buttons do not.
            pupils=None
            if random_share == 1 or pupil is None
            else {"entrant": NoisyPupil.of(pupil, random_share, seed + 1)},
            # What practice taught it plays as in a race, by chances of its own (T-1264).
            networks={"entrant": practised}
            if random_share < 1 and isinstance(practised, Policy) and practised.steps
            else None,
        )["entrant"]
        chosen = sum(r.taught_steps for r in results), sum(r.steps for r in results)
        return goes_from(adapter.capture, RACE_SLOT), chosen  # a race's own (T-1256)
    finally:
        adapter.capture = None


@dataclass(frozen=True, slots=True)
class Told:
    """A value the bench tells the AI, as a person who knew it would (``--tell``)."""

    kind: VariableKind
    region: str
    offset: int
    encoding: Encoding

    @classmethod
    def parse(cls, text: str) -> Told:
        try:
            what, where = text.split("=")
            region, offset, encoding = where.split(":")
            return cls(KINDS[what], region, int(offset), ENCODINGS[encoding])
        except (ValueError, KeyError) as exc:
            raise ConfigurationError(
                f"--tell wants score=ram:592:u16le or lives=ram:602:u8, not {text!r}."
            ) from exc


@dataclass(slots=True)
class Report:
    game: str
    minutes: float
    seed: int
    goes: list[tuple[int, Played]] = field(default_factory=list)  # (frame it ended at, played)
    steps: int = 0
    loads: int = 0
    summary: str = ""
    ai: tuple[Played, ...] = ()
    by_lessons: tuple[int, int] = (0, 0)  # the judged AI's steps they chose, of all
    practised: int = 0  # steps of practice studied (T-1264)
    random: tuple[Played, ...] = ()
    start: str = ""  # where the console was when the app first saw it (T-1098)
    # Of ``goes``, those the AI played on its own: nothing remembered, no going back (T-1181).
    own: list[tuple[int, Played]] = field(default_factory=list)
    # Of ``goes``, those handed over to the AI part of the way along (T-1185).
    handover: list[tuple[int, Played]] = field(default_factory=list)
    # Each go's (frame it ended at, own steps, aimed steps, score rises, rises within
    # KILL_SOON steps after an aimed step) (T-1199).
    aimed: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    # Each go's (frame it ended at, own steps, those with an enemy on a firing line,
    # aimed steps) (T-1222).
    lined: list[tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def limit(self) -> int:
        return int(self.minutes * FRAMES_A_MINUTE)

    def thirds(self) -> tuple[tuple[Played, ...], ...]:
        """The goes of each third of the run, by when they ended."""
        return self._in_thirds(self.goes)

    def own_thirds(self) -> tuple[tuple[Played, ...], ...]:
        """The goes the AI played on its own, of each third of the run (T-1181)."""
        return self._in_thirds(self.own)

    def handover_thirds(self) -> tuple[tuple[Played, ...], ...]:
        """The goes handed over to the AI part of the way along, of each third (T-1185)."""
        return self._in_thirds(self.handover)

    def aimed_thirds(self) -> tuple[tuple[int, int, int, int], ...]:
        """Of each third of the run: own steps, aimed steps, score rises and the rises
        soon after an aimed step, summed over its goes (T-1199)."""
        out = [[0, 0, 0, 0] for _ in range(3)]
        for frame, *counts in self.aimed:
            part = out[min(2, 3 * frame // max(1, self.limit))]
            for i, count in enumerate(counts):
                part[i] += count
        own, aimed, scored, after = zip(*out, strict=True)
        return tuple(zip(own, aimed, scored, after, strict=True))

    def lined_thirds(self) -> tuple[tuple[int, int, int], ...]:
        """Of each third of the run: own steps, those with an enemy on a firing line and,
        of them, those aimed along it, summed over its goes (T-1222)."""
        out = [[0, 0, 0] for _ in range(3)]
        for frame, *counts in self.lined:
            part = out[min(2, 3 * frame // max(1, self.limit))]
            for i, count in enumerate(counts):
                part[i] += count
        return tuple((own, lined, aimed) for own, lined, aimed in out)

    def _in_thirds(self, goes: Sequence[tuple[int, Played]]) -> tuple[tuple[Played, ...], ...]:
        out: tuple[list[Played], ...] = ([], [], [])
        for frame, played in goes:
            out[min(2, 3 * frame // max(1, self.limit))].append(played)
        return tuple(tuple(part) for part in out)

    def to_dict(self) -> dict[str, Any]:
        """The run's numbers, for the compare (T-1132): each third's goes and the
        evaluation, by the game's own count."""

        def played(parts: Sequence[Played]) -> dict[str, int]:
            sums = total(parts)
            return {
                "goes": len(parts),
                "points": sums.points,
                "lost": sums.lost,
                "frames": sums.frames,
                "games": sums.games,
            }

        return {
            "bench": REPORT_KIND,
            "game": self.game,
            "minutes": self.minutes,
            "seed": self.seed,
            "start": self.start,
            "steps": self.steps,
            "loads": self.loads,
            "thirds": [played(part) for part in self.thirds()],
            "own_thirds": [played(part) for part in self.own_thirds()],
            "handover_thirds": [played(part) for part in self.handover_thirds()],
            "aimed_thirds": [
                {"own_steps": o, "aimed_steps": a, "scored": s, "scored_after_aimed": k}
                for o, a, s, k in self.aimed_thirds()
            ],
            "lined_thirds": [
                {"own_steps": own, "lined_steps": lined, "aimed_steps": aimed}
                for own, lined, aimed in self.lined_thirds()
            ],
            "ai": played(self.ai),
            "by_lessons": list(self.by_lessons),
            "random": played(self.random),
        }

    def text(self) -> str:
        lines = [
            f"{self.game}, {self.minutes:g} minutes of the console's clock, seed {self.seed}"
            f"{START_WORDS.get(self.start, '')}: "
            f"{len(self.goes)} goes, {self.steps} steps, {self.loads} loads.",
            "The goes as played (what a rewind undid is not counted):",
        ]
        for number, part in enumerate(self.thirds(), start=1):
            lines.append(f"  third {number}: {len(part)} goes, {total(part).describe()}")
        lines.append("On its own (nothing remembered, no going back):")
        for number, part in enumerate(self.own_thirds(), start=1):
            lines.append(f"  third {number}: {len(part)} goes, {total(part).describe()}")
        lines.append("Handed over part of the way along:")
        for number, part in enumerate(self.handover_thirds(), start=1):
            lines.append(f"  third {number}: {len(part)} goes, {total(part).describe()}")
        lines.append("Kills after a lined-up, aimed step:")
        for number, (own, aimed, scored, after) in enumerate(self.aimed_thirds(), start=1):
            if not scored:
                lines.append(f"  third {number}: no score rises in the AI's own steps")
                continue
            chance = min(1.0, aimed * KILL_SOON / own) if own else 0.0
            lines.append(
                f"  third {number}: {after} of {scored} score rises came within {KILL_SOON} "
                f"steps after an aimed step ({aimed} aimed steps of {own}), "
                f"against {chance:.0%} by chance"
            )
        lines.append("Aiming at what it could hit:")
        for number, (own, lined, aimed) in enumerate(self.lined_thirds(), start=1):
            if not lined:
                lines.append(f"  third {number}: no enemy on a firing line in the AI's own steps")
                continue
            lines.append(
                f"  third {number}: an enemy on a firing line on {lined} of {own} own steps "
                f"({lined / own:.0%}), aiming along it on {aimed} of those ({aimed / lined:.0%})"
            )
        if self.ai or self.random:
            lines.append(
                "What it learned (best move, no learning, no rewinds), and random buttons:"
            )
            for name, played in (("the AI", self.ai), ("random", self.random)):
                per_go = sorted(p.points for p in played)
                middle = per_go[len(per_go) // 2] if per_go else 0
                lines.append(
                    f"  {name}: {len(played)} goes, {total(played).describe()}; "
                    f"points a go: median {middle}, best {per_go[-1] if per_go else 0}"
                )
            if self.practised:
                lines.append(f"  the AI had studied {self.practised:,} steps of practice")
            if self.by_lessons[0]:
                chosen, steps = self.by_lessons
                lines.append(f"  the AI chose by its lessons on {chosen} of {steps} steps")
        if self.summary:
            lines.append(self.summary)
        return "\n".join(lines)


def run(
    core: Callable[[], Core],
    *,
    game: str,
    minutes: float = DEFAULT_MINUTES,
    seed: int = 0,
    eval_goes: int = DEFAULT_EVAL_GOES,
    eval_steps: int = DEFAULT_EVAL_STEPS,
    tell: Sequence[Told] = (),
    values: Mapping[str, float] | None = None,
    start: str = "",
    practise: bool = True,
) -> Report:
    """Train on ``core`` for ``minutes`` of its clock, then evaluate. ``values`` sets
    what reward rows are worth by the kind of their trigger (``{"setback": -1}``),
    for asking "what if a life cost less?" without changing the app. ``start`` is
    where ``core`` starts the console, for the report to say. ``practise`` off trains as
    the app did before T-1263."""
    if minutes <= 0:
        raise ConfigurationError("minutes must be more than nought.")
    report = Report(game, minutes, seed, start=start)
    registry = AdapterRegistry()
    registry.register(CoreAdapter)
    with tempfile.TemporaryDirectory() as scratch:
        data = Path(scratch)
        bus = EventBus()
        connection = ConnectionService(registry, bus, states_dir=data / "states")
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
            store=BrainStore(data / "brains"),
            goals=goals,
            rewards=rewards,
            look_ahead=True,
            ways=WayStore(data / "ways"),
            keeps_per_go=KEEPS_PER_GO,  # as the app (T-1099)
            ask_before_waking=True,  # as the app (T-1100)
            own_every=OWN_EVERY,  # as the app (T-1180)
            practise=practise,  # as the app (T-1263)
            seed=seed,
        )
        connection.connect(CoreAdapter.name, core=core, game=game)
        adapter = connection.adapter
        assert isinstance(adapter, CoreAdapter)
        try:
            knowledge = discovery.knowledge
            assert knowledge is not None
            for told in tell:
                variable = knowledge.propose(
                    told.region,
                    told.offset,
                    encoding=told.encoding,
                    kind=told.kind,
                    evidence=[Evidence("test", "told by the bench", 6.0)],
                    name=told.kind.label,
                )
                knowledge.confirm(variable.id)
            training.set_go_until_over(True)
            training.start(Mode.INDEPENDENT)
            go, start, fresh = training.episodes, adapter.count.played, False
            while adapter.frames < report.limit:
                training.step()
                report.steps += 1
                if fresh:  # the first step of a go: the count at the spot it starts from
                    start, fresh = adapter.count.played, False
                if training.episodes != go:
                    report.goes.append((adapter.frames, adapter.count.played - start))
                    last = training.history[-1].result if training.history else None
                    if last is not None:  # T-1199
                        report.aimed.append(
                            (
                                adapter.frames,
                                last.own_steps,
                                last.aimed_steps,
                                last.scored,
                                last.scored_after_aimed,
                            )
                        )
                        report.lined.append(  # T-1222
                            (adapter.frames, last.own_steps, last.lined_steps, last.aimed_steps)
                        )
                    if last is not None and last.handover:
                        report.handover.append(report.goes[-1])  # T-1185
                    elif last is not None and last.own:
                        report.own.append(report.goes[-1])  # T-1181
                    go, fresh = training.episodes, True
                    _set_values(rewards, values)
            report.loads = adapter.loads
            report.summary = discovery.summary()
            if training.practice is not None:
                report.practised = training.practice.policy.steps
            training.stop()
            if eval_goes and training.harness is not None:
                training.harness.restore()  # the spot the goes start from
                observation.expect_jump()
                report.ai, report.by_lessons = evaluate(
                    training,
                    adapter,
                    EVAL_RANDOM,
                    goes=eval_goes,
                    steps=eval_steps,
                    seed=seed + 100,
                )
                report.random, _ = evaluate(
                    training, adapter, 1.0, goes=eval_goes, steps=eval_steps, seed=seed + 200
                )
        finally:
            connection.disconnect()
    return report


def _set_values(rewards: RewardService, values: Mapping[str, float] | None) -> None:
    profile = rewards.profile
    if profile is None or not values:
        return
    for behaviour in list(profile):
        want = values.get(behaviour.id, values.get(behaviour.trigger.kind.value))
        if want is not None and behaviour.value != want:
            rewards.set_value(behaviour.id, want)


def _value(text: str) -> tuple[str, float]:
    try:
        name, number = text.split("=")
        return name, float(number)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"wants kind=number (setback=-1), not {text!r}.") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Train the app on a real console game and score it by the game."
    )
    parser.add_argument("game", help="a game stable-retro has the ROM of (Airstriker-Genesis-v0)")
    parser.add_argument("--minutes", type=float, default=DEFAULT_MINUTES, help="console time")
    parser.add_argument("--seed", type=int, default=0, help="the learner's dice")
    parser.add_argument("--eval-goes", type=int, default=DEFAULT_EVAL_GOES)
    parser.add_argument("--eval-steps", type=int, default=DEFAULT_EVAL_STEPS)
    parser.add_argument(
        "--tell",
        action="append",
        default=[],
        type=Told.parse,
        help="tell the AI a value as a person would: score=ram:592:u16le, lives=ram:602:u8",
    )
    parser.add_argument(
        "--value",
        action="append",
        default=[],
        type=_value,
        help="what rows of a trigger kind (or one row's id) are worth: setback=-1",
    )
    parser.add_argument(
        "--start",
        choices=STARTS,
        default=DEFAULT_START,
        help="where the console is when the app first sees it: inside the game, as when a "
        "person has it going (the default), or from power on, title screen and menus first",
    )
    parser.add_argument(
        "--old-way", action="store_true", help="train without practice, as before T-1263"
    )
    parser.add_argument("--log", type=Path, help="write the app's log to this file")
    parser.add_argument(
        "--json", type=Path, help="also write the run's numbers to this file, for the compare"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.log is not None:
        logging.basicConfig(
            filename=args.log,
            filemode="w",
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    if args.json is not None and not args.json.parent.is_dir():
        print(
            f"Could not write {args.json}: there is no folder {args.json.parent}.", file=sys.stderr
        )
        return 2
    try:
        RetroCore(args.game, args.start).close()  # say what is missing before anything is built
        report = run(
            lambda: RetroCore(args.game, args.start),
            game=args.game,
            minutes=args.minutes,
            seed=args.seed,
            eval_goes=args.eval_goes,
            eval_steps=args.eval_steps,
            tell=args.tell,
            values=dict(args.value),
            start=args.start,
            practise=not args.old_way,
        )
    except ConfigurationError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(report.text())
    if args.json is not None:
        try:
            args.json.write_text(json.dumps(report.to_dict(), indent=1) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Could not write {args.json}: {exc.strerror or exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
