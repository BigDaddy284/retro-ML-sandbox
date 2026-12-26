"""The AI watches the screen while it plays and learns what things are (T-976).

Once the AI knows which thing on the screen is itself (T-974), every few steps
of a go it looks at the screen: the tracker follows the things (T-972), the
player's track is picked out (by its kind, or at the go's first look by where
the player was found), and the touches are set against the lives lost and the
score rises memory reported in the same steps (T-975). Between goes the
service asks :meth:`ScreenWatch.roles` and logs what changed.

The kinds ("thing 3") live as long as the app runs; keeping them with the
game across sessions is a later task.

Since T-987 the player is known by its looks when the finding has its colours
(:class:`~retro_ai_lab.observation.signature.ColourSignature`): each look picks
it out of the screen afresh, so a jump, a locked camera or standing on the
ground no longer lose it, and "me" is a box (:attr:`ScreenWatch.me`) rather
than a track. A finding without colours is followed as a track, as before.

Since T-989 every look in which it sees itself also reads what is around it
(:mod:`retro_ai_lab.observation.surroundings`): the floor either side, the way
at its own height and what is under it. The brain is given those first.

Since T-993 the watch also measures the new ground the go covers
(:mod:`retro_ai_lab.observation.ground`): the camera's travel on a game that
scrolls, where it stands on a screen that does not, in steps of its own
size. A cut to another place, or a life lost with a jump of the screen, puts
it back where the go began. The
runner asks :meth:`ScreenWatch.take_new_ground` after every look and the
reward service pays it.

Since T-1062 it also counts the ground the life it is on has not covered
(:meth:`ScreenWatch.take_life_ground`), started over wherever it takes the game
to have put the player back after a life lost. Nothing is paid for it: a try in
a search for a way past is judged by it, since after a put-back the go has been
beyond everything within reach.
"""

from __future__ import annotations

import copy
import logging
import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from retro_ai_lab.core import ConfigurationError, Frame
from retro_ai_lab.learning.places import Thing
from retro_ai_lab.observation.camera_memory import CameraMemory
from retro_ai_lab.observation.ground import Ground, Kept
from retro_ai_lab.observation.objects import ObjectCatalogue
from retro_ai_lab.observation.places import same_view
from retro_ai_lab.observation.signature import Box
from retro_ai_lab.observation.sprites import SpriteTag
from retro_ai_lab.observation.surroundings import NOTHING_BELOW, Surroundings, read
from retro_ai_lab.observation.tracking import ObjectTracker, Track
from retro_ai_lab.training.shooting import FiringLines
from retro_ai_lab.training.shots import ShotFinder
from retro_ai_lab.understanding.player import PlayerFinding
from retro_ai_lab.understanding.roles import Happening, Role, RoleLearner, within

log = logging.getLogger(__name__)

DEFAULT_LOOK_EVERY = 2  # steps between two looks (a look costs a screenshot and ~15 ms)
# Looks after a touch in which a life lost is put down to it: 6 s at a look every 8
# frames. It was 30 (T-1051): a game whose dying takes 3.5 s was barely inside that.
SOON_LOOKS = 45
FIRST_LOOK_REACH = 16  # pixels from where the player was found, at a go's first look
PART_REACH = 128  # pixels across within which a thing is in the brain's view (T-978)
# Sightings in a row a thing must have moved between to be taken as moving (T-1086).
MOVING_LOOKS = 3
# A thing narrower or lower than this is not aimed at for moving (T-1242): a spark, a
# digit's stroke, a drop of blood.
AIM_LEAST = 6
NEAR = 48  # pixels across within which a thing is "close" rather than "coming"
LEVEL = 8  # pixels within which a thing is level with the player, or on top of it
HIDE_MARGIN = 1  # pixels round the player's own colours left out with it (its outline)
LOOK_SHIFT = 32  # pixels the camera may move between two looks, either way (T-992)
CUT = 0.25  # share of the screen no camera move explains: a cut to another place (T-993)
JOLT = 0.02  # ... and the share that, with a life lost about then, is a respawn
BACK_LOOKS = 4  # looks between the life lost and the jolt for the two to be one event
# A cut this many looks or fewer after a life was lost is the game putting the player
# back (a card, a fade, the level drawn again), however many screens it takes (T-1038).
RESPAWN_LOOKS = 60
MOST_PLACES = 16  # places a go is taken to pass through at most; each keeps two screens
FOLLOWED_OVER = 200  # looks with the camera moving that its measure is judged over
LOST_LEAST = 20  # ... of which this many unmeasured, and more than the share below,
LOST_SHARE = 0.2  # mean the camera cannot be followed here: no ground is counted


def side(apart: int, *, near: int | None = NEAR) -> int:
    """A few coarse answers, not exact pixels, so the brain's table stays small:
    -2 far before, -1 close before, 0 level, 1 close after, 2 far after
    (without ``near``: only -1, 0 and 1)."""
    if abs(apart) <= LEVEL:
        return 0
    sign = 1 if apart > 0 else -1
    if near is None or abs(apart) <= near:
        return sign
    return 2 * sign


@dataclass(frozen=True, slots=True)
class Mark:
    """A moment of a go the watch can be put back to (T-1000): where the ground count
    stood and where the player was last seen; and the last screen the watch had
    looked at, with the box it hid in it (T-1023), or None before a go's first look."""

    ground: Kept
    last_me: tuple[int, int] | None
    screen: Frame | None = None
    hide: tuple[int, int, int, int] | None = None


def _moving(track: Track) -> bool:
    """Whether a thing is moving in the level now (T-1086): its place moved between
    each of its last three sightings. Once is not enough: a thing coming into sight
    at the screen's edge, or a counter on the glass the camera has not yet been told
    from, seems to move once and then stays put."""
    last = track.history[-MOVING_LOOKS:]
    if len(last) < MOVING_LOOKS:
        return False
    return all(abs(b[1] - a[1]) + abs(b[2] - a[2]) > 1 for a, b in pairwise(last))


class ScreenWatch:
    def __init__(
        self,
        player: PlayerFinding,
        *,
        catalogue: ObjectCatalogue | None = None,
        soon: int = SOON_LOOKS,
    ) -> None:
        self._player = player
        self._tracker = ObjectTracker(catalogue, max_shift=LOOK_SHIFT)
        self._learner = RoleLearner(soon=soon)
        self._sign = player.colours  # what the player looks like, when the finding says (T-987)
        self._me: int | None = None  # the player's track, when it has no colours to go by
        self._box: Box | None = None  # where the player was seen at the last look
        # Learned from the player's track when it has one. The finding's kind is a name
        # from the catalogue of whoever found it; it means something here only when
        # the caller handed over that same catalogue.
        self._my_kind = player.kind if catalogue is not None else None
        self._last_me: tuple[int, int] | None = None  # where the player was last seen
        self._looks = 0
        self._looks_this_go = 0
        self._told: dict[str, tuple[str, str]] = {}
        # What the summary every ten goes reports (T-977).
        self._seen_me = 0
        self._lives_lost = 0
        self._lives_after_touch = 0
        self._lives_after_closest = 0  # with no touch seen: put down to the closest thing
        self._lives_after_fall = 0
        # Falling out of the bottom of the screen (T-988).
        self._soon = soon
        self._before: Box | None = None  # the sighting before the last, if a look apart
        self._last_box: Box | None = None  # the last sighting, kept while out of sight
        self._nothing_under = False  # at its last sighting, only backdrop below it
        self._fell_at: int | None = None  # the look at which it went out of sight, falling
        self._was_seen = False  # it was in sight at the look before
        self._around: Surroundings | None = None  # what was around it at the last look (T-989)
        # The new ground the go covers (T-993).
        self._ground = Ground()
        self._new_ground = 0  # steps found since the last take
        self._ground_again = 0  # steps the story covered again since the last take (T-1028)
        self._life_ground = 0  # steps new to the life it is on since the last take (T-1062)
        self._life_said = False
        self._jolt_at: int | None = None  # the last jolt that found it somewhere else
        self._prior_box: Box | None = None  # its last sighting before this look
        self._lost_at: int | None = None  # the last look that heard of a life lost
        self._was_jolt = False  # the look before was a jolt too
        # The places the go has been in (T-1038), by their number in the ground's
        # count: the screen at the door of each, and the screen it last left each by.
        self._doors: list[Frame | None] = [None]
        # The game's memory as it was at each place's door, where it was handed over
        # (T-1049): what its count of the camera reads there.
        self._door_memory: list[bytes | None] = [None]
        self._count_at: int | None = None  # the look its count went to the door's
        self._count_said = False
        self._lefts: list[Frame | None] = [None]
        self._arriving = False  # the screen jumped, and where it is has not been settled
        self._last_frame: Frame | None = None  # the screen of the look before
        self._life_at: int | None = None  # the last look that heard of a life lost
        # The look it was taken to be in another place at, and the place before.
        self._came: tuple[int, int] | None = None
        self._quiet = False  # a try's watch says nothing of the places it comes to
        # Looks in which the camera moved: True where the move was measured, False
        # where it was not (a jolt). Kept from go to go: it is about the game.
        self._measured: deque[bool] = deque(maxlen=FOLLOWED_OVER)
        # The game's own count of where its camera is, found from the looks (T-1020):
        # which bytes of the memory handed over with each screen move as the screen
        # slides. Kept from go to go, like the above.
        self._camera = CameraMemory()
        self._layout: tuple[tuple[str, int], ...] = ()  # the regions handed over, and their sizes
        self._memory: bytes | None = None  # the memory at the last look, if the next can use it
        # The last screen looked at in this go and the box hidden in it (T-1023).
        self._shown: tuple[Frame | None, tuple[int, int, int, int] | None] = (None, None)
        self._said: set[tuple[int, int]] = set()  # the bytes found that the log has named
        self._strip_said = False  # the log has said that a strip of the screen stands still
        # The player's own shots (T-1196): found at each look, and the directions they
        # went kept from go to go, as what the game is.
        self._shots = ShotFinder()
        self._lines = FiringLines()
        self._step = 0  # the go's step at the last look, for the aim (T-1197)

    @property
    def camera_bytes(self) -> tuple[tuple[str, int] | None, tuple[str, int] | None]:
        """Where the game keeps count of its camera, as far as the looks have shown
        (T-1020): the memory region and the byte in it that moves as the screen slides
        across, and the one for up and down; None for a way no byte has proved itself."""
        across, down = self._camera.found
        return (self._where(across), self._where(down))

    def _where(self, byte: int | None) -> tuple[str, int] | None:
        if byte is None:
            return None
        for name, size in self._layout:
            if byte < size:
                return (name, byte)
            byte -= size
        return None

    @property
    def player(self) -> PlayerFinding:
        return self._player

    @property
    def looks(self) -> int:
        return self._looks

    @property
    def seen_me(self) -> int:
        """Looks in which the thing it takes for itself was in sight."""
        return self._seen_me

    @property
    def lives_lost(self) -> int:
        return self._lives_lost

    @property
    def lives_after_touch(self) -> int:
        """Lives lost soon after touching something."""
        return self._lives_after_touch

    @property
    def lives_after_closest(self) -> int:
        """Lives lost with no touch seen, put down to the thing that was closest (T-1051)."""
        return self._lives_after_closest

    @property
    def lives_after_fall(self) -> int:
        """Lives lost after it went out of sight falling, with nothing under it."""
        return self._lives_after_fall

    @property
    def tracker(self) -> ObjectTracker:
        return self._tracker

    @property
    def player_track(self) -> int | None:
        """The track followed as the player (None when it is known by its colours)."""
        return self._me

    @property
    def shots(self) -> ShotFinder:
        """The player's own shots, as the last look found them (T-1196)."""
        return self._shots

    @property
    def lines(self) -> FiringLines:
        """The ways the player can fire, and the way it last did (T-1214)."""
        return self._lines

    @lines.setter
    def lines(self, lines: FiringLines) -> None:
        if not isinstance(lines, FiringLines):
            raise ConfigurationError("Only firing lines can be handed to the watch.")
        self._lines = lines

    @property
    def me(self) -> Box | None:
        """Where the AI saw itself at the last look (x, y, width, height); None when
        it did not."""
        return self._box

    @property
    def like_itself(self) -> bool:
        """Whether the AI saw itself at the last look at half its known size or more,
        across and up and down (T-1211): a smaller box is most likely round something
        else that has its colours. (A box is never more than twice its size: see
        :meth:`ColourSignature.find`.) Known without a size, wherever it is seen will
        do."""
        box = self.me
        if box is None or self._sign is None:
            return box is not None
        _, _, w, h = box
        return 2 * w >= self._sign.width and 2 * h >= self._sign.height

    @property
    def spot(self) -> tuple[int, int]:
        """Where the AI is in the level, in pixels (T-1018): the camera's travel since
        the go began, plus where on the screen it last saw itself. On a screen that
        never scrolls that is where it stands on the screen; where it has not seen
        itself, the camera's travel alone. Only for telling whether it has moved."""
        x, y = self._ground.place if self._ground.scrolls else (0, 0)
        if self._last_me is not None:
            x, y = x + self._last_me[0], y + self._last_me[1]
        return (x, y)

    @property
    def around(self) -> Surroundings | None:
        """What was around it at the last look: the floor either side, the way at its
        own height, what is under it (T-989). None when it did not see itself."""
        return self._around

    @property
    def ground(self) -> Ground:
        """The new ground this go has covered so far (T-993)."""
        return self._ground

    @property
    def scrolls(self) -> bool:
        """Whether the screen has been seen to scroll since the watch began (T-1144): a
        game played on one screen never does, and its new ground is where the player
        walked on it."""
        return self._ground.scrolls

    @property
    def still(self) -> bool:
        """Whether the camera has not been seen to move for a good while (T-1152,
        ``Ground.still``): there is no new ground to be got to by going anywhere."""
        return self._ground.still

    @property
    def quiet_looks(self) -> int:
        """Looks running in which the camera has not been seen to move (T-1252)."""
        return self._ground.quiet

    @property
    def follows_camera(self) -> bool:
        """Whether the camera's moves can be measured well enough on this game to
        count new ground by (T-993). Not when, of the last looks in which it moved, a
        fifth or more (and 20 at least) could not be measured: a screen too small or a
        scroll too fast leaves too little of the picture to compare, and counting only
        the moves that can be measured would pay for going slowly."""
        unmeasured = len(self._measured) - sum(self._measured)
        return not (unmeasured >= LOST_LEAST and unmeasured > LOST_SHARE * len(self._measured))

    def take_new_ground(self) -> int:
        """The steps of new ground found since the last call (T-993); they are given
        once."""
        new, self._new_ground = self._new_ground, 0
        return new

    def take_life_ground(self) -> int:
        """The steps found since the last call that the life it is on had not covered
        (T-1062): the same as :meth:`take_new_ground` until the game first puts the
        player back, and from then on also ground the go walks again. Given once.
        Nothing is paid for them: they tell a try that got past from one that did
        not."""
        fresh, self._life_ground = self._life_ground, 0
        return fresh

    def take_ground_again(self) -> int:
        """The steps found since the last call that the go had been paid for before it
        was put back to a saved moment (T-1028): a go played straight would be paid
        them here. Given once; nothing in a go that never went back."""
        again, self._ground_again = self._ground_again, 0
        return again

    def begin_go(self) -> None:
        """A go starts from the checkpoint: new tracks, the player looked for afresh."""
        self._tracker.reset()
        self._shots.forget()
        self._lines.forget_aim()
        self._shown = (None, None)
        self._memory = None  # the game was put to its start: no move to read across that
        self._ground.begin()
        self._new_ground = 0
        self._ground_again = 0
        self._life_ground = 0
        self._jolt_at = None
        self._prior_box = None
        self._lost_at = None
        self._was_jolt = False
        # (A cut not settled when the last go ended settles at this go's first look,
        # as the place it begins in: that screen is its door.)
        self._doors, self._lefts = [None], [None]
        self._door_memory = [None]
        self._count_at = None
        self._life_at = None
        self._came = None
        self._around = None
        self._me = None
        self._box = None
        self._last_me = None
        self._looks_this_go = 0
        self._before = None
        self._last_box = None
        self._fell_at = None
        self._nothing_under = False
        self._was_seen = False

    def mark(self) -> Mark:
        """This moment, to be put back to if the game is (T-1000)."""
        return Mark(self._ground.keep(), self._last_me, *self._shown)

    def back_to(self, mark: Mark) -> None:
        """The game was put back to the moment ``mark`` was taken (a save loaded).

        The tracker starts afresh, so the jump is not measured as a move of the
        camera or taken for a cut to another place. What was waiting from the last
        looks is dropped: a jolt, a life lost (it would be read as a respawn at the
        start of the go), a fall, touches not yet blamed. The ground is put back:
        what was reached stays reached, and it is in the place it was in then
        (T-1038). The counts for the summary stay.

        The tracker starts from the screen of the moment gone back to, where the mark
        has it (T-1023): the next look is then measured against that screen like any
        other. Started from nothing, that look read as no move at all, and up to a
        step of the camera's travel dropped out of the ground counted every time a
        go went back: most of what kept the count from matching the game's own.
        Showing it the screen is no look: nothing is counted or learnt from it. The
        game's memory is still not read across (T-1020): that look is the picture's
        alone.

        A moment from before the game put the player back (T-1062) is a moment of the
        life that went: that life is on again, as far as it had got.
        """
        if not isinstance(mark, Mark):
            raise ConfigurationError("Only a moment this watch marked can be gone back to.")
        if mark.screen is None:
            self._tracker.reset()
        else:
            self._tracker.start_from(mark.screen, hide=mark.hide)
        self._shown = (mark.screen, mark.hide)
        self._shots.forget()  # what was in flight was undone with the rest
        self._memory = None  # nor across this
        self._ground.put_back(mark.ground)
        self._count_at = None
        self._learner.let_go()
        self._jolt_at = None
        self._prior_box = None
        self._lost_at = None
        self._was_jolt = False
        # The places it has been in stay known; a jump not yet settled, a life lost
        # and a place just taken up belong to what was undone (T-1038).
        self._arriving = False
        self._last_frame = mark.screen
        self._life_at = None
        self._came = None
        self._around = None
        self._me = None
        self._box = None
        self._last_me = mark.last_me
        self._before = None
        self._last_box = None
        self._fell_at = None
        self._nothing_under = False
        self._was_seen = False

    def trial(self, mark: Mark) -> ScreenWatch:
        """A watch for a try from the moment ``mark`` was taken: the same player, a
        copy of the ground put back to that moment, and whether the camera can be
        followed here. Its looks change nothing in this watch, its
        :meth:`take_new_ground` is what the try would be paid, and its
        :meth:`take_life_ground` what tells whether it got past (T-1062): counted by
        the life the moment was taken in, whatever this watch has seen since."""
        if not isinstance(mark, Mark):
            raise ConfigurationError("Only a moment this watch marked can be tried from.")
        other = ScreenWatch(self._player, soon=self._soon)
        other._my_kind = None  # a kind is a name in this watch's own catalogue
        other._ground = self._ground.copy()
        other._ground.put_back(mark.ground)
        # It knows the places the go has been in, and settles a jump as the go would
        # (T-1038); what it comes to is its own, and it says nothing of it.
        other._doors, other._lefts = list(self._doors), list(self._lefts)
        other._quiet = True
        other._last_me = mark.last_me
        other._measured = deque(self._measured, maxlen=self._measured.maxlen)
        other._tracker.read_like(self._tracker)  # under a still strip or not (T-1061)
        other._lines = self._lines.copy()  # what it fires is its own
        return other

    def twin(self) -> ScreenWatch:
        """A watch that knows all this one has learned and is apart from it (T-1224): for a
        go that is no lesson, whose looks must change nothing here. Unlike a
        :meth:`trial` it is no try from a moment of a go: it begins goes of its own."""
        other = copy.deepcopy(self)
        other._quiet = True
        return other

    def look(
        self,
        frame: Frame,
        *,
        lost: int = 0,
        scored: int = 0,
        memory: Mapping[str, bytes] | None = None,
        pressed: Iterable[str] = (),
        held: Iterable[str] | None = None,
        step: int | None = None,
    ) -> None:
        """Look at a screen. ``pressed`` is every button held since the last look and
        ``step`` the go's step (T-1196): by them the watch finds the player's own shots;
        without ``step`` its own count of looks stands in. ``held`` is what the last
        step alone held, by which the player points somewhere (T-1214); without it
        ``pressed`` stands in.

        ``memory`` is the game's memory as it was read with this screen, region by
        region (T-1020): from it and the last look's the watch learns which byte moves
        as the camera does, and once one has proved itself tells the tracker what the
        camera's move was, for it to take where the picture cannot say. Without
        ``memory`` the picture is all there is, as before. So it is at a look in which
        a life went: the game may have put the player back, and a count that jumped is
        no move for the tracker to try."""
        now = self._memory_now(memory)
        was, self._memory = self._memory, now
        expect = None
        if was is not None and now is not None and not lost:
            expect = self._camera.expect(was, now)
        self._prior_box = self._last_box
        if self._sign is not None:
            # By its colours: nearest where it was last seen, or at the start of a go
            # where the player was found (the go starts from that spot).
            near = self._last_me if self._last_me is not None else self._player.start
            self._box = self._sign.find(frame, near=near)
            # The tracker follows everything else: with the player left out of its
            # picture, nothing the player stands on or touches is one patch with it.
            hide = None
            if self._box is not None:
                x, y, w, h = self._box
                hide = (x - HIDE_MARGIN, y - HIDE_MARGIN, w + 2 * HIDE_MARGIN, h + 2 * HIDE_MARGIN)
            tracks = self._tracker.update(frame, hide=hide, expect=expect)
            self._shown = (frame, hide)
        else:
            tracks = self._tracker.update(frame, expect=expect)
            self._shown = (frame, None)
            self._me = self._find_me(tracks)
            me = next((t for t in tracks if t.id == self._me), None)
            if me is not None and me.missing == 0:
                self._box = (me.x, me.y, me.width, me.height)
                if me.kind is not None and not me.cut_out and not me.merged:
                    self._my_kind = me.kind
            else:
                self._box = None
        if self._tracker.windowed and not self._strip_said and not self._quiet:
            self._strip_said = True
            log.info(
                "A strip of the screen stands still while the rest slides (a status bar, "
                "most likely), and it was outvoting the little that moves. The AI reads "
                "how far the screen slid from the part that moves."
            )
        if was is not None and now is not None:
            self._learn_camera(was, now)
        if self._box is None and self._sign is not None and self._was_seen and self._falling():
            self._fell_at = self._looks
        happened: list[Happening] = []
        fell = bool(lost) and self._a_fall(lost)
        if lost and not fell:
            happened.append(Happening.LIFE_LOST)
        self._around = None
        if self._box is not None:
            x, y, w, h = self._box
            self._seen_me += 1
            self._last_me = (x + w // 2, y + h // 2)
            self._before, self._last_box = self._last_box if self._was_seen else None, self._box
            self._around = read(frame, self._box, self._tracker.catalogue.background)
            self._nothing_under = (
                self._sign is not None
                and self._around is not None
                and self._around.under == NOTHING_BELOW
            )
            self._fell_at = None  # in sight again: it did not fall out of the screen
        self._was_seen = self._box is not None
        self._step = self._looks if step is None else step
        pressed = frozenset(pressed)
        self._lines.look(self._step, pressed, pressed if held is None else frozenset(held))
        self._see_shots(tracks, pressed, self._step)
        self._cover_ground(lost, frame)
        self._last_frame = frame
        if scored:
            happened.append(Happening.SCORE_UP)
        # The player's own shots are none of the things it learns about (T-1198).
        others = [t for t in tracks if not self._shots.shots(t.id)]
        self._learner.observe(
            self._looks, others, self._me, happened, me=self._box if self._sign else None
        )
        if lost:
            self._say_lost(fell)
        self._looks += 1
        self._looks_this_go += 1

    def _see_shots(self, tracks: Sequence[Track], pressed: Iterable[str], step: int) -> None:
        """The player's own shots at this look (T-1196), its own track left out."""
        mine = self._me
        self._shots.look(
            self._box,
            [t for t in tracks if t.id != mine],
            step=step,
            pressed=pressed,
            own=self._lines.own,
        )
        # What the learner noted of a shot before it was known for one is dropped.
        self._learner.forget(self._shots.fired)

    def _memory_now(self, memory: Mapping[str, bytes] | None) -> bytes | None:
        """The memory handed over with a screen as one run of bytes, region by region
        in the order of their names. Other regions or sizes than before is another
        game, or this one read another way: what was learnt of the camera is void."""
        if memory is None:
            return None
        if (
            not isinstance(memory, Mapping)
            or not memory
            or any(
                not isinstance(k, str) or not isinstance(v, (bytes, bytearray)) or not v
                for k, v in memory.items()
            )
        ):
            raise ConfigurationError(
                "memory must be the game's memory by region: a name and its bytes each."
            )
        names = sorted(memory)
        layout = tuple((name, len(memory[name])) for name in names)
        if layout != self._layout:
            self._layout = layout
            self._camera = CameraMemory()
            self._said.clear()
            self._memory = None
            self._door_memory = [None] * len(self._door_memory)
        return b"".join(bytes(memory[name]) for name in names)

    def _learn_camera(self, was: bytes, now: bytes) -> None:
        """What this look says about where the game keeps its camera (T-1020): the move
        as the picture alone had it, against every byte's change. Not from a look the
        picture could not measure (a jolt), and never from what memory itself said:
        a look in which the tracker took the byte's word is one the picture could not
        tell, and says nothing for the byte or against it. (Counted against it, the
        byte would be dropped just where it is needed: beside a walker on bare ground
        the picture is wrong more often than right.)"""
        if self._tracker.scroll == (0, 0) and self._tracker.unexplained >= JOLT:
            return
        if self._tracker.scroll != self._tracker.sighted:
            return
        self._camera.note(was, now, self._tracker.sighted)
        for way, byte in enumerate(self._camera.found):
            if byte is None or (way, byte) in self._said:
                continue
            self._said.add((way, byte))
            where, agreed = self._where(byte), self._camera.agreed(way)
            assert where is not None and agreed is not None
            log.info(
                "The AI found where the game keeps count of its camera: %s[%d] moves as the "
                "screen slides %s (in %d of the %d looks it has compared). It goes by that "
                "where the screen cannot tell how far it slid.",
                where[0],
                where[1],
                "up and down" if way else "across",
                agreed[0],
                agreed[1],
            )

    def _cover_ground(self, lost: int, frame: Frame) -> None:
        """Count the new ground of this look (T-993).

        A jolt is a look in which the screen changed and no camera move explains it.
        A quarter of the screen or more is a cut to another place. Being put back
        after dying can change far less of a plain level: that is a jolt that comes
        after a look that could be measured, finds the player somewhere else on the
        screen than it was last seen (further than its own size), and has a life lost
        within a few looks of it. Either way it is taken to be at the door of the
        place it is in, so ground it walks again pays nothing. A life lost without all
        that (a hit that costs health, a crash that leaves it where it was) changes
        nothing.

        After a cut, which place it is in is settled at the first look that can be
        measured against the one before (:meth:`_arrive`, T-1038): a card or a fade
        between two places is cuts in a row, and none of them is anywhere.

        Every other jolt is a move that could not be measured, and nothing is counted
        for it. Where those are common the count would pay for moving slowly enough to
        be measured, so nothing is counted at all while :attr:`follows_camera` is
        False.

        Wherever the game is taken to have put it back (a jolt or the game's own count
        about a life lost, here; a cut after a life lost or a place undone by one,
        T-1038), the life it is on starts over (:meth:`_new_life`, T-1062).
        """
        moved, share = self._tracker.scroll, self._tracker.unexplained
        jolt = moved == (0, 0) and share >= JOLT
        cut = jolt and share >= CUT
        if self._doors[0] is None:
            self._doors[0] = frame  # where the go began is the door of its first place
            self._door_memory[0] = self._memory
        if jolt and not self._was_jolt and self._elsewhere():
            self._jolt_at = self._looks
        if self._elsewhere() and self._count_at_the_door():
            self._count_at = self._looks
        if lost:
            self._lost_at = self._life_at = self._looks
            came, self._came = self._came, None
            if came is not None and self._looks - came[0] <= BACK_LOOKS:
                # The place it was just taken to be in was the game putting it back.
                self._ground.go_to(came[1])
                self._new_life()
        respawn = (
            self._jolt_at is not None
            and self._lost_at is not None
            and abs(self._jolt_at - self._lost_at) <= BACK_LOOKS
        )
        by_count = (
            self._count_at is not None
            and self._lost_at is not None
            and abs(self._count_at - self._lost_at) <= BACK_LOOKS
        )
        if by_count and not respawn:
            if self._count_at == self._looks:
                moved = (0, 0)  # what the picture read as this look's slide was the put-back
            log.log(
                logging.DEBUG if self._count_said else logging.INFO,
                "A life was lost and the screen showed no jump, but the game's own count "
                "of its camera is back at what it was where this place began and the AI "
                "is somewhere else on the screen: the game put it back. Ground it walks "
                "again from there is not new.",
            )
            self._count_said = True
        if respawn or by_count:
            self._ground.back()
            self._new_life()
            self._jolt_at = self._lost_at = self._count_at = None
        elif cut:
            if not self._arriving:
                self._arriving = True
                self._leave()
            self._ground.back()
        elif jolt:
            self._measured.append(False)
        elif moved != (0, 0):
            self._measured.append(True)
        if self._arriving and not cut:
            self._arriving = False
            self._arrive(frame)
        self._was_jolt = jolt
        if self._box is None:
            new = self._ground.look(moved)
        else:
            x, y, w, h = self._box
            new = self._ground.look(moved, (x + w // 2, y + h // 2), max(w, h))
        if self.follows_camera:
            self._new_ground += new  # otherwise counted and not paid, now or later
            self._ground_again += self._ground.again
            self._life_ground += self._ground.fresh

    def _new_life(self) -> None:
        """The game put it back after a life lost (T-1062): what the life it is on has
        reached starts over. Ground it walks again pays nothing, as before; a try
        from here gets past something by getting where this life has not been."""
        self._ground.new_life()
        if self._quiet:
            return
        log.log(
            logging.DEBUG if self._life_said else logging.INFO,
            "A life was lost and the game put the AI back. Ground it walks again from "
            "there pays nothing, and a way past something on it is one that gets "
            "somewhere this life has not been.",
        )
        self._life_said = True

    def _count_at_the_door(self) -> bool:
        """The game's own count of its camera (T-1020) reads what it read at the door of
        the place it is in, while the ground has the camera more than a look's slide
        from that door (T-1049). With a life lost about then and the player seen
        somewhere else on the screen, that is the game putting it back where the
        screen cannot show it: on plain ground the start's screen and the screen the
        life went on look alike, and the picture reads the put-back as a slide.

        Every byte found must read the door's value, and one at least must have the
        camera far from the door its way. With no byte found, or no memory kept from
        the door, there is nothing to go by."""
        here = self._ground.place_number
        door = self._door_memory[here] if here < len(self._door_memory) else None
        now = self._memory
        if door is None or now is None:
            return False  # (a door's memory is laid out as now is: another layout voids it)
        far = False
        for way, byte in enumerate(self._camera.found):
            if byte is None:
                continue
            if now[byte] != door[byte]:
                return False
            far = far or abs(self._ground.place[way]) > LOOK_SHIFT
        return far

    def _leave(self) -> None:
        """The screen has jumped: the screen before it is where the place it is in was
        last left, and it is known again by that (T-1038)."""
        here = self._ground.place_number
        while len(self._lefts) <= here:
            self._lefts.append(None)
        self._lefts[here] = self._last_frame  # a cut is measured against a look before it

    def _arrive(self, frame: Frame) -> None:
        """Settle which place it is in after a cut, now that the screen can be measured
        again (T-1038). The ground has it at the door of the place it was in.

        With a life lost in the last ``RESPAWN_LOOKS`` looks, the game put it back:
        that place still. Otherwise the screen says: the view at the door of a place
        the go has been in, or the view such a place was last left by, is that place
        again, at its door; what it reached there stays reached, so going in and out
        of a door pays each side once. Anything else is somewhere new, whose ground
        is new from here, and this screen is kept as its door. Past ``MOST_PLACES``
        nothing more is taken for new: it stays at the door of the place it was in,
        as every cut did before.
        """
        if self._life_at is not None and self._looks - self._life_at <= RESPAWN_LOOKS:
            self._new_life()
            return
        here = self._ground.place_number
        for number in (here, *(n for n in range(self._ground.places) if n != here)):
            # (A slice, since a place may have neither screen: one never left, or one
            # the ground made for a moment kept in another go.)
            views = (*self._doors[number : number + 1], *self._lefts[number : number + 1])
            if any(view is not None and self._same(view, frame) for view in views):
                if number != here:
                    self._ground.go_to(number)
                    self._came = (self._looks, here)
                return
        if self._ground.places >= MOST_PLACES:
            return
        number = self._ground.new_place()
        while len(self._doors) <= number:
            self._doors.append(None)
        self._doors[number] = frame
        while len(self._door_memory) <= number:
            self._door_memory.append(None)
        self._door_memory[number] = self._memory
        self._came = (self._looks, here)
        if not self._quiet:
            log.info(
                "The screen changed altogether with no life lost, and it shows nowhere "
                "this go has been: the AI takes it for a new place (number %d of this "
                "go). Ground there is new from where it came in.",
                number + 1,
            )

    @staticmethod
    def _same(view: Frame, frame: Frame) -> bool:
        """The two screens show one spot; screens of another size never do."""
        if (view.width, view.height, view.channels) != (
            frame.width,
            frame.height,
            frame.channels,
        ):
            return False
        return same_view(view, frame)

    def _elsewhere(self) -> bool:
        """It is seen further than its own size from where it was last seen."""
        if self._box is None or self._prior_box is None:
            return False
        (x, y, w, h), (px, py, _, _) = self._box, self._prior_box
        return max(abs(x - px), abs(y - py)) > max(w, h)

    def told(self, *, lost: int = 0) -> None:
        """Lives lost that no look will come for (the go ended): counted and put down to
        a fall or to the touch that was waiting, with no new screen to go by (T-988)."""
        if not lost:
            return
        fell = self._a_fall(lost)
        if not fell:
            self._learner.life_lost()
        self._say_lost(fell)

    def _say_lost(self, fell: bool) -> None:
        """One line in the log for a life lost: what it was put down to (T-1051). It is
        how a log shows whether the AI saw what cost the life."""
        if self._quiet:
            return
        blame = None if fell else self._learner.last_blame
        if fell:
            log.info(
                "A life was lost falling off the bottom of the screen: nothing it touched "
                "is blamed."
            )
        elif blame is None:
            log.info(
                "A life was lost with nothing seen coming to touch the AI or close to it in the %d "
                "looks before: nothing is blamed.",
                self._soon,
            )
        elif blame.seen:
            also = ", ".join(
                f"{kind} {way.value} ({_looks(ago)} before)" for kind, way, ago in blame.also
            )
            log.info(
                "A life was lost. Put down to %s, touched %s %s before.%s",
                blame.kind,
                blame.way.value,
                _looks(blame.ago),
                f" Also touched in that time: {also}." if also else "",
            )
        else:
            log.info(
                "A life was lost with no touch seen in the %d looks before. Put down to %s, "
                "the closest thing in that time: %d pixels off, met %s, %s before.",
                self._soon,
                blame.kind,
                blame.gap,
                blame.way.value,
                _looks(blame.ago),
            )

    def _falling(self) -> bool:
        """At its last sighting it was coming down with nothing under it (and now it is
        gone). Coming down *through* the floor is no fall: many games throw a player
        that was hit off the bottom of the screen, and then the hit is the cause."""
        if self._before is None or self._last_box is None:
            return False
        return self._last_box[1] > self._before[1] and self._nothing_under

    def _a_fall(self, lost: int) -> bool:
        """Count ``lost`` lives, and say whether they went by a fall: within the last
        ``soon`` looks it went out of sight falling, and has not been seen since. A
        fall lets the touches still waiting go unblamed."""
        self._lives_lost += lost
        fell = self._fell_at is not None and self._looks - self._fell_at <= self._soon
        self._fell_at = None
        if fell:
            self._lives_after_fall += lost
            self._learner.let_go()
            return True
        if self._learner.waiting:
            self._lives_after_touch += lost
        elif self._learner.close:
            self._lives_after_closest += lost
        return False

    def _find_me(self, tracks: tuple[Track, ...]) -> int | None:
        by_id = {t.id: t for t in tracks}
        if self._me is not None and self._me in by_id:
            return self._me
        seen = [t for t in tracks if t.missing == 0]
        if self._my_kind is not None:
            mine = [t for t in seen if t.kind == self._my_kind]
            if mine:
                return min(mine, key=lambda t: self._distance(t)).id
        if self._last_me is not None and seen:
            # Lost (cut out of the ground, half behind something): the nearest thing to
            # where it was last seen, if near enough, is it again (T-977).
            near = min(seen, key=lambda t: self._distance(t))
            if self._distance(near) <= 2 * FIRST_LOOK_REACH:
                return near.id
        if self._looks_this_go == 0 and seen:
            # The go starts where the player was found: the nearest thing there is it.
            px, py = self._player.start
            near = min(seen, key=lambda t: abs(t.centre[0] - px) + abs(t.centre[1] - py))
            if abs(near.centre[0] - px) + abs(near.centre[1] - py) <= FIRST_LOOK_REACH:
                return near.id
        return None

    def _distance(self, t: Track) -> int:
        if self._last_me is None:
            return 0
        return abs(t.centre[0] - self._last_me[0]) + abs(t.centre[1] - self._last_me[1])

    def describe(self) -> str:
        """What the AI's look at the screen has come to, for the log every ten goes (T-977)."""
        if self._looks == 0:
            return "The AI has not looked at the screen yet."
        share = round(100 * self._seen_me / self._looks)
        kinds = len(self._tracker.catalogue.kinds())
        roles = self.roles()
        hurts = sum(1 for r in roles if r.tag in (SpriteTag.ENEMY, SpriteTag.HAZARD))
        items = sum(1 for r in roles if r.tag is SpriteTag.ITEM)
        fell = (
            f" and {self._lives_after_fall} after falling off the bottom of the screen"
            if self._lives_after_fall
            else ""
        )
        closest = (
            f", {self._lives_after_closest} with no touch seen and put down to the closest thing"
            if self._lives_after_closest
            else ""
        )
        lost = (
            ""
            if self.follows_camera
            else (
                f" It cannot follow the camera here ({len(self._measured) - sum(self._measured)} "
                f"of the last {len(self._measured)} moves could not be measured), so new "
                "ground is not counted."
            )
        )
        return (
            f"On the screen so far: {self._looks} looks, itself followed in {share}% of them; "
            f"{kinds} kinds of thing; {self._lives_lost} lives lost, "
            f"{self._lives_after_touch} of them soon after touching something{closest}{fell}; "
            f"{hurts} kinds found to hurt, {items} to pick up.{lost}"
        )

    def roles(self) -> tuple[Role, ...]:
        return self._learner.roles()

    def parts(self) -> tuple[tuple[str, int], ...]:
        """What the brain reads off the last look. First what is around the player
        (T-989): the floor either side, the way at its own height, what is under it.
        Then (T-978) how far the nearest moving thing and the nearest thing found to
        hurt are from it, across and up or down, in a few coarse answers (:func:`side`).
        Nothing when the player was not seen."""
        if self._box is None:
            return ()
        tracks = {t.id: t for t in self._tracker.tracks()}
        hurts = {r.kind for r in self.roles() if r.tag in (SpriteTag.ENEMY, SpriteTag.HAZARD)}
        x, y, w, h = self._box
        mx, my = x + w // 2, y + h // 2
        mine = (
            {self._me}
            if self._sign is None
            else {t.id for t in tracks.values() if within(t, self._box)}
        ) | {i for i in tracks if self._shots.shots(i)}  # its shots are its own (T-1198)
        out: list[tuple[str, int]] = list(self._around.parts()) if self._around else []

        def nearest(things: list[Track]) -> Track | None:
            return min(
                things,
                key=lambda t: abs(t.centre[0] - mx) + abs(t.centre[1] - my),
                default=None,
            )

        others = [t for t in tracks.values() if t.id not in mine and t.missing == 0]
        for name, pick in (
            ("mover", nearest([t for t in others if t.moves])),
            ("hurts", nearest([t for t in others if t.kind in hurts])),
        ):
            if pick is None or abs(pick.centre[0] - mx) > PART_REACH:
                continue
            out.append((f"screen:{name} dx", side(pick.centre[0] - mx)))
            out.append((f"screen:{name} dy", side(pick.centre[1] - my, near=None)))
        if self._lines.shooting:
            out.extend(self._firing(others, hurts | self.costly(), mx, my))
        return tuple(out)

    @property
    def screen_width(self) -> int | None:
        """How wide the last screen looked at was (T-1246); None before the first look."""
        shown = self._shown[0]
        return None if shown is None else shown.width

    def things(self) -> tuple[Thing, ...]:
        """What is in sight at the last look beside the player, for the exact view of it
        (T-1243): each thing's track and box, the player's own shots marked."""
        tracks = self._tracker.tracks()
        mine = {self._me}
        if self._sign is not None and self._box is not None:
            mine = {t.id for t in tracks if within(t, self._box)}
        return tuple(
            Thing(t.id, t.x, t.y, t.width, t.height, bool(self._shots.shots(t.id)))
            for t in tracks
            if t.missing == 0 and t.id not in mine
        )

    def _firing(
        self, others: list[Track], targets: set[str], mx: int, my: int
    ) -> list[tuple[str, int]]:
        """The two firing seats (T-1197): which firing line the target lies on, 1 to 8
        (0 for none), and whether the last shot went along it (2), another way (1), or
        is not known (0).

        The target is the nearest thing on a line that is moving now, and is no speck
        (:data:`AIM_LEAST`), whatever its kind (T-1242). Only where there is none is it
        the nearest of a kind in ``targets``, the kinds found to hurt and every kind
        that ever cost a life (T-1210): that takes in a gun that stands still, but also
        a door somebody died in front of."""
        moving = [t for t in others if min(t.width, t.height) >= AIM_LEAST and _moving(t)]
        line = self._nearest_line(moving, mx, my)
        if line is None:
            line = self._nearest_line([t for t in others if t.kind in targets], mx, my)
        if line is None:
            return [("screen:line", 0), ("screen:aim", 0)]
        aim = self._lines.aim(self._step)
        return [("screen:line", line + 1), ("screen:aim", 0 if aim is None else 1 + (aim == line))]

    def _nearest_line(self, things: list[Track], mx: int, my: int) -> int | None:
        """The firing line that the nearest of ``things`` lies on, of those that lie on
        one, seen from (``mx``, ``my``)."""
        counted = sorted(self._lines.lines)
        best: tuple[int, float, int] | None = None  # how near, how far off the line, which
        for t in things:
            dx, dy = t.centre[0] - mx, t.centre[1] - my
            if abs(dx) > PART_REACH:
                continue
            for d in counted:
                a = math.radians(45 * d)
                ux, uy = math.cos(a), -math.sin(a)  # the screen's y points down
                along = dx * ux + dy * uy
                off = abs(dx * uy - dy * ux)
                if along <= 0 or off > LEVEL:
                    continue
                key = (abs(dx) + abs(dy), off, d)
                if best is None or key < best:
                    best = key
        return None if best is None else best[2]

    def costly(self) -> frozenset[str]:
        """The kinds a life was ever put down to, however often each was then met
        safely (T-1052, T-1210)."""
        return frozenset(kind for kind, ev in self._learner.evidence.items() if ev.hurt)

    def threats(self) -> tuple[tuple[int, str], ...]:
        """The things in sight of a kind a life was ever put down to (T-1052), within
        ``PART_REACH`` across of the player and not the player's own: each one's
        track and kind, the nearest first. Every such kind, not only those now found
        to hurt: one passed safely often enough reads as harmless again, and looking
        ahead for it costs a play off the record and no more. Nothing where the
        player was not seen at the last look."""
        if self._box is None:
            return ()
        cost = self.costly()
        tracks = self._tracker.tracks()
        x, y, w, h = self._box
        mx, my = x + w // 2, y + h // 2
        mine = {self._me} if self._sign is None else {t.id for t in tracks if within(t, self._box)}
        mine |= {t.id for t in tracks if self._shots.shots(t.id)}  # its shots (T-1198)
        near = [
            t
            for t in tracks
            if t.id not in mine
            and t.missing == 0
            and t.kind in cost
            and abs(t.centre[0] - mx) <= PART_REACH
        ]
        near.sort(key=lambda t: (abs(t.centre[0] - mx) + abs(t.centre[1] - my), t.id))
        return tuple((t.id, t.kind) for t in near if t.kind is not None)

    def movers(self) -> tuple[int, ...]:
        """The things in sight that move in the level (T-1086), within ``PART_REACH``
        across of the player and not the player's own: their tracks, the nearest
        first. A walker pacing where the AI would land is one; a gap, a wall or a
        coin is not, and nor is a thing cut by the screen's edge, whose seen place
        shifts as more or less of it shows. Nothing where the player was not seen at
        the last look."""
        shown = self._shown[0] if self._shown is not None else None
        if self._box is None or shown is None:
            return ()
        width = shown.width
        tracks = self._tracker.tracks()
        x, y, w, h = self._box
        mx, my = x + w // 2, y + h // 2
        mine = {self._me} if self._sign is None else {t.id for t in tracks if within(t, self._box)}
        mine |= {t.id for t in tracks if self._shots.shots(t.id)}  # its shots (T-1198)
        near = [
            t
            for t in tracks
            if t.id not in mine
            and t.missing == 0
            and not t.glass
            and t.x > 0
            and t.x + t.width < width
            and _moving(t)
            and abs(t.centre[0] - mx) <= PART_REACH
        ]
        near.sort(key=lambda t: (abs(t.centre[0] - mx) + abs(t.centre[1] - my), t.id))
        return tuple(t.id for t in near)

    def news(self) -> tuple[Role, ...]:
        """Roles that are new or changed since the last call (for the log)."""
        out: list[Role] = []
        for r in self.roles():
            now = (r.tag.value, r.confidence.name)
            if self._told.get(r.kind) != now:
                self._told[r.kind] = now
                out.append(r)
        return tuple(out)


def _looks(count: int) -> str:
    return "1 look" if count == 1 else f"{count} looks"


__all__ = ["DEFAULT_LOOK_EVERY", "SOON_LOOKS", "Mark", "ScreenWatch", "side"]
