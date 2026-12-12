"""Following the things on the screen from one frame to the next (T-972).

Two questions per frame pair, both answered without help:

* **How far did the screen scroll?** A platformer's camera follows the
  player, so the whole level slides past. :func:`estimate_scroll` tries each
  small shift and keeps the one under which the most of the new frame equals
  the old one (the smallest shift wins a tie, so a plain sky reads as no
  scroll).
* **What moved in the level?** With the scroll taken away, the pixels that
  still differ belong to things moving by themselves or being moved: the
  player, enemies, a coin popping up. This also cuts a walker out of the
  ground it stands on, which a single still screen cannot (T-971's limit).

An :class:`ObjectTracker` gives each thing a :class:`Track` that lasts while
it stays on screen: where it is, its kind when the catalogue knows it, and
its velocity *in the level* (screen movement plus scroll), so a coin that
slides past as the camera moves reads as standing still and a walker reads
as walking.

Since T-992 the tracker's camera is measured at the pace the AI looks, and
only by what can tell: see :meth:`ObjectTracker.update`.

Since T-1061 the camera's move is also read under a strip that stands still. A solid
status bar over thin scenery (a road, a starfield) outvotes it: every row of scenery
that comes out from under the bar differs from the bar, and that is more pixels than
the few marks on the road that moved. So where the whole screen says "no move" though
much changed, the tracker looks for a part that moved inside strips that stood still:
see :meth:`ObjectTracker.update`.

Since T-1016 a thing cut out of the scenery by its motion is filled out by its
colours to the whole thing (what differs between two screens is only the edge
a flat-coloured thing leads with), taken only if it stood elsewhere a look
ago, and its kind is known by those colours from then on: every thing of the
kind is seen at every look, moving or not. ``ObjectTracker(whole=False)`` is
the tracker without that.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError, Frame
from retro_ai_lab.observation.objects import (
    DEFAULT_MAX_SIZE,
    DEFAULT_MIN_PIXELS,
    PALETTE_SHARE,
    ObjectCatalogue,
    ScreenObject,
    _dilate,
    _label,
)
from retro_ai_lab.observation.screen import differs, to_array

DEFAULT_MAX_SHIFT = 8  # pixels a frame the camera may move either way
# Every shift is tried while that costs no more than 8 pixels of reach either way on a
# 256 by 240 screen did; past that, coarse then fine (T-992).
EXHAUSTIVE = 17 * 17 * 256 * 240
COARSE = 4  # the coarse search looks at every fourth pixel and tries every fourth shift
KEEP = 3  # coarse answers looked at closely
CODES = 254  # colours a byte numbers, with two numbers left for no say (T-1077)
SMALL = 8192  # pixels of a screen at most whose shifts are counted all in one pass (T-1077)
FEW_OUT = 0.125  # share of the screen after left out at most for votes from a table (T-1079)
HASHED = 12  # bits of the table a colour is numbered by, through a hash of it (T-1079)
_HASH = np.uint32(2654435761)  # Knuth's multiplier: packed colours spread over the slots
GLASS_AFTER = 2  # camera moves a row stood still through before it counts as glass
GLASS_MOST = 4  # ... and the most that are counted, so a row can be unlearnt again
SCREEN_SHARE = 4  # the camera's reach is at most a quarter of the screen either way
EXPLAINS = 0.5  # a move must leave at most this share of what differed still differing
# A move brings one thing in as it takes another away: of the pixels a move under a still
# strip explains, those of the second most common colour are at least this share (T-1061).
CAME_AND_WENT = 0.1
FEW = 1024  # changed pixels at most that every shift is tried on (T-1061)
# A move the caller expects is taken where it leaves at most this share of the pixels
# with a say differing more than the picture's own answer does (T-1020): a thing or
# two that moved by themselves, not scenery that tells.
SLACK = 0.01
MOST_MOVERS = 16  # kinds known by their colours at most: each costs a pass over the screen
FITS_MOST = 4_000_000  # pixels compared at most to see whether a patch stood elsewhere (T-1016)
DEFAULT_MAX_JUMP = 24  # farthest a thing may be from where it was expected to be
DEFAULT_MAX_MISSING = 5  # frames a track survives without being seen
HISTORY = 30  # positions kept per track


def _packed(frame: Frame) -> NDArray[np.int32]:
    """One int per pixel (the channels packed), so comparing pixels is one comparison.

    The first channel is widened and the others shifted into it in place (T-1080):
    the same numbers as widening every channel first, a third less time."""
    arr = to_array(frame)
    out = arr[..., 0].astype(np.int32)
    for ch in range(1, frame.channels):
        out <<= 8
        out |= arr[..., ch]
    return out


def _check_pair(before: Frame, after: Frame) -> None:
    if (before.width, before.height, before.channels) != (
        after.width,
        after.height,
        after.channels,
    ):
        raise ConfigurationError("Both frames must have the same size and channels.")


_Pixels = TypeVar("_Pixels", NDArray[np.int32], NDArray[np.bool_])


def _overlap(a: _Pixels, b: _Pixels, dx: int, dy: int) -> tuple[_Pixels, _Pixels]:
    """The parts of ``a`` (after) and ``b`` (before) showing one spot: a[y,x] ~ b[y+dy,x+dx]."""
    h, w = a.shape
    ay0, ay1 = max(0, -dy), min(h, h - dy)
    ax0, ax1 = max(0, -dx), min(w, w - dx)
    return a[ay0:ay1, ax0:ax1], b[ay0 + dy : ay1 + dy, ax0 + dx : ax1 + dx]


def _mismatch(
    a: NDArray[np.int32],
    b: NDArray[np.int32],
    va: NDArray[np.bool_] | None,
    vb: NDArray[np.bool_] | None,
    dx: int,
    dy: int,
) -> float | None:
    """The share of pixels that differ with ``a`` laid over ``b`` moved by the shift,
    among those both masks let vote; None when none do."""
    aa, bb = _overlap(a, b, dx, dy)
    if aa.size == 0:
        return None
    differ = aa != bb
    if va is None and vb is None:
        return float(np.count_nonzero(differ)) / aa.size
    ok = np.ones(aa.shape, np.bool_)
    if va is not None:
        ok &= _overlap(va, va, dx, dy)[0]
    if vb is not None:
        ok &= _overlap(vb, vb, dx, dy)[1]
    votes = int(np.count_nonzero(ok))
    if votes == 0:
        return None
    return float(np.count_nonzero(differ & ok)) / votes


def _one_colour(packed: NDArray[np.int32], say: NDArray[np.bool_]) -> bool:
    """Do the pixels of a packed screen with a say hold one colour only (T-1151)?"""
    colours = packed[say]
    return bool(colours.size) and bool(np.all(colours == colours[0]))


# The numbers a pixel with no say has, after and before, in bytes and in packed colours
# (a packed colour is never below nought); the rim round the screen before has the latter.
_OUT_A = {True: CODES, False: -1}
_OUT_B = {True: CODES + 1, False: -2}


def _slots(packed: NDArray[np.int32]) -> NDArray[np.uint32]:
    """Each packed colour's slot in a table of ``2 ** HASHED`` (a multiplicative hash)."""
    as_unsigned = packed.view(np.uint32) if packed.dtype == np.int32 else packed.astype(np.uint32)
    slots: NDArray[np.uint32] = (as_unsigned * _HASH) >> np.uint32(32 - HASHED)
    return slots


def _hashed(
    colours: NDArray[np.int32], a: NDArray[np.int32], b: NDArray[np.int32]
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]] | None:
    """Each pixel's colour as its place among ``colours`` (sorted), looked up in a small
    table by a hash of the colour (T-1079), which costs less than a sorted search; None
    where two of the colours share a slot or a pixel has a colour not among them."""
    slots = _slots(colours)
    if len(np.unique(slots)) != len(colours):
        return None
    table = np.zeros(1 << HASHED, np.uint8)
    table[slots] = np.arange(len(colours), dtype=np.uint8)
    ca, cb = table[_slots(a)], table[_slots(b)]
    if not (np.array_equal(colours[ca], a) and np.array_equal(colours[cb], b)):
        return None
    return ca, cb


def _marked(
    a: NDArray[np.int32],
    b: NDArray[np.int32],
    va: NDArray[np.bool_] | None,
    vb: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.integer[Any]], NDArray[np.integer[Any]]]:
    """The two screens as :class:`_Shifts` compares them (T-1077): each colour a small
    number, the same on both, so a comparison reads a byte, not four (the packed
    colours where there are more than a byte can number); and a pixel with no say
    a number of its own on each screen, so it differs from whatever it is laid over
    and needs no mask of its own in the comparison."""
    colours = np.unique(
        np.concatenate((a[::COARSE, ::COARSE].ravel(), b[::COARSE, ::COARSE].ravel()))
    )
    codes: tuple[NDArray[np.integer[Any]], NDArray[np.integer[Any]]] | None = None
    if len(colours) <= CODES:
        codes = _hashed(colours, a, b)
    if codes is None and len(colours) <= CODES:
        ia, ib = np.searchsorted(colours, a), np.searchsorted(colours, b)
        last = len(colours) - 1
        if np.array_equal(colours[np.minimum(ia, last)], a) and np.array_equal(
            colours[np.minimum(ib, last)], b
        ):
            codes = ia.astype(np.uint8), ib.astype(np.uint8)
    if codes is None:
        colours = np.union1d(np.unique(a), np.unique(b))  # a colour the look-over missed
        if len(colours) <= CODES:
            codes = (
                np.searchsorted(colours, a).astype(np.uint8),
                np.searchsorted(colours, b).astype(np.uint8),
            )
    ca: NDArray[np.integer[Any]]
    cb: NDArray[np.integer[Any]]
    if codes is None:
        out_a, out_b = _OUT_A[False], _OUT_B[False]
        ca, cb = a, b
    else:
        out_a, out_b = _OUT_A[True], _OUT_B[True]
        ca, cb = codes
    ma = ca if va is None else np.where(va, ca, ca.dtype.type(out_a))
    mb = cb if vb is None else np.where(vb, cb, cb.dtype.type(out_b))
    return ma, mb


_Key = tuple[float, int, int, int]


class _Shifts:
    """The screens of :func:`_marked`, laid over each other at shifts within reach
    (T-1077). The screen before is set in a rim with no say, so each shift is a window
    of it, and a block of shifts is counted in one pass. A pixel whose partner is off
    the screen is laid over the rim, so it differs and has no vote, as if it were left
    out: the counts are those of each shift by itself."""

    def __init__(
        self,
        a: NDArray[np.integer[Any]],
        b: NDArray[np.integer[Any]],
        va: NDArray[np.bool_] | None,
        vb: NDArray[np.bool_] | None,
        kx: int,
        ky: int,
    ) -> None:
        height, width = a.shape
        before = np.full(
            (height + 2 * ky, width + 2 * kx), _OUT_B[bool(b.dtype == np.uint8)], b.dtype
        )
        before[ky : ky + height, kx : kx + width] = b
        says = np.zeros(before.shape, np.bool_)
        says[ky : ky + height, kx : kx + width] = True if vb is None else vb
        # Contiguous, as the coarse look's every fourth pixel is not: compared faster.
        a = np.ascontiguousarray(a)
        va = None if va is None else np.ascontiguousarray(va)
        self._a, self._va, self._kx, self._ky = a, va, kx, ky
        self._before = sliding_window_view(before, (height, width))
        self._says = sliding_window_view(says, (height, width))
        # The votes at a shift (T-1079): the screen's pixels, less those the screen
        # after leaves out, less those the screen before leaves out in the shift's
        # window (a summed-area table of the rimmed screen), plus those both leave
        # out (the few the screen after leaves out, looked up in the window).
        self._table: NDArray[np.int32] | None = None
        self._out_after: NDArray[np.intp] = np.zeros(0, np.intp)
        self._silent: NDArray[np.bool_] = np.zeros(0, np.bool_)
        if va is None or a.size - int(np.count_nonzero(va)) <= FEW_OUT * a.size:
            silent = ~says
            rimmed = width + 2 * kx
            table = np.zeros((height + 2 * ky + 1, rimmed + 1), np.int32)
            table[1:, 1:] = silent.cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
            self._table, self._silent = table, silent.ravel()
            if va is not None:
                ys, xs = np.nonzero(~va)
                self._out_after = ys * rimmed + xs

    def votes(self, dx: int, dy: int) -> int:
        """The pixels both screens let vote at the shift."""
        top, left = dy + self._ky, dx + self._kx
        if self._table is None:
            says = self._says[top, left]
            return int(np.count_nonzero(says if self._va is None else says & self._va))
        t, (height, width) = self._table, self._a.shape
        bottom, right = top + height, left + width
        before_out = int(t[bottom, right] - t[top, right] - t[bottom, left] + t[top, left])
        both_out = int(
            np.count_nonzero(
                self._silent.take(self._out_after + (top * (width + 2 * self._kx) + left))
            )
        )
        return self._a.size - len(self._out_after) - before_out + both_out

    def _votes_of(self, xs: range, ys: range) -> NDArray[np.intp] | None:
        """:meth:`votes` of every shift of a block at once, from the table."""
        if self._table is None:
            return None
        t, (height, width) = self._table, self._a.shape
        tops = np.arange(ys.start, ys.stop) + self._ky
        lefts = np.arange(xs.start, xs.stop) + self._kx
        before_out = (
            t[np.ix_(tops + height, lefts + width)]
            - t[np.ix_(tops, lefts + width)]
            - t[np.ix_(tops + height, lefts)]
            + t[np.ix_(tops, lefts)]
        )
        votes: NDArray[np.intp] = self._a.size - len(self._out_after) - before_out.astype(np.intp)
        if len(self._out_after):
            corners = tops[:, None] * (width + 2 * self._kx) + lefts[None, :]
            looked = self._silent[self._out_after[None, None, :] + corners[..., None]]
            votes += np.count_nonzero(looked, axis=2)
        return votes

    def key(self, dx: int, dy: int) -> _Key | None:
        """The rank key of one shift; None where no pixel votes at it."""
        n = self.votes(dx, dy)
        if not n:
            return None
        d = int(np.count_nonzero(self._before[dy + self._ky, dx + self._kx] != self._a))
        return (round((d - (self._a.size - n)) / n, 6), abs(dx) + abs(dy), dy, dx)

    def keys(self, xs: range, ys: range) -> list[_Key]:
        """The rank keys of the shifts (dx in ``xs``, dy in ``ys``) that any pixel votes
        at: the share that differ of those that vote, then the smallest move."""
        a, size = self._a, self._a.size
        keys: list[_Key] = []
        if size > SMALL:  # a pass a shift: an array the size of the screen at a time
            for dy in ys:
                for dx in xs:
                    key = self.key(dx, dy)
                    if key is not None:
                        keys.append(key)
            return keys
        across = slice(xs.start + self._kx, xs.stop + self._kx)
        down = slice(ys.start + self._ky, ys.stop + self._ky)
        differ = np.count_nonzero(self._before[down, across] != a, axis=(2, 3))
        votes = self._votes_of(xs, ys) if self._table is not None else None
        if votes is None:
            says = self._says[down, across]
            votes = np.count_nonzero(says if self._va is None else says & self._va, axis=(2, 3))
        for j, (in_row, voted) in enumerate(zip(differ.tolist(), votes.tolist(), strict=True)):
            dy = ys.start + j
            for i, (d, n) in enumerate(zip(in_row, voted, strict=True)):
                if n:
                    dx = xs.start + i
                    keys.append((round((d - (size - n)) / n, 6), abs(dx) + abs(dy), dy, dx))
        return keys


def _search(
    a: NDArray[np.int32],
    b: NDArray[np.int32],
    va: NDArray[np.bool_] | None,
    vb: NDArray[np.bool_] | None,
    max_dx: int,
    max_dy: int,
) -> tuple[int, int]:
    """:func:`estimate_scroll` on packed screens and masks of the pixels that vote.

    The shifts are ranked best first, by least mismatch, then the smallest move."""
    ma, mb = _marked(a, b, va, vb)
    whole = _Shifts(ma, mb, va, vb, max_dx, max_dy)
    across, down = range(-max_dx, max_dx + 1), range(-max_dy, max_dy + 1)
    if len(across) * len(down) * a.size <= EXHAUSTIVE:
        ranked = sorted(whole.keys(across, down))
    else:
        # Every fourth pixel, every fourth shift, over the whole reach; then every
        # shift round the best few. A reach of 32 costs less than 8 does in full.
        c = COARSE
        kx, ky = -(-max_dx // c), -(-max_dy // c)
        coarse = _Shifts(
            ma[::c, ::c],
            mb[::c, ::c],
            None if va is None else va[::c, ::c],
            None if vb is None else vb[::c, ::c],
            kx,
            ky,
        )
        best = sorted(coarse.keys(range(-kx, kx + 1), range(-ky, ky + 1)))[:KEEP]
        shifts = {(0, 0)}  # and round the best few, each shift once (T-1079)
        for _, _, y, x in best:
            for dy in range(max(-max_dy, c * y - c + 1), min(max_dy + 1, c * y + c)):
                for dx in range(max(-max_dx, c * x - c + 1), min(max_dx + 1, c * x + c)):
                    shifts.add((dx, dy))
        ranked = sorted(k for k in (whole.key(dx, dy) for dx, dy in shifts) if k is not None)
    if not ranked:
        return (0, 0)
    return ranked[0][3], ranked[0][2]


def _search_each(
    a: NDArray[np.int32],
    b: NDArray[np.int32],
    votes: NDArray[np.bool_],
    vb: NDArray[np.bool_],
    max_dx: int,
    max_dy: int,
) -> tuple[int, int]:
    """The shift that leaves least of the pixels in ``votes`` differing, with every
    shift within reach tried on them (T-1061): they are few (what changed between two
    looks), so each can be tried, and a coarse look at every fourth of them would miss
    the thin things a move across little scenery is told by. Of more than ``FEW``, that
    many vote, picked without a pattern (every other one would be one side of each thin
    thing, and a pixel more or less would fit as well). Ranked as :func:`_search` ranks;
    (0, 0) where none votes."""
    ys, xs = np.nonzero(votes)
    if len(ys) == 0:
        return (0, 0)
    if len(ys) > FEW:
        some = np.sort(np.random.default_rng(len(ys)).choice(len(ys), FEW, replace=False))
        ys, xs = ys[some], xs[some]
    colours = a[ys, xs]
    height, width = a.shape
    # The screen before with a rim no pixel votes from, so a partner off the screen (or
    # left out of the vote) is simply not counted. A colour is never below nought.
    rimmed = np.full((height + 2 * max_dy, width + 2 * max_dx), -1, np.int32)
    rimmed[max_dy : max_dy + height, max_dx : max_dx + width] = np.where(vb, b, -1)
    across = np.arange(-max_dx, max_dx + 1)
    columns = xs[None, :] + max_dx + across[:, None]
    keys: list[_Key] = []
    for dy in range(-max_dy, max_dy + 1):
        partners = rimmed[ys + max_dy + dy, columns]
        counted = partners >= 0
        voters = np.count_nonzero(counted, axis=1)
        wrong = np.count_nonzero((partners != colours) & counted, axis=1)
        for dx, n, bad in zip(across.tolist(), voters.tolist(), wrong.tolist(), strict=True):
            if n:
                keys.append((round(bad / n, 6), abs(dx) + abs(dy), dy, dx))
    if not keys:
        return (0, 0)
    best = min(keys)
    return best[3], best[2]


def _between(edge: NDArray[np.bool_], weight: NDArray[np.int64]) -> tuple[int, int] | None:
    """Of the stretches between two edges (or an edge and the end), the one that holds
    most ``weight``: where it begins, and where it ends. None when none holds any
    (T-1061)."""
    marks = [-1, *np.flatnonzero(edge).tolist(), len(edge)]
    best: tuple[int, int, int] | None = None
    for before, after in itertools.pairwise(marks):
        held = int(weight[before + 1 : after].sum())
        if held > 0 and (best is None or held > best[0]):
            best = (held, before + 1, after)
    return None if best is None else (best[1], best[2])


def _votes(mask: object, frame: Frame, what: str) -> NDArray[np.bool_] | None:
    """A leave-out mask turned into the pixels that vote; None when nothing is left out."""
    if mask is None:
        return None
    if (
        not isinstance(mask, np.ndarray)
        or mask.dtype != np.bool_
        or mask.shape != (frame.height, frame.width)
    ):
        raise ConfigurationError(f"{what} must be a mask of true and false, one for each pixel.")
    return ~mask


def estimate_scroll(
    before: Frame,
    after: Frame,
    *,
    max_dx: int = DEFAULT_MAX_SHIFT,
    max_dy: int = DEFAULT_MAX_SHIFT,
    leave_out_before: NDArray[np.bool_] | None = None,
    leave_out_after: NDArray[np.bool_] | None = None,
) -> tuple[int, int]:
    """How far the camera moved: ``(dx, dy)`` with ``after[y, x] == before[y+dy, x+dx]``.

    Positive ``dx`` is the camera moving right (the level sliding left). Pixels true
    in a ``leave_out`` mask (one for each screen, height by width) have no say: what
    is known not to move with the scenery, such as the player the camera holds still
    (T-992). Every shift is tried while that is cheap (``EXHAUSTIVE``: a small reach, or
    a small screen); past that the search is coarse, then fine round the best few, and
    can miss what only features thinner than ``COARSE`` pixels tell.
    """
    _check_pair(before, after)
    if not isinstance(max_dx, int) or not isinstance(max_dy, int) or max_dx < 0 or max_dy < 0:
        raise ConfigurationError("The largest shift must be a whole number, 0 or more.")
    max_dx = min(max_dx, before.width - 1)
    max_dy = min(max_dy, before.height - 1)
    vb = _votes(leave_out_before, before, "leave_out_before")
    va = _votes(leave_out_after, after, "leave_out_after")
    return _search(_packed(after), _packed(before), va, vb, max_dx, max_dy)


def moving_mask(before: Frame, after: Frame, scroll: tuple[int, int]) -> NDArray[np.bool_]:
    """Pixels of ``after`` that differ from ``before`` once the scroll is taken away.

    The strip the scroll brought into view has nothing to compare with and is
    left out.
    """
    _check_pair(before, after)
    return _moving(_packed(after), _packed(before), scroll)


def _moving(
    a: NDArray[np.int32], b: NDArray[np.int32], scroll: tuple[int, int]
) -> NDArray[np.bool_]:
    """:func:`moving_mask` on packed screens (T-1080: the camera watch has them)."""
    dx, dy = scroll
    out = np.zeros(a.shape, bool)
    h, w = a.shape
    if abs(dx) >= w or abs(dy) >= h:
        return out
    aa, bb = _overlap(a, b, dx, dy)
    ay0, ax0 = max(0, -dy), max(0, -dx)
    out[ay0 : ay0 + aa.shape[0], ax0 : ax0 + aa.shape[1]] = aa != bb
    return out


@dataclass(slots=True)
class Track:
    """One thing followed over frames."""

    id: int
    kind: str | None
    x: int
    y: int
    width: int
    height: int
    first_frame: int
    last_frame: int
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels a frame in the level
    missing: int = 0  # frames since last seen
    seen: int = 1
    history: list[tuple[int, int, int]] = field(default_factory=list)  # (frame, level x, level y)
    merged: bool = False  # this frame it was part of a patch with another thing (touching)
    glass: bool = False  # drawn on the glass (a life counter): it stays put on the screen
    cut_out: bool = False  # last seen cut out of the scenery by its motion (T-977)
    # The colours (packed) it was filled out by when it was cut out of the scenery
    # (T-1016): by these it is seen whole, and seen while it stands still.
    colours: tuple[int, ...] = ()

    @property
    def centre(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def moves(self) -> bool:
        """It has moved in the level (not just slid past with the camera)."""
        if len(self.history) < 2:
            return False
        xs = [h[1] for h in self.history]
        ys = [h[2] for h in self.history]
        return max(xs) - min(xs) > 1 or max(ys) - min(ys) > 1


def _inside(t: Track, o: ScreenObject, sx: int, sy: int, slack: int = 3) -> bool:
    """Where ``t`` should be now (moved, slid by the scroll) lies within the patch ``o``."""
    x = t.x + t.velocity[0] - sx
    y = t.y + t.velocity[1] - sy
    return (
        x >= o.x - slack
        and y >= o.y - slack
        and x + t.width <= o.x + o.width + slack
        and y + t.height <= o.y + o.height + slack
    )


def _check_hide(hide: tuple[int, int, int, int] | None) -> None:
    if hide is not None and (
        len(hide) != 4
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in hide)
        or hide[2] < 1
        or hide[3] < 1
    ):
        raise ConfigurationError("hide must be a box: x, y, width, height.")


class ObjectTracker:
    """Gives each thing on the screen a track that lasts while it is on screen."""

    def __init__(
        self,
        catalogue: ObjectCatalogue | None = None,
        *,
        max_shift: int = DEFAULT_MAX_SHIFT,
        max_jump: int = DEFAULT_MAX_JUMP,
        max_missing: int = DEFAULT_MAX_MISSING,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_size: int = DEFAULT_MAX_SIZE,
        whole: bool = True,
    ) -> None:
        if not isinstance(whole, bool):
            raise ConfigurationError("whole must be true or false.")
        for value, what in (
            (max_shift, "max_shift"),
            (max_jump, "max_jump"),
            (max_missing, "max_missing"),
        ):
            if not isinstance(value, int) or value < 0:
                raise ConfigurationError(f"{what} must be a whole number, 0 or more.")
        self._catalogue = (
            catalogue
            if catalogue is not None
            else ObjectCatalogue(min_pixels=min_pixels, max_size=max_size)
        )
        self._max_shift = max_shift
        self._max_jump = max_jump
        self._max_missing = max_missing
        self._min_pixels = min_pixels
        self._max_size = max_size
        # Whether a thing cut out of the scenery by its motion is filled out by its
        # colours and found again by them (T-1016).
        self._whole = whole
        # The colours of each kind seen to move, and the kind. Kept over a reset, like
        # the kinds: what an enemy looks like is the same every go.
        self._movers: dict[tuple[int, ...], str] = {}
        self._previous: Frame | None = None
        # The packing of this screen and the last, by the screen itself (T-1080): a
        # look wants each several times, and the last screen was packed the look before.
        self._packings: list[tuple[Frame, NDArray[np.int32]]] = []
        self._tracks: dict[int, Track] = {}
        self._next_id = 1
        self._camera = (0, 0)  # where the camera is in the level, summed scrolls
        self._scroll = (0, 0)
        self._sighted = (0, 0)  # the camera's last move as the picture alone had it (T-1020)
        self._hidden: tuple[int, int, int, int] | None = None  # the box left out last frame
        # Camera moves each row stood still through although the move would have changed
        # it (T-992). Kept over a reset, like the kinds: the strip of lives and score is
        # in the same place every go.
        self._stuck: NDArray[np.int16] | None = None
        self._searches = 0
        self._unexplained = 0.0
        self._windowed = False  # the last move was read under a strip that stood still
        self._strips: NDArray[np.bool_] | None = None  # ... and where the strips were
        # How this game's camera has been read so far: moves the whole screen told,
        # and moves read under a still strip (T-1061). Kept over a reset, like the
        # glass: it is about the game.
        self._whole_moves = 0
        self._strip_moves = 0

    @property
    def catalogue(self) -> ObjectCatalogue:
        return self._catalogue

    @property
    def scroll(self) -> tuple[int, int]:
        """The camera's move between the last two frames."""
        return self._scroll

    @property
    def camera(self) -> tuple[int, int]:
        """The camera's position in the level, counted from the first frame."""
        return self._camera

    @property
    def glass(self) -> tuple[int, ...]:
        """The rows found to be painted on the glass: they stand still while the camera
        moves (the lives, the score), so they have no say in how far it moved."""
        if self._stuck is None:
            return ()
        return tuple(int(y) for y in np.flatnonzero(self._stuck >= GLASS_AFTER))

    @property
    def movers(self) -> tuple[str, ...]:
        """The kinds seen to move and known by their colours since (T-1016): things of
        these kinds are seen whether or not they move."""
        return tuple(dict.fromkeys(self._movers.values()))

    @property
    def searches(self) -> int:
        """Looks in which the camera's move had to be searched for (a still screen and a
        change no bigger than one small thing need no search)."""
        return self._searches

    @property
    def sighted(self) -> tuple[int, int]:
        """The camera's move at the last look as the picture alone had it (T-1020):
        :attr:`scroll` unless a move the caller expected was taken instead."""
        return self._sighted

    @property
    def windowed(self) -> bool:
        """The camera's move at the last look was read from the part of the screen that
        moved, with a strip that stood still left out (T-1061): the whole screen's own
        answer was "no move"."""
        return self._windowed

    @property
    def read_as(self) -> tuple[int, int]:
        """How often the camera's move has been told by the whole screen, and how often
        it was read under a strip that stood still (T-1061). Under a strip is only
        looked where that has told at least as often as the whole screen has."""
        return (self._whole_moves, self._strip_moves)

    def read_like(self, other: ObjectTracker) -> None:
        """Read the camera as ``other`` has come to read it on this game: a tracker for
        a try starts with what the go's own has found, not as on a game never seen."""
        if not isinstance(other, ObjectTracker):
            raise ConfigurationError("Only another tracker has a way of reading to take over.")
        self._whole_moves, self._strip_moves = other._whole_moves, other._strip_moves

    @property
    def unexplained(self) -> float:
        """The share of the pixels with a say that still differed at the last look once
        the camera's move was allowed for (T-993): next to nothing after a real move,
        most of the screen after a cut to another place. 0 when the move needed no
        search (a still screen, one small thing changing) and on a first frame."""
        return self._unexplained

    def tracks(self) -> tuple[Track, ...]:
        """The things on screen now (seen this frame or missing only briefly)."""
        return tuple(sorted(self._tracks.values(), key=lambda t: t.id))

    def reset(self) -> None:
        """Forget everything followed (a new go, a loaded state); kinds are kept."""
        self._previous = None
        self._packings.clear()
        self._tracks.clear()
        self._camera = (0, 0)
        self._scroll = (0, 0)
        self._sighted = (0, 0)
        self._hidden = None
        self._unexplained = 0.0
        self._windowed, self._strips = False, None

    def update(
        self,
        frame: Frame,
        *,
        hide: tuple[int, int, int, int] | None = None,
        expect: tuple[int | None, int | None] | None = None,
    ) -> tuple[Track, ...]:
        """Follow the things on ``frame``. ``hide`` is a box (x, y, width, height) to
                leave out of the picture: nothing in it is a thing, and neither is the change
                it leaves behind when it moves (T-987: the player, which the caller knows by
                its looks and follows itself).

                The camera's move since the last frame (T-992) is voted on by the pixels that
        can tell: not the hidden box, here or where it was (the camera holds the player
        still on the screen), and not the rows found to be glass. And one small thing
        changing is no camera move: when all that changed fits in half a thing's
        largest size, the camera stood still. (Things known to move are not left out:
        a wrong scroll makes the scenery's own edges look like movers, and leaving
        those out would keep the scroll wrong.)

        Where that vote says "no move" though more than one small thing changed, a
        strip that stood still may have outvoted the scenery (T-1061: a status bar over
        a road). Then the move that explains most of the pixels that changed is looked
        for, with every move within reach tried on them (:func:`_search_each`: they
        are few, and thin things tell a move only at the very shift it was). The
        strips along the screen's edges that lie beyond a row or a column of which
        half or more stood still against that move are left out, and the move is
        measured again by what changed in the window that is left. It is taken if a
        strip was left out at all and the window is the larger part of the screen; if
        what it explains covers a quarter of the screen's rows or of its columns and
        turned at least two colours (something came as something went: a floor that
        only turned into sky did not move); and if what still differs in the window,
        with what changed in the strips, is at most :data:`EXPLAINS` of what
        differed. And it is looked for only on a game where the camera has been read
        that way at least as often as by the whole screen (:attr:`read_as`): where the
        whole screen tells, a band of clouds drifting over a level that stands still
        is not the camera moving. :attr:`windowed` says a move was read that way.

        ``expect`` is the camera's move since the last frame as the caller has it from
        somewhere that is not the picture (T-1020: the game's own count of where its
        camera is, :class:`~retro_ai_lab.observation.camera_memory.CameraMemory`):
        across and down, each a whole number or None for "not known". One thing
        walking on bare ground, a screen on which nothing tells, scenery that repeats:
        there the picture cannot say how far the camera moved (T-1017), and what is
        expected is taken, if the new screen laid over the old one that way differs in
        at most :data:`SLACK` more of the pixels with a say than under the picture's
        own answer, and it explains what changed as a move must (:data:`EXPLAINS`)
        unless next to nothing changed at all. So scenery that tells, a cut to another
        place and a move past the camera's reach are still the picture's to judge.
        :attr:`sighted` is what the picture alone said."""
        if not isinstance(frame, Frame):
            raise ConfigurationError("update() needs a Frame.")
        if expect is not None and (
            not isinstance(expect, tuple)
            or len(expect) != 2
            or any(
                v is not None and (isinstance(v, bool) or not isinstance(v, int)) for v in expect
            )
        ):
            raise ConfigurationError(
                "expect must be the camera's move across and down: each a whole number, or None."
            )
        _check_hide(hide)
        return self._follow(frame, hide, expect)

    def start_from(
        self, frame: Frame, *, hide: tuple[int, int, int, int] | None = None
    ) -> tuple[Track, ...]:
        """Forget everything followed, as :meth:`reset`, and begin from ``frame``: the
        things on it are found and the next :meth:`update` measures the camera's move
        against it (T-1023). For a game put back to an earlier moment whose screen the
        caller kept: started afresh with nothing, the first look after would have no
        screen to be measured against and the camera's move across it would be lost.
        No move is measured here (:attr:`scroll` is nothing, as after a first look)."""
        if not isinstance(frame, Frame):
            raise ConfigurationError("start_from() needs a Frame.")
        _check_hide(hide)
        self.reset()
        return self._follow(frame, hide, None)

    def _follow(
        self,
        frame: Frame,
        hide: tuple[int, int, int, int] | None,
        expect: tuple[int | None, int | None] | None,
    ) -> tuple[Track, ...]:
        prev = self._previous
        if prev is not None and (prev.width, prev.height, prev.channels) != (
            frame.width,
            frame.height,
            frame.channels,
        ):
            self.reset()
            self._stuck = None
            prev = None
        objects = [o for o in self._catalogue.observe(frame, hide=hide) if not o.scenery]
        if self._whole:
            objects.extend(self._known_by_their_colours(frame, objects, hide))
        if prev is not None:
            self._scroll = self._camera_move(prev, frame, hide, expect)
            self._camera = (self._camera[0] + self._scroll[0], self._camera[1] + self._scroll[1])
            objects.extend(self._movers_in_scenery(prev, frame, objects, hide))
        else:
            self._scroll = self._sighted = (0, 0)
            self._unexplained = 0.0
        self._match(objects, frame.number)
        self._previous = frame
        self._packings = [(f, p) for f, p in self._packings if f is frame]
        self._hidden = hide
        return self.tracks()

    # ------------------------------------------------------------ internals

    def _pack(self, frame: Frame) -> NDArray[np.int32]:
        """``frame`` packed, once while it is this screen or the last (T-1080). The
        packing is shared, so it cannot be written to."""
        for seen, packed in self._packings:
            if seen is frame:
                return packed
        packed = _packed(frame)
        packed.flags.writeable = False
        self._packings.append((frame, packed))
        return packed

    def _camera_move(
        self,
        prev: Frame,
        frame: Frame,
        hide: tuple[int, int, int, int] | None,
        expect: tuple[int | None, int | None] | None = None,
    ) -> tuple[int, int]:
        a, b = self._pack(frame), self._pack(prev)
        self._unexplained = 0.0
        self._windowed, self._strips = False, None
        if self._stuck is None:
            self._stuck = np.zeros(frame.height, np.int16)
        out_a = np.zeros(a.shape, np.bool_)  # what has no say, on the new screen ...
        out_b = np.zeros(a.shape, np.bool_)  # ... and on the old one

        for mask, box in ((out_a, hide), (out_b, self._hidden)):
            if box is not None:
                x, y, w, h = box
                mask[max(0, y) : max(0, y + h), max(0, x) : max(0, x + w)] = True
        changed = (a != b) & ~(out_a | out_b)  # with no shift, what either screen leaves out
        glass = self._stuck >= GLASS_AFTER
        va, vb = ~(out_a | glass[:, None]), ~(out_b | glass[:, None])
        reach = (
            min(self._max_shift, frame.width // SCREEN_SHARE),
            min(self._max_shift, frame.height // SCREEN_SHARE),
        )
        scroll = self._sighted = self._sighted_move(a, b, va, vb, changed & ~glass[:, None], reach)
        told = self._told(a, b, va, vb, scroll, expect, reach)
        if told is not None:
            scroll = told
        if scroll != (0, 0):
            self._learn_glass(a, b, changed, out_a, out_b, scroll)
        return scroll

    def _sighted_move(
        self,
        a: NDArray[np.int32],
        b: NDArray[np.int32],
        va: NDArray[np.bool_],
        vb: NDArray[np.bool_],
        telling: NDArray[np.bool_],
        reach: tuple[int, int],
    ) -> tuple[int, int]:
        """The camera's move as the picture alone has it (T-992). None from a screen of
        one colour, before or now (T-1151): it looks the same moved any way, so nothing
        on it can show a move. What came onto it or went from it was drawn there or
        taken away (a card after a life lost: a line of text along the top, a word in
        the middle), and a shift that pushes most of that past the edge of what is
        compared is no camera move. What differed is left unexplained, as at any look
        read as still."""
        if not telling.any():
            return (0, 0)
        if _one_colour(a, va) or _one_colour(b, vb):
            self._unexplained = _mismatch(a, b, va, vb, 0, 0) or 0.0
            return (0, 0)
        ys, xs = np.nonzero(telling)
        height, width = a.shape
        # Small, and far, are measured against the screen: on a small screen a thing
        # is smaller and a move past a quarter of it leaves too little to compare.
        thin = min(self._max_size // 2, width // (2 * SCREEN_SHARE))
        tall = min(self._max_size // 2, height // (2 * SCREEN_SHARE))
        if int(np.max(xs) - np.min(xs)) < thin and int(np.max(ys) - np.min(ys)) < tall:
            return (0, 0)  # one small thing changed: that is no camera move
        self._searches += 1
        # The last look's move first (T-1082): where it leaves nothing that votes
        # differing, no shift can do better, and the search would rank it first unless
        # a smaller move fitted as well (a level of identical tiles). Standing still is
        # not such a move: had nothing differed without a move, this look would have
        # ended above.
        last = self._scroll
        scroll: tuple[int, int] | None = None
        within = abs(last[0]) <= reach[0] and abs(last[1]) <= reach[1]
        if last != (0, 0) and within and _mismatch(a, b, va, vb, *last) == 0.0:
            scroll = last
        if scroll is None:
            scroll = _search(a, b, va, vb, *reach)
        still = _mismatch(a, b, va, vb, 0, 0)
        if scroll != (0, 0):
            # The best of a bad lot is no measure: after a cut to another place, or a
            # move past the reach, some shift still fits best. A real move explains
            # most of what differed.
            moved = _mismatch(a, b, va, vb, *scroll)
            if still is not None and moved is not None and moved <= EXPLAINS * still:
                self._unexplained = moved
                self._whole_moves += 1
                return scroll
        # Under a strip only on a game where that has told as often as the whole
        # screen: where the whole screen tells, a band of clouds drifting over a level
        # that stands still is not the camera moving.
        if self._strip_moves >= self._whole_moves:
            under = self._under_a_strip(a, b, va, vb, telling, reach)
            if under is not None:
                shift, self._unexplained, window = under
                self._windowed, self._strips = True, ~window
                self._strip_moves += 1
                return shift
        self._unexplained = still or 0.0
        return (0, 0)

    def _under_a_strip(
        self,
        a: NDArray[np.int32],
        b: NDArray[np.int32],
        va: NDArray[np.bool_],
        vb: NDArray[np.bool_],
        telling: NDArray[np.bool_],
        reach: tuple[int, int],
    ) -> tuple[tuple[int, int], float, NDArray[np.bool_]] | None:
        """The camera's move read from the part of the screen that moved, the share of
        the pixels with a say it leaves unexplained, and that part (T-1061); None where
        no part moved inside strips that stood still. See :meth:`update`."""
        votes = va & telling  # only what changed has a say in which move it was
        if not votes.any():
            return None
        shift = _search_each(a, b, votes, vb, *reach)
        if shift == (0, 0):
            return None
        found = self._moving_window(a, b, va, vb, votes, shift)
        if found is None:
            return None
        # Measured again inside the window: what came out from under a strip has
        # nothing to be compared with there, as at the screen's own edge.
        again = _search_each(a, b, votes & found[0], vb & found[0], *reach)
        if again == (0, 0):
            return None
        if again != shift:
            shift = again
            found = self._moving_window(a, b, va, vb, votes, shift)
            if found is None:
                return None
        window, as_moved = found
        if 2 * int(np.count_nonzero(window)) <= window.size:
            return None  # the part that moved is the larger part: a strip is a strip
        height, width = a.shape
        rows = int(np.count_nonzero(as_moved.any(axis=1)))
        columns = int(np.count_nonzero(as_moved.any(axis=0)))
        if rows < height // SCREEN_SHARE and columns < width // SCREEN_SHARE:
            return None  # a thing or two moving alike is no camera move
        # A move brings one thing in as it takes another away.
        counts = np.sort(np.unique(a[as_moved], return_counts=True)[1])
        if len(counts) < 2 or int(counts[-2]) < CAME_AND_WENT * int(counts.sum()):
            return None
        # The move, with the strips standing still, explains most of what differed.
        differed = (a != b) & va & vb
        inside_a, inside_b = va & window, vb & window
        aa, bb = _overlap(a, b, *shift)
        ok = _overlap(inside_a, inside_a, *shift)[0] & _overlap(inside_b, inside_b, *shift)[1]
        left_over = int(np.count_nonzero((aa != bb) & ok))
        left_over += int(np.count_nonzero(differed & ~window))
        if left_over > EXPLAINS * int(np.count_nonzero(differed)):
            return None
        return shift, left_over / max(1, int(np.count_nonzero(va & vb))), window

    @staticmethod
    def _moving_window(
        a: NDArray[np.int32],
        b: NDArray[np.int32],
        va: NDArray[np.bool_],
        vb: NDArray[np.bool_],
        votes: NDArray[np.bool_],
        shift: tuple[int, int],
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]] | None:
        """The screen less its still strips under ``shift`` (the window), and the changed
        pixels in it that are as the shift says. A strip is the rows along the top or
        the bottom, or the columns at the left or the right, that lie beyond an edge:
        a row or a column of which half or more stood still against the shift. None
        when the shift explains nothing, or no strip is left out: then the whole
        screen has had its say already."""
        dx, dy = shift
        aa, bb = _overlap(a, b, dx, dy)
        ok = _overlap(va, va, dx, dy)[0] & _overlap(vb, vb, dx, dy)[1]
        y0, x0 = max(0, -dy), max(0, -dx)
        inside = (slice(y0, y0 + aa.shape[0]), slice(x0, x0 + aa.shape[1]))
        as_moved = np.zeros(a.shape, np.bool_)
        as_moved[inside] = (aa == bb) & ok & votes[inside]
        if not as_moved.any():
            return None
        against = np.zeros(a.shape, np.bool_)
        against[inside] = (aa != bb) & ok & (a[inside] == b[inside])
        # A strip's edge is a row (or a column) of which half or more stood still
        # against the shift: scenery that came out from under a bar and is compared
        # with the bar, or the bar's own edge compared with the scenery it hid. What
        # moved lies between two such, or between one and the screen's edge: where
        # most is as the shift says. (A figure that changed inside a status bar may
        # happen to be as the shift says too: it lies beyond the edge.)
        rows = _between(2 * against.sum(axis=1) >= a.shape[1], as_moved.sum(axis=1))
        if rows is None:
            return None
        top, bottom = rows
        columns = _between(
            2 * against[top:bottom].sum(axis=0) >= bottom - top,
            as_moved[top:bottom].sum(axis=0),
        )
        if columns is None:
            return None
        window = np.zeros(a.shape, np.bool_)
        window[top:bottom, columns[0] : columns[1]] = True
        if window.all():
            return None
        return window, as_moved & window

    def _told(
        self,
        a: NDArray[np.int32],
        b: NDArray[np.int32],
        va: NDArray[np.bool_],
        vb: NDArray[np.bool_],
        sighted: tuple[int, int],
        expect: tuple[int | None, int | None] | None,
        reach: tuple[int, int],
    ) -> tuple[int, int] | None:
        """The move the caller expects, where it is to be taken over the picture's own
        (T-1020); None where the picture stands."""
        if expect is None:
            return None
        told = (
            sighted[0] if expect[0] is None else expect[0],
            sighted[1] if expect[1] is None else expect[1],
        )
        if told == sighted or abs(told[0]) > reach[0] or abs(told[1]) > reach[1]:
            return None
        still = _mismatch(a, b, va, vb, 0, 0)
        if still is None:
            return None  # nothing on the screen has a say: nothing to check it against
        here = still if sighted == (0, 0) else _mismatch(a, b, va, vb, *sighted)
        there = still if told == (0, 0) else _mismatch(a, b, va, vb, *told)
        if here is None or there is None:
            return None
        # No worse than the picture's own answer by more than a thing or two moving by
        # themselves; and a move at all: after a cut to another place nothing fits, and
        # what fits least badly is no measure.
        if there > here + SLACK or there > max(EXPLAINS * still, SLACK):
            return None
        self._unexplained = there
        return told

    def _learn_glass(
        self,
        a: NDArray[np.int32],
        b: NDArray[np.int32],
        changed: NDArray[np.bool_],
        out_a: NDArray[np.bool_],
        out_b: NDArray[np.bool_],
        scroll: tuple[int, int],
    ) -> None:
        """The camera moved. A row stood still if it holds something (it is not one
        colour from end to end), nothing in it changed, and the move would have changed
        it both ways: what the move would bring into the row is not there, and what the
        row held has not gone where the move would take it. (One way is not enough: a
        line running down the screen "should" be where the strip above it is, yet did
        not stand still. Where one of the two lies off the screen, the other decides.)
        Once more and the row is glass. A row that changed and is wholly as the move
        says moved with the scenery: it is not glass. Any other row loses one count,
        so a row counted by mistake is let go again by the moves that follow."""
        assert self._stuck is not None
        dx, dy = scroll
        height = a.shape[0]
        aa, bb = _overlap(a, b, dx, dy)
        ok = _overlap(~out_a, ~out_a, dx, dy)[0] & _overlap(~out_b, ~out_b, dx, dy)[1]
        differ = np.asarray(((aa != bb) & ok).any(axis=1), np.bool_)
        rows = len(differ)
        top, source = max(0, -dy), max(0, dy)
        # What the move brings to a row is not there / what it held is not where the
        # move takes it; and whether the screen shows enough to say.
        not_come, not_gone = np.zeros(height, np.bool_), np.zeros(height, np.bool_)
        come_seen, gone_seen = np.zeros(height, np.bool_), np.zeros(height, np.bool_)
        not_come[top : top + rows], come_seen[top : top + rows] = differ, True
        not_gone[source : source + rows], gone_seen[source : source + rows] = differ, True
        row_changed = np.asarray(changed.any(axis=1), np.bool_)
        holds = np.asarray((a != a[:, :1]).any(axis=1), np.bool_)
        stood = (
            ~row_changed
            & holds
            & (not_come | ~come_seen)
            & (not_gone | ~gone_seen)
            & (come_seen | gone_seen)
        )
        self._stuck[stood] = np.minimum(self._stuck[stood] + 1, GLASS_MOST)
        self._stuck[~stood] = np.maximum(self._stuck[~stood] - 1, 0)
        self._stuck[row_changed & come_seen & ~not_come] = 0

    def _on_glass(self, y: int, height: int) -> bool:
        """Every row of a thing this tall at ``y`` is glass."""
        if self._stuck is None:
            return False
        rows = self._stuck[max(0, y) : max(0, y + height)]
        return bool(rows.size) and bool((rows >= GLASS_AFTER).all())

    def _same_colours(
        self,
        packed: NDArray[np.int32],
        colours: tuple[int, ...],
        window: tuple[int, int, int, int],
        hide: tuple[int, int, int, int] | None,
    ) -> list[tuple[tuple[int, int, int, int], NDArray[np.bool_]]]:
        """The patches drawn in ``colours`` within ``window`` (x0, y0, x1, y1): the box
        of each on the screen and its own pixels in that box. Parts a pixel apart are
        one patch; what the caller hides is in none; specks are left out."""
        x0, y0, x1, y1 = window
        same = np.isin(packed[y0:y1, x0:x1], np.array(colours, np.int32))
        if hide is not None:
            hx, hy, hw, hh = hide
            same[max(0, hy - y0) : max(0, hy + hh - y0), max(0, hx - x0) : max(0, hx + hw - x0)] = (
                False
            )
        labels, count = _label(_dilate(same))
        out: list[tuple[tuple[int, int, int, int], NDArray[np.bool_]]] = []
        for i in range(1, count + 1):
            patch = (labels == i) & same
            ys, xs = np.nonzero(patch)
            if len(ys) < self._min_pixels:
                continue
            bx, by = int(np.min(xs)), int(np.min(ys))
            w, h = int(np.max(xs)) - bx + 1, int(np.max(ys)) - by + 1
            out.append(((x0 + bx, y0 + by, w, h), patch[by : by + h, bx : bx + w]))
        return out

    @staticmethod
    def _window(
        box: tuple[int, int, int, int], reach: int, frame: Frame
    ) -> tuple[int, int, int, int]:
        """``box`` grown by ``reach`` each way, as far as the screen goes."""
        x, y, w, h = box
        return (
            max(0, x - reach),
            max(0, y - reach),
            min(frame.width, x + w + reach),
            min(frame.height, y + h + reach),
        )

    def _filled_out(
        self,
        packed: NDArray[np.int32],
        own: NDArray[np.bool_],
        frame: Frame,
        hide: tuple[int, int, int, int] | None,
    ) -> tuple[tuple[int, int, int, int], NDArray[np.bool_], tuple[int, ...]] | None:
        """A moving patch filled out by its colours (T-1016): its box, its own pixels
        in that box, and the colours.

        What changed between two screens is only the part of a mover that does not
        look the same where it was: of a thing drawn in flat colour, the edge it leads
        with. ``own`` are that part's own pixels (the backdrop left out). The whole
        thing is what is drawn in the same colours and joined to them. None when that
        is bigger than a thing may be: its colours run on into the scenery, and the
        part that moved is all that can be told apart.
        """
        values, counts = np.unique(packed[own], return_counts=True)
        keep = values[(counts >= 2) & (counts >= PALETTE_SHARE * int(counts.sum()))]
        if keep.size == 0:
            return None
        colours = tuple(int(v) for v in keep)
        ys, xs = np.nonzero(own)
        x, y = int(np.min(xs)), int(np.min(ys))
        seed = (x, y, int(np.max(xs)) - x + 1, int(np.max(ys)) - y + 1)
        window = self._window(seed, self._max_size, frame)
        x0, y0, x1, y1 = x, y, x + seed[2], y + seed[3]
        joined = False
        for (bx, by, w, h), patch in self._same_colours(packed, colours, window, hide):
            # The patches the part that moved is in become one thing.
            sy0, sy1, sx0, sx1 = max(by, y), min(by + h, y1), max(bx, x), min(bx + w, x1)
            if sy0 >= sy1 or sx0 >= sx1:
                continue
            if not (own[sy0:sy1, sx0:sx1] & patch[sy0 - by : sy1 - by, sx0 - bx : sx1 - bx]).any():
                continue
            x0, y0, x1, y1 = min(x0, bx), min(y0, by), max(x1, bx + w), max(y1, by + h)
            joined = True
        if not joined or x1 - x0 > self._max_size or y1 - y0 > self._max_size:
            return None
        body = np.isin(packed[y0:y1, x0:x1], np.array(colours, np.int32))
        return (x0, y0, x1 - x0, y1 - y0), body, colours

    def _was_elsewhere(
        self,
        a: NDArray[np.int32],
        b: NDArray[np.int32],
        box: tuple[int, int, int, int],
        body: NDArray[np.bool_],
    ) -> bool:
        """Whether the patch ``body`` at ``box`` on the new screen ``a`` stood somewhere
        else on the old one ``b`` (T-1016): laid over the old screen, with the camera's
        move allowed for, it fits better a little way off than where it is now, and that
        explains most of what differed (:data:`EXPLAINS`). Scenery that something walked
        in front of fits best where it is. Where the old screen cannot say (off its
        edge, or what the caller hid on it) nothing counts either way, and a place where
        it can say for less than half the patch is no answer.
        """
        sx, sy = self._scroll
        x, y, w, h = box
        # As far as a thing may jump, or less for a big patch: the cost is the patch
        # times the places tried.
        reach = self._max_jump
        while reach > 1 and (2 * reach + 1) ** 2 * w * h > FITS_MOST:
            reach -= 1
        unknown = np.iinfo(np.int64).min
        under = np.full((h + 2 * reach, w + 2 * reach), unknown, np.int64)
        ox, oy = x - reach + sx, y - reach + sy  # the old screen's pixel under its corner
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(b.shape[1], ox + under.shape[1]), min(b.shape[0], oy + under.shape[0])
        if x0 >= x1 or y0 >= y1:
            return False
        old = b[y0:y1, x0:x1].astype(np.int64)
        if self._hidden is not None:
            hx, hy, hw, hh = self._hidden
            old[max(0, hy - y0) : max(0, hy + hh - y0), max(0, hx - x0) : max(0, hx + hw - x0)] = (
                unknown
            )
        under[y0 - oy : y1 - oy, x0 - ox : x1 - ox] = old
        places = np.lib.stride_tricks.sliding_window_view(under, (h, w))
        known = (places != unknown) & body
        seen = known.sum(axis=(2, 3))
        differ = ((places != a[y : y + h, x : x + w]) & known).sum(axis=(2, 3))
        share = np.where(
            2 * seen >= int(np.count_nonzero(body)), differ / np.maximum(seen, 1), np.inf
        )
        here = float(share[reach, reach])
        share[reach, reach] = np.inf
        there = float(share.min())
        return bool(np.isfinite(here)) and here > 0 and there <= EXPLAINS * here

    def _known_by_their_colours(
        self,
        frame: Frame,
        things: list[ScreenObject],
        hide: tuple[int, int, int, int] | None,
    ) -> list[ScreenObject]:
        """Every patch on the screen drawn in the colours of a kind once seen to move
        (T-1016), whether or not it moves now: a mover that stops is still there, so
        is one whose move the camera's measure took for the camera's own, and another
        of its kind is known the moment it comes into view. Not what is a thing on the
        still screen already, nor a patch bigger than a thing may be."""
        if not self._movers:
            return []
        packed = self._pack(frame)
        screen = (0, 0, frame.width, frame.height)
        found: list[ScreenObject] = []
        for colours, kind in self._movers.items():
            for (x, y, w, h), patch in self._same_colours(packed, colours, screen, hide):
                if w > self._max_size or h > self._max_size:
                    continue
                cx, cy = x + w // 2, y + h // 2
                if any(o.x <= cx < o.x + o.width and o.y <= cy < o.y + o.height for o in things):
                    continue  # clear of the scenery it is a thing on the still screen already
                pixels = int(np.count_nonzero(patch))
                found.append(ScreenObject(x, y, w, h, pixels, False, kind, True, colours))
        return found

    def _movers_in_scenery(
        self,
        prev: Frame,
        frame: Frame,
        things: list[ScreenObject],
        hide: tuple[int, int, int, int] | None = None,
    ) -> list[ScreenObject]:
        """Moving patches not already covered by a thing: a walker on the ground."""
        moved = _moving(self._pack(frame), self._pack(prev), self._scroll)
        if self._stuck is not None:
            moved[self._stuck >= GLASS_AFTER] = False  # what is on the glass moves with nothing
        if self._strips is not None:
            # Nor does a strip that stood still while the rest slid (T-1061): laid over
            # the screen before as the rest moved, every edge in it differs.
            moved[self._strips] = False
        sx, sy = self._scroll
        # What is already a thing needs no second look, and neither does the spot a
        # thing of a known kind has just left (its trail is a change too). A mover cut
        # out of the scenery keeps its trail: its patch is where it was and is, and
        # the middle of that moves as fast as it does.
        boxes = [(o.x, o.y, o.width, o.height) for o in things]
        boxes += [
            (t.x - sx, t.y - sy, t.width, t.height)
            for t in self._tracks.values()
            if t.kind is not None and (not t.cut_out or t.colours)
        ]
        # What the caller hides is no thing, here or where it was a frame ago.
        if hide is not None:
            boxes.append(hide)
        if self._hidden is not None:
            hx, hy, hw, hh = self._hidden
            boxes.append((hx - sx, hy - sy, hw, hh))
        for x, y, w, h in boxes:
            moved[max(0, y - 1) : max(0, y + h + 1), max(0, x - 1) : max(0, x + w + 1)] = False
        if not moved.any():
            return []
        labels, count = _label(_dilate(moved))
        arr = to_array(frame)
        packed, before = self._pack(frame), self._pack(prev)
        bg = self._catalogue.background
        found: list[ScreenObject] = []
        for i in range(1, count + 1):
            region = (labels == i) & moved
            ys, xs = np.nonzero(region)
            if len(ys) < self._min_pixels:
                continue
            x0, y0 = int(xs.min()), int(ys.min())
            w, h = int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1
            if w > self._max_size or h > self._max_size:
                continue  # a big change (a screen flash, a new room) is not a thing
            # Its kind from the colours now drawn where it moved, the backdrop left out
            # (its trail shows the sky): a walker on the ground has a kind too (T-977).
            crop = arr[y0 : y0 + h, x0 : x0 + w]
            mask = region[y0 : y0 + h, x0 : x0 + w].copy()
            if bg is not None:
                mask &= differs(crop, bg)
            whole = None
            if self._whole and mask.any():
                own = np.zeros(region.shape, np.bool_)
                own[y0 : y0 + h, x0 : x0 + w] = mask
                whole = self._filled_out(packed, own, frame, hide)
            if whole is None or not self._was_elsewhere(packed, before, whole[0], whole[1]):
                kind = self._catalogue.classify(crop, mask)
                found.append(ScreenObject(x0, y0, w, h, len(ys), False, kind, cut_out=True))
                continue
            (bx, by, bw, bh), body, colours = whole
            kind = self._catalogue.classify(arr[by : by + bh, bx : bx + bw], body)
            if kind is not None and len(self._movers) < MOST_MOVERS:
                self._movers.setdefault(colours, kind)  # from now on known by its colours
            thing = ScreenObject(
                bx, by, bw, bh, int(np.count_nonzero(body)), False, kind, True, colours
            )
            if thing not in found:  # both edges of one thing fill out to the same thing
                found.append(thing)
        return found

    def _match(self, objects: list[ScreenObject], number: int) -> None:
        cx, cy = self._camera
        sx, sy = self._scroll
        pairs: list[tuple[float, int, int]] = []
        tracks = list(self._tracks.values())
        for ti, t in enumerate(tracks):
            # Where it should be on screen now: moved by its velocity, slid by the scroll
            # (what is on the glass does not slide).
            ex = t.centre[0] + t.velocity[0] * (t.missing + 1) - (0 if t.glass else sx)
            ey = t.centre[1] + t.velocity[1] * (t.missing + 1) - (0 if t.glass else sy)
            for oi, o in enumerate(objects):
                if (
                    not (t.cut_out or o.cut_out)
                    and t.kind is not None
                    and o.kind is not None
                    and t.kind != o.kind
                ):
                    continue  # a cut-out's colours include a little of what it uncovered
                d = float(np.hypot(o.centre[0] - ex, o.centre[1] - ey))
                if d <= self._max_jump:
                    pairs.append((d, ti, oi))
        pairs.sort()
        used_t: set[int] = set()
        used_o: set[int] = set()
        for _d, ti, oi in pairs:
            if ti in used_t or oi in used_o:
                continue
            used_t.add(ti)
            used_o.add(oi)
            t, o = tracks[ti], objects[oi]
            glass = self._on_glass(o.y, o.height)
            flipped = glass != t.glass
            if flipped:
                # Found to be on the glass (or no longer): where it has been was counted
                # the other way, so its past says nothing about whether or how it moves.
                t.glass = glass
                t.history.clear()
                t.velocity = (0.0, 0.0)
            if glass:  # the level it stands still in is the screen
                new_level = o.centre
                old_level = new_level if flipped else t.centre
            else:
                new_level = (o.centre[0] + cx, o.centre[1] + cy)
                old_level = (
                    new_level if flipped else (t.centre[0] + (cx - sx), t.centre[1] + (cy - sy))
                )
            steps = t.missing + 1
            vx = (new_level[0] - old_level[0]) / steps
            vy = (new_level[1] - old_level[1]) / steps
            t.velocity = (
                (vx, vy)
                if t.seen == 1
                else (
                    0.5 * t.velocity[0] + 0.5 * vx,
                    0.5 * t.velocity[1] + 0.5 * vy,
                )
            )
            t.x, t.y, t.width, t.height = o.x, o.y, o.width, o.height
            t.kind = o.kind if o.kind is not None and not (o.cut_out and t.kind) else t.kind
            t.cut_out = o.cut_out
            t.colours = o.colours or t.colours
            t.last_frame = number
            t.missing = 0
            t.seen += 1
            t.merged = False
            t.history.append((number, *new_level))
            del t.history[:-HISTORY]
        # Two things that touch are drawn as one patch, which looks like neither of them:
        # the things it covers stay seen, where their motion takes them, touching each
        # other, instead of a new thing being made of the pair (T-976).
        for oi, o in enumerate(objects):
            if oi in used_o:
                continue
            covered = [
                ti for ti, t in enumerate(tracks) if ti not in used_t and _inside(t, o, sx, sy)
            ]
            if len(covered) >= 2:
                used_o.add(oi)
                for ti in covered:
                    used_t.add(ti)
                    t = tracks[ti]
                    t.x = round(t.x + t.velocity[0] - sx)
                    t.y = round(t.y + t.velocity[1] - sy)
                    t.last_frame = number
                    t.missing = 0
                    t.seen += 1
                    t.merged = True
                    lx, ly = t.centre[0] + cx, t.centre[1] + cy
                    t.history.append((number, lx, ly))
                    del t.history[:-HISTORY]
        for ti, t in enumerate(tracks):
            if ti not in used_t:
                t.missing += 1
                # Out of sight it keeps sliding with the camera.
                if not t.glass:
                    t.x -= sx
                    t.y -= sy
                if t.missing > self._max_missing:
                    del self._tracks[t.id]
        for oi, o in enumerate(objects):
            if oi in used_o:
                continue
            t = Track(self._next_id, o.kind, o.x, o.y, o.width, o.height, number, number)
            t.cut_out = o.cut_out
            t.colours = o.colours
            t.glass = self._on_glass(o.y, o.height)
            if t.glass:
                t.history.append((number, *o.centre))
            else:
                t.history.append((number, o.centre[0] + cx, o.centre[1] + cy))
            self._tracks[t.id] = t
            self._next_id += 1


__all__ = [
    "ObjectTracker",
    "Track",
    "estimate_scroll",
    "moving_mask",
]
