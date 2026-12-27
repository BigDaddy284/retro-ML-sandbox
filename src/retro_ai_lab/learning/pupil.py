"""The learner of lessons (T-1245).

A lesson (:mod:`retro_ai_lab.training.lessons`) says of one moment what each of some
moves came to. This learner keeps lessons, and learns from them, from the exact view of
the moment (:mod:`retro_ai_lab.learning.places`), how much more or less than the others
each move comes to. That is all it does: no rewards, no exploring, no memory of what
followed.

It has a weight for each number it sees and each move, and no more (T-1257). A few
hundred lessons are few beside the moments a game has, and a network with layers in
between learned them by heart: at moments it had not seen it picked no better than one
move made always. From each lesson it learns the mirror image too, the same moment with
left and right the other way round. That is twice the lessons, and what it learned of a
thing on one side it knows of the same thing on the other. Not every game is alike on
both sides, so a second one learns beside it without the mirror images, and takes its
place where the tests show that it surely picks better. Both are made afresh from all the
lessons after each go: how it plays rests on the lessons, not on how long ago the first
of them was.

It has to prove itself. Moments of one go are alike, so it learns only between goes
(:meth:`Pupil.study`), and every lesson of a go is first a test of what it knew
before: which of the moves tried would it have chosen, and what did that one come to
against the average of those tried? Beside it goes the move the AI's brain would have
made at that moment, which every lesson tries. Only while its choices came to clearly
more than the average, and not to clearly less than the brain's, is it
:attr:`Pupil.trusted`. Until T-1255 they had to come to more than the brain's: a hundredth
under it, which is chance, had the brain play a run of the free console shooter alone that
came to 51 points a go, where the runs the learner played came to 250 to 370.
"""

from __future__ import annotations

import base64
import binascii
import math
import zlib
from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.network import Network
from retro_ai_lab.learning.places import SIZE, mirrored

SCHEMA_VERSION = 2  # 1: a network with layers in between, and no mirror images
LEARNING_RATE = 3e-4
BATCH = 32
STUDY = 4000  # batches it is made from, afresh after each go with lessons
KEPT = 6000  # lessons kept, the newest
JUDGED = 600  # tests it is judged on, the newest
LEAST = 150  # ... and how many of them it takes before it can be trusted
SURE = 2.0  # standard errors its choices must lie above the average, or below the brain's

Row = NDArray[np.float16]
Worth = NDArray[np.float32]  # one for each move, NaN where it was not tried


def _pack(array: NDArray[Any]) -> str:
    return base64.b64encode(zlib.compress(array.tobytes(), 6)).decode("ascii")


def _unpack(text: str, dtype: Any, columns: int) -> NDArray[Any]:
    raw = zlib.decompress(base64.b64decode(text, validate=True))
    return np.frombuffer(raw, dtype=dtype).reshape(-1, columns).copy()


def _packed(net: Network) -> list[str]:
    return [_pack(p.astype(np.float32)) for p in net.parameters]


def _unpacked(net: Network, texts: list[str]) -> None:
    for mine, text in zip(net.parameters, texts, strict=True):
        mine[...] = _unpack(text, np.float32, mine.size).reshape(mine.shape)


def _picked(values: NDArray[Any], worth: Worth) -> float:
    """What the best of the moves tried, by ``values``, came to."""
    moves = np.flatnonzero(np.isfinite(worth))
    return float(worth[moves[int(np.argmax(values[moves]))]])


def _surely(more: NDArray[Any]) -> bool:
    """Whether these differences lie above nought by ``SURE`` standard errors."""
    few = SURE / math.sqrt(len(more))
    return bool(more.mean() > 0 and more.mean() >= few * more.std())


class Pupil:
    def __init__(self, space: ActionSpace, *, inputs: int = SIZE, seed: int | None = None) -> None:
        self._space = space
        self._inputs = inputs
        self._dice = np.random.default_rng(seed)
        # For each move its mirror image, where the moves and the view have one.
        self._turn = space.mirrored() if inputs == SIZE else None
        self._net = self._new_net()
        self._plain = self._new_net() if self._turn else None  # without mirror images
        self._sides: deque[float] = deque(maxlen=JUDGED)  # what that one's pick came to more
        self._one_sided = False
        self._rows: list[Row] = []
        self._worth: list[Worth] = []
        self._new: list[tuple[Row, Worth, int]] = []  # this go's: tests until it is over
        self._proofs: deque[tuple[float, float]] = deque(maxlen=JUDGED)
        self._trusted = False

    def _new_net(self) -> Network:
        seed = int(self._dice.integers(2**32))
        net = Network((self._inputs, len(self._space)), seed=seed, learning_rate=LEARNING_RATE)
        # Chance weights are there to tell the units of a layer in between apart, and there
        # is none: they would only give a say to things no lesson has shown (T-1274).
        for weights in net.parameters:
            weights[...] = 0.0
        return net

    # ------------------------------------------------------------ queries

    @property
    def space(self) -> ActionSpace:
        return self._space

    @property
    def inputs(self) -> int:
        return self._inputs

    @property
    def lessons(self) -> int:
        """Lessons it has learned from and still has."""
        return len(self._rows)

    @property
    def judged(self) -> int:
        """Tests its trust rests on."""
        return len(self._proofs)

    @property
    def proof(self) -> tuple[float, float]:
        """What its choices came to in those tests, and what the brain's did, both
        against the average of the moves tried."""
        if not self._proofs:
            return (0.0, 0.0)
        own, brain = np.mean(self._proofs, axis=0)
        return (float(own), float(brain))

    @property
    def trusted(self) -> bool:
        """Whether its choices have shown themselves worth following, as of the last go."""
        return self._trusted

    @property
    def mirrors(self) -> bool:
        """Whether it chooses by what it learned from the lessons' mirror images too."""
        return self._turn is not None and not self._one_sided

    def follow(self, space: ActionSpace) -> None:
        """Choose among the moves as ``space`` knows them from now on: the same moves,
        in the object that is told which of them do nothing in the game (T-1231)."""
        if space != self._space:
            raise ConfigurationError("The learner's moves are not these.")
        self._space = space

    def values(self, row: Any) -> tuple[float, ...]:
        """How much more than the others it takes each move to come to."""
        return tuple(float(v) for v in self._says(np.asarray(row)[None])[0])

    def _says(self, rows: NDArray[Any]) -> NDArray[Any]:
        return (
            self._alike(rows) if self._plain is None or self.mirrors else self._plain.forward(rows)
        )

    def _alike(self, rows: NDArray[Any]) -> NDArray[Any]:
        """By the one that learns from mirror images, which says of a view and of its
        mirror image the same, the other way round."""
        here = self._net.forward(rows)
        if self._turn is None:
            return here
        return (here + self._net.forward(mirrored(rows))[:, self._turn]) / 2

    def choose(self, row: Any) -> int:
        """The move it takes for the best, of those that differ."""
        values = self.values(row)
        return max(self._space.live, key=lambda move: values[move])

    def describe(self) -> str:
        if not self._rows:
            return "It has had no lessons yet."
        n = len(self._rows)
        had = f"It has had {n} lesson{'' if n == 1 else 's'}."
        if not self._proofs:
            return f"{had} None of them has been used to test it yet, so it does not lead."
        own, brain = self.proof
        return (
            f"{had} In the last {self.judged} it was tested on, the moves it chose came to "
            f"{own:+.2f} against the average move, and the brain's to {brain:+.2f}, so it "
            f"{'leads' if self._trusted else 'does not lead'}."
        )

    # ------------------------------------------------------------ learning

    def told(self, row: Any, worth: Mapping[int, float], brain: int) -> None:
        """A lesson: the view of a moment, what each move tried there came to, and
        which of them the AI's brain would have made."""
        view = np.asarray(row, dtype=np.float16)
        if view.shape != (self._inputs,):
            raise ConfigurationError(f"A view is a row of {self._inputs} numbers.")
        if len(worth) < 2:
            raise ConfigurationError("A lesson compares two moves or more.")
        if brain not in worth:
            raise ConfigurationError("The move the brain would have made must be tried too.")
        came_to = np.full(len(self._space), np.nan, dtype=np.float32)
        for move, value in worth.items():
            self._space[move]  # refuses a move these controls don't have
            came_to[move] = value
        if not np.isfinite(view).all() or not all(math.isfinite(v) for v in worth.values()):
            raise ConfigurationError("A lesson is made of finite numbers.")
        self._new.append((view, came_to, brain))

    def study(self) -> None:
        """A go is over: its lessons are tests first, then learned from."""
        if self._new and self._rows:
            self._test()
        self._judge()
        if self._new:
            self._keep()
            self._train()

    def _test(self) -> None:
        rows = np.stack([row for row, _, _ in self._new])
        for mine, (_, worth, brain) in zip(self._says(rows), self._new, strict=True):
            average = float(np.nanmean(worth))
            own = _picked(mine, worth)
            self._proofs.append((own - average, float(worth[brain]) - average))
        if self._plain is not None:
            pairs = zip(self._alike(rows), self._plain.forward(rows), self._new, strict=True)
            for alike, plain, (_, worth, _) in pairs:
                self._sides.append(_picked(plain, worth) - _picked(alike, worth))

    def _judge(self) -> None:
        sides = np.array(self._sides)
        self._one_sided = len(sides) >= LEAST and _surely(sides)
        if len(self._proofs) < LEAST:
            self._trusted = False
            return
        own, brain = np.array(self._proofs).T
        few = SURE / math.sqrt(len(own))
        # The difference is taken lesson by lesson: the same moment and the same dice.
        self._trusted = bool(own.mean() > few * own.std() and not _surely(brain - own))

    def _keep(self) -> None:
        for row, worth, _ in self._new:
            self._rows.append(row)
            self._worth.append(worth)
        self._new.clear()
        del self._rows[:-KEPT], self._worth[:-KEPT]

    def _train(self) -> None:
        """Make it, and the one without mirror images, afresh from all the lessons."""
        rows = np.stack(self._rows)
        worth = np.stack(self._worth).astype(np.float64)
        if self._turn is not None:
            self._plain = self._learned(rows, worth)
            rows = np.concatenate([rows, mirrored(rows)])
            # What a move came to is what its mirror image comes to there.
            worth = np.concatenate([worth, worth[:, self._turn]])
        self._net = self._learned(rows, worth)

    def _learned(self, rows: NDArray[Any], worth: NDArray[Any]) -> Network:
        net = self._new_net()
        tried = np.isfinite(worth)
        worth = np.where(tried, worth, 0.0)
        count = tried.sum(axis=1, keepdims=True)
        worth = np.where(tried, worth - worth.sum(axis=1, keepdims=True) / count, 0.0)
        for _ in range(STUDY):
            pick = self._dice.integers(len(rows), size=BATCH)
            x, mask = rows[pick], tried[pick]
            # A lesson of some of the moves says how they compare with each other, not
            # with those left out: its average is taken to be what the network says.
            says = np.where(mask, net.forward(x), 0.0).sum(axis=1, keepdims=True)
            net.train_step(x, worth[pick] + says / count[pick], mask)
        return net

    def on(self, space: ActionSpace) -> Pupil:
        """One for ``space``, which has more moves after the ones of this one (T-1194):
        it learns afresh from the lessons this one has."""
        more = len(space) - len(self._space)
        if more < 0:
            raise ConfigurationError("The learner can't go on with fewer moves.")
        grown = Pupil(space, inputs=self._inputs, seed=int(self._dice.integers(2**32)))
        for row, worth in zip(self._rows, self._worth, strict=True):
            grown._rows.append(row)
            grown._worth.append(np.append(worth, np.full(more, np.nan, dtype=np.float32)))
        if grown._rows:
            grown._train()
        return grown

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict[str, Any]:
        rows = np.stack(self._rows) if self._rows else np.zeros((0, self._inputs), np.float16)
        worth = np.stack(self._worth) if self._worth else np.zeros((0, 1), np.float32)
        return {
            "schema": SCHEMA_VERSION,
            "inputs": self._inputs,
            "moves": len(self._space),
            "network": _packed(self._net),
            "plain": None if self._plain is None else _packed(self._plain),
            "rows": _pack(rows),
            "worth": _pack(worth),
            "proofs": [list(p) for p in self._proofs],
            "sides": list(self._sides),
            "trusted": self._trusted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, space: ActionSpace) -> Pupil:
        """One saved before, on ``space``, the moves it was saved with."""
        try:
            if not isinstance(data, dict):
                raise TypeError("not a mapping")
            schema = int(data["schema"])
            if schema > SCHEMA_VERSION:
                raise ConfigurationError("These lessons are from a newer version.")
            if int(data["moves"]) != len(space):
                raise ConfigurationError("These lessons were had with other controls.")
            made = cls(space, inputs=int(data["inputs"]))
            if schema == SCHEMA_VERSION:
                _unpacked(made._net, data["network"])
                if made._plain is not None:
                    _unpacked(made._plain, data["plain"])
                made._sides.extend(float(more) for more in data["sides"])
            made._rows = list(_unpack(data["rows"], np.float16, made._inputs))
            made._worth = list(_unpack(data["worth"], np.float32, len(space)))
            if len(made._rows) != len(made._worth):
                raise ValueError("as many views as lessons are needed")
            if schema < SCHEMA_VERSION and made._rows:
                made._train()  # another learner's weights: it learns from the lessons
            made._proofs.extend((float(own), float(brain)) for own, brain in data["proofs"])
            made._judge()
            made._trusted = bool(data["trusted"])
        except (KeyError, TypeError, ValueError, binascii.Error, zlib.error) as exc:
            raise ConfigurationError(f"Bad lessons data: {exc}") from exc
        return made


__all__ = ["JUDGED", "KEPT", "LEAST", "STUDY", "SURE", "Pupil"]
