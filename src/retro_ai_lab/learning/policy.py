"""A network that learns from every step it plays (T-1260).

The standard method for learning a game from its picture (PPO, 2017), in NumPy. The
network sees the last few pictures, small and grey, and says two things: how likely each
move should be, and what the moment is worth, which is the pay still to come. It plays
by those chances for a while, looks at which moves came to more than it had expected,
makes them likelier, and throws the steps away: each is studied while it is fresh, and
none is kept. A move may only become a little likelier in a round (``CLIP``), which is
what keeps one lucky round from spoiling it.

Set against the learner of lessons on 27 December it made 1,725 points a go against 313
on the free console shooter, with far more steps to learn from. The steps are what it
lives on: hundreds of thousands of them. Nothing in it knows a game. Playing and pay are
the caller's.
"""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError

SCHEMA_VERSION = 1
SEEN = 4  # pictures it sees at once, the latest last: one shows where, four which way
# The two layers that look: size of the patch, step between patches, kinds of thing told.
LOOKS = (("first", 8, 4, 16), ("second", 4, 2, 32))
SMALLEST = 20  # rows and columns of a picture: the second layer needs one whole patch
WIDER = 8  # by which a picture grows for one more patch of the second layer
HIDDEN = 256
GAMMA = 0.99  # of the pay, what is left of it one step sooner
TRACE = 0.95  # how far a surprise is passed back to the moves before it
CLIP = 0.1  # how much likelier, or less likely, one round may make a move
WANDER = 0.01  # what trying different moves is worth, so that it doesn't settle too soon
ROUNDS = 3  # times each step is studied
BATCH = 256
LEARNING_RATE = 2.5e-4
STEEPEST = 0.5  # all slopes together are never taken as steeper than this
FADE, FADE_SQUARE, TINY = 0.9, 0.999, 1e-5  # Adam's

Array = NDArray[Any]


@dataclass(frozen=True, slots=True)
class Pick:
    """A move the network chose, with what it must remember to learn from it."""

    move: int
    chance: float  # the logarithm of how likely the move was
    worth: float  # what it took the moment to be worth


@dataclass(frozen=True, slots=True)
class Played:
    """Steps to study: every table is (places of the game, steps in a row)."""

    pictures: Array  # places, steps, SEEN, rows, columns
    moves: Array
    chances: Array  # as :attr:`Pick.chance`
    worth: Array
    pay: Array
    ended: Array  # True where a life, or the go, ended with the step
    after: Array  # a place each: the worth of the moment after its last step


def advantages(pay: Array, worth: Array, ended: Array, after: Array) -> NDArray[np.float32]:
    """How much more each step came to than the network had expected.

    A surprise counts for the moves before it too, a little less for each step back, and
    never over the end of a life. ``after`` stands for all that follows the last step."""
    pay, worth, ended, after = (np.asarray(x) for x in (pay, worth, ended, after))
    if pay.ndim != 2 or not pay.size or not pay.shape == worth.shape == ended.shape:
        raise ConfigurationError("Pay, worth and ends must be tables of one size.")
    if after.shape != pay.shape[:1]:
        raise ConfigurationError("The worth of the moment after is told once for each place.")
    out = np.zeros(pay.shape, np.float32)
    passed, follows = np.zeros(len(pay)), after
    for t in reversed(range(pay.shape[1])):
        goes_on = 1.0 - ended[:, t]
        surprise = pay[:, t] + GAMMA * follows * goes_on - worth[:, t]
        passed = surprise + GAMMA * TRACE * goes_on * passed
        out[:, t] = passed
        follows = worth[:, t]
    return out


def _whole(value: object, least: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ConfigurationError(f"{what} must be a whole number, {least} or more.")
    return value


def _spread(rows: int, columns: int, size: float, dice: np.random.Generator) -> Array:
    """Weights at right angles to one another, all of one size: a good place to start."""
    tall = dice.standard_normal((max(rows, columns), min(rows, columns)))
    q, r = np.linalg.qr(tall)
    q = q * np.sign(np.diag(r))
    out: Array = (q if rows >= columns else q.T) * size
    return out


def _logs(scores: Array) -> Array:
    """The logarithms of the moves' chances."""
    scores = scores - scores.max(axis=1, keepdims=True)
    out: Array = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
    return out


class Policy:
    """The network. ``shape`` is the rows and columns of one picture."""

    def __init__(
        self, shape: tuple[int, int], moves: int, *, seed: int | None = None, kind: Any = np.float32
    ) -> None:
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise ConfigurationError("A picture has rows and columns.")
        self._shape = tuple(_whole(n, SMALLEST, "A picture's rows and columns") for n in shape)
        self._moves = _whole(moves, 2, "The number of moves")
        self._kind = kind
        self._steps = 0  # played steps studied
        self._times = 0  # changes made to the weights
        dice = np.random.default_rng(seed)
        self.weights: dict[str, Array] = {}
        # Dark edges are added so that the patches reach the last row and column.
        rows, columns = (n + (SMALLEST - n) % WIDER for n in self.shape)
        self._edges = ((0, 0), (0, 0), (0, rows - shape[0]), (0, columns - shape[1]))
        kinds = SEEN
        for name, patch, step, told in LOOKS:
            self._layer(name, patch * patch * kinds, told, math.sqrt(2), dice)
            rows, columns = (rows - patch) // step + 1, (columns - patch) // step + 1
            kinds = told
        self._layer("hidden", rows * columns * kinds, HIDDEN, math.sqrt(2), dice)
        self._layer("moves", HIDDEN, self._moves, 0.01, dice)  # no favourite move at first
        self._layer("worth", HIDDEN, 1, 1.0, dice)
        self._slow = {n: np.zeros_like(w) for n, w in self.weights.items()}
        self._square = {n: np.zeros_like(w) for n, w in self.weights.items()}

    def _layer(self, name: str, wide: int, out: int, size: float, dice: Any) -> None:
        self.weights[name] = _spread(wide, out, size, dice).astype(self._kind)
        self.weights[f"{name}_0"] = np.zeros(out, self._kind)

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape[0], self._shape[1]

    @property
    def moves(self) -> int:
        return self._moves

    @property
    def steps(self) -> int:
        """Played steps it has studied."""
        return self._steps

    def look(self, pictures: Array) -> tuple[Array, Array]:
        """For each of ``pictures`` (count, SEEN, rows, columns; bytes) the logarithms of
        the moves' chances, and what the moment is worth."""
        self._check(pictures)
        scores, worth, _ = self._forward(pictures)
        return _logs(scores), worth

    def choose(self, picture: Array, dice: np.random.Generator) -> Pick:
        """A move drawn by its chance: how it plays while it learns, and best alone too."""
        logs, worth = self.look(picture[None])
        move = int(np.argmax(logs[0] + dice.gumbel(size=self._moves)))
        return Pick(move, float(logs[0, move]), float(worth[0]))

    def best(self, picture: Array) -> int:
        """The likeliest move."""
        return int(np.argmax(self.look(picture[None])[0][0]))

    def study(self, played: Played, dice: np.random.Generator, *, batch: int = BATCH) -> None:
        """Learn from steps just played with this network, ``ROUNDS`` times each."""
        _whole(batch, 1, "The steps studied at once")
        pictures, moves, chances = self._fits(played)
        gain = advantages(played.pay, played.worth, played.ended, played.after)
        due = (gain + played.worth).reshape(-1)
        gain = gain.reshape(-1)
        for _ in range(ROUNDS):
            order = dice.permutation(len(moves))
            for at in range(0, len(order), batch):
                some = order[at : at + batch]
                part = gain[some]
                part = (part - part.mean()) / (part.std() + 1e-8)
                self._change(
                    slopes(self, pictures[some], moves[some], chances[some], part, due[some])
                )
        self._steps += len(moves)

    def wider(self, likes: Sequence[Sequence[int]]) -> Policy:
        """A network that goes on from this one with a move more for each of ``likes``,
        the moves that one is like (T-1267): to begin with it is about as likely as they
        are. This network is left as it was."""
        if any(not like or min(like) < 0 or max(like) >= self._moves for like in likes):
            raise ConfigurationError("A new move is like one or more of those there are.")
        out = Policy(self.shape, self._moves + len(likes), kind=self._kind)
        out._steps, out._times = self._steps, self._times
        for new, old in (
            (out.weights, self.weights),
            (out._slow, self._slow),
            (out._square, self._square),
        ):
            for name, array in old.items():
                new[name] = array.copy()
                if name in ("moves", "moves_0"):
                    more = [array[..., list(like)].mean(axis=-1) for like in likes]
                    new[name] = np.concatenate([array, np.stack(more, axis=-1)], axis=-1)
        return out

    def _check(self, pictures: Array) -> None:
        if (
            not isinstance(pictures, np.ndarray)
            or pictures.dtype != np.uint8
            or pictures.ndim != 4
            or pictures.shape[1:] != (SEEN, *self._shape)
        ):
            raise ConfigurationError(
                f"This network sees {SEEN} pictures of {self._shape[0]} by {self._shape[1]} bytes."
            )

    def _fits(self, played: Played) -> tuple[Array, Array, Array]:
        size = played.moves.shape
        if len(size) != 2 or not played.moves.size or played.pictures.shape[:2] != size:
            raise ConfigurationError("The steps to study must be tables of one size.")
        if played.chances.shape != size or not np.issubdtype(played.moves.dtype, np.integer):
            raise ConfigurationError("Every step to study needs its move and how likely it was.")
        if played.moves.min() < 0 or played.moves.max() >= self._moves:
            raise ConfigurationError("A step to study was played with a move that isn't there.")
        for numbers in (played.pay, played.worth, played.chances, played.after):
            if not np.isfinite(numbers).all():
                raise ConfigurationError("The steps to study hold a number that is not finite.")
        pictures = played.pictures.reshape(-1, *played.pictures.shape[2:])
        self._check(pictures)
        return pictures, played.moves.reshape(-1), played.chances.reshape(-1)

    def _forward(self, pictures: Array) -> tuple[Array, Array, Any]:
        """The moves' scores, the worth, and what :meth:`_backward` needs of the way there."""
        pictures = np.pad(pictures, self._edges)
        seen: Array = pictures.transpose(0, 2, 3, 1).astype(self._kind) / self._kind(255)
        layers = []
        for name, patch, step, _ in LOOKS:
            size = seen.shape
            view = np.lib.stride_tricks.sliding_window_view(seen, (patch, patch), (1, 2))
            cut = view[:, ::step, ::step].transpose(0, 1, 2, 4, 5, 3)
            flat = cut.reshape(-1, patch * patch * size[3])
            told = flat @ self.weights[name] + self.weights[f"{name}_0"]
            on = told > 0
            layers.append((flat, on, size, cut.shape))
            seen = (told * on).reshape(*cut.shape[:3], -1)
        flat = seen.reshape(len(seen), -1)
        hidden = flat @ self.weights["hidden"] + self.weights["hidden_0"]
        on = hidden > 0
        hidden = hidden * on
        scores = hidden @ self.weights["moves"] + self.weights["moves_0"]
        worth = (hidden @ self.weights["worth"] + self.weights["worth_0"])[:, 0]
        return scores, worth, (layers, flat, on, hidden, seen.shape[3])

    def _backward(self, way: Any, scores: Array, worth: Array) -> dict[str, Array]:
        """The slope of every weight, from those of the moves' scores and of the worth."""
        layers, flat, on, hidden, kinds = way
        worth = worth[:, None]
        out = {
            "moves": hidden.T @ scores,
            "moves_0": scores.sum(axis=0),
            "worth": hidden.T @ worth,
            "worth_0": worth.sum(axis=0),
        }
        back = (scores @ self.weights["moves"].T + worth @ self.weights["worth"].T) * on
        out["hidden"], out["hidden_0"] = flat.T @ back, back.sum(axis=0)
        back = (back @ self.weights["hidden"].T).reshape(-1, kinds)
        for (name, patch, step, _), layer in zip(reversed(LOOKS), reversed(layers), strict=True):
            flat, on, size, cut = layer
            back = back * on
            out[name], out[f"{name}_0"] = flat.T @ back, back.sum(axis=0)
            if name == LOOKS[0][0]:
                break
            spread = (back @ self.weights[name].T).reshape(cut)
            seen = np.zeros(size, self._kind)
            for r in range(patch):  # each patch gives back to the places it was cut from
                for c in range(patch):
                    rows, columns = (
                        slice(r, r + step * cut[1], step),
                        slice(c, c + step * cut[2], step),
                    )
                    seen[:, rows, columns] += spread[:, :, :, r, c]
            back = seen.reshape(-1, size[3])
        return out

    def _change(self, told: Mapping[str, Array]) -> None:
        """One step of Adam down ``told``, cut to ``STEEPEST`` all together."""
        steep = math.sqrt(sum(float((s * s).sum(dtype=np.float64)) for s in told.values()))
        share = min(1.0, STEEPEST / (steep + 1e-6))
        self._times += 1
        warm, warm_square = 1 - FADE**self._times, 1 - FADE_SQUARE**self._times
        for name, slope in told.items():
            slope = slope * share
            slow, square = self._slow[name], self._square[name]
            slow += (1 - FADE) * (slope - slow)
            square += (1 - FADE_SQUARE) * (slope * slope - square)
            step = slow / warm / (np.sqrt(square / warm_square) + TINY)
            self.weights[name] -= (LEARNING_RATE * step).astype(self._kind)

    def to_dict(self) -> dict[str, Any]:
        def pack(arrays: Mapping[str, Array]) -> dict[str, str]:
            return {
                n: base64.b64encode(a.astype("<f4").tobytes()).decode("ascii")
                for n, a in arrays.items()
            }

        return {
            "version": SCHEMA_VERSION,
            "rows": self._shape[0],
            "columns": self._shape[1],
            "moves": self._moves,
            "steps": self._steps,
            "times": self._times,
            "weights": pack(self.weights),
            "slow": pack(self._slow),
            "square": pack(self._square),
        }

    @classmethod
    def from_dict(cls, data: Any) -> Policy:
        if not isinstance(data, Mapping) or data.get("version") != SCHEMA_VERSION:
            raise ConfigurationError("This is not a saved network of this kind.")
        policy = cls((data.get("rows"), data.get("columns")), data.get("moves"))  # type: ignore[arg-type]
        policy._steps = _whole(data.get("steps"), 0, "The steps a saved network studied")
        policy._times = _whole(data.get("times"), 0, "The changes made to a saved network")
        for part, arrays in (
            ("weights", policy.weights),
            ("slow", policy._slow),
            ("square", policy._square),
        ):
            saved = data.get(part)
            if not isinstance(saved, Mapping) or saved.keys() != arrays.keys():
                raise ConfigurationError(f"The saved network's {part} are not all there.")
            for name, array in arrays.items():
                arrays[name] = _unpack(saved[name], array)
        return policy


def slopes(
    policy: Policy, pictures: Array, moves: Array, before: Array, gain: Array, due: Array
) -> dict[str, Array]:
    """Which way every weight makes a round's loss grow. The loss: moves that came to more
    than expected (``gain``) should be likelier than ``before``, as far as ``CLIP`` lets
    them; the worth should be what was ``due``; and the chances should stay spread."""
    scores, worth, way = policy._forward(pictures)
    count, rows = len(moves), np.arange(len(moves))
    logs = _logs(scores)
    chances = np.exp(logs)
    ratio = np.exp(logs[rows, moves] - before)
    # Past the limit, on the side the gain pushes to, there is no slope left.
    free = ratio * gain <= np.clip(ratio, 1 - CLIP, 1 + CLIP) * gain
    push = np.where(free, -ratio * gain, 0.0) / count
    slope = -chances * push[:, None]
    slope[rows, moves] += push
    spread = -(chances * logs).sum(axis=1, keepdims=True)
    slope += WANDER * chances * (logs + spread) / count
    kind = scores.dtype
    return policy._backward(way, slope.astype(kind), ((worth - due) / count).astype(kind))


def _unpack(text: object, like: Array) -> Array:
    try:
        raw = base64.b64decode(text, validate=True)  # type: ignore[arg-type]
    except (TypeError, ValueError, binascii.Error) as exc:
        raise ConfigurationError("A saved network's numbers can't be read.") from exc
    if len(raw) != 4 * like.size:
        raise ConfigurationError("A saved network's numbers are not as many as they should be.")
    out = np.frombuffer(raw, "<f4").reshape(like.shape).astype(like.dtype)
    if not np.isfinite(out).all():
        raise ConfigurationError("A saved network holds a number that is not finite.")
    return out


__all__ = [
    "BATCH",
    "CLIP",
    "GAMMA",
    "ROUNDS",
    "SEEN",
    "TRACE",
    "WANDER",
    "Pick",
    "Played",
    "Policy",
    "advantages",
    "slopes",
]
