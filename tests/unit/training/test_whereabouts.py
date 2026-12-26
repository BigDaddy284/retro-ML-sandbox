"""T-1240: the AI finds out during play whether what it goes by is itself.

It learns its colours where the goes start, and what comes later may wear them too: its
box then lies on an enemy. A moment played with one way held, with the opposite and with
nothing held shows where it is, whatever else goes by. The made-up game here has a
player drawn in two colours and a crowd that wears one of them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError, Frame
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT, SCREEN_HEIGHT, SCREEN_WIDTH
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.observation.signature import ColourSignature
from retro_ai_lab.training import episode, whereabouts
from retro_ai_lab.training import service as service_module
from retro_ai_lab.training.episode import (
    HELD_AT,
    NOW_SLOT,
    WHERE_EVERY,
    WHERE_LATER,
    WHERE_WAIT_MOST,
)
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.training.whereabouts import ENOUGH, HOLD, KEPT, Whereabouts, opposites
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.training import test_diagonal_moves as saving
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_diagonals_asked import SKY, H, Mover, Moves, W, X, Y, seen, walks
from tests.unit.training.test_fire_answers import a_go
from tests.unit.training.test_held_asked import go, play
from tests.unit.training.test_last_chance_in_a_go import LOG, said
from tests.unit.training.test_trial import SPOT, Hopper

hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)
lab = going_back.lab  # the practice game behind the real services (pytest fixture)
service_lab = saving.lab  # the training service with its stores (pytest fixture)

GREEN = (0, 82, 0)  # the player's legs and arms, and every enemy
BLUE = (66, 64, 254)  # the player's shirt, and nobody else's
SIDEWAYS = ("left", "right")
UPDOWN = ("up", "down")


def packed(colour: tuple[int, int, int]) -> int:
    r, g, b = colour
    return (r << 16) | (g << 8) | b


def draw_player(px: np.ndarray, x: int, y: int) -> None:
    """10 by 15: green, with 4 rows of blue across its middle, 3 down from the top."""
    px[y : y + H, x : x + W] = GREEN
    px[y + 3 : y + 7, x + 1 : x + W - 1] = BLUE


class Crowded(Mover):
    """The made-up walker among a crowd in its own green. The crowd walks by itself, or
    ``after`` the player."""

    def __init__(self, moves: Moves = walks, *, crowd: int = 6, after: bool = False) -> None:
        # None within reach of the player at (120, 100) while the question is asked.
        away = [(20, 20), (50, 160), (180, 30), (210, 150), (30, 90), (200, 90)]
        super().__init__(moves)
        self.after = after
        self.crowd = away[:crowd]
        self.kept: dict[bytes, list[tuple[int, int]]] = {}
        self.scrolls = False

    def step(self, pressed: Iterable[str] = ()) -> None:
        super().step(pressed)
        px, py = self.place
        moved = []
        for i, (x, y) in enumerate(self.crowd):
            if self.after:
                slow = self._u16(LAYOUT.frame) % 4 == 0
                dx, dy = int(np.sign(px - x)) * slow, int(np.sign(py - y)) * slow
            else:
                dx, dy = 1 - 2 * (i % 2), 0
            moved.append(((x + dx) % (SCREEN_WIDTH - 24), (y + dy) % (SCREEN_HEIGHT - 32)))
        self.crowd = moved

    def snapshot(self) -> bytes:
        saved = super().snapshot()
        self.kept[saved] = list(self.crowd)
        return saved

    def restore(self, snapshot: bytes) -> None:
        super().restore(snapshot)
        self.crowd = list(self.kept[snapshot])

    def render(self) -> Frame:
        plain = super().render()
        px = np.empty((SCREEN_HEIGHT, SCREEN_WIDTH, 3), np.uint8)
        px[:] = SKY
        if self.scrolls:  # stripes that slide as the player walks
            px[:, (np.arange(SCREEN_WIDTH) + self.place[0]) % 20 < 10] = (90, 90, 90)
        for x, y in self.crowd:
            px[y : y + 18, x : x + 12] = GREEN
        if not self.hidden:
            draw_player(px, *self.place)
        return Frame(SCREEN_WIDTH, SCREEN_HEIGHT, 3, px.tobytes(), number=plain.number)


def put(hopper: Hopper, game: Mover) -> Mover:
    hopper.adapter._game = game
    hopper.game = game
    hopper.adapter.save_state(SPOT)
    return game


def ask(hopper: Hopper, pair: tuple[str, str] = SIDEWAYS) -> whereabouts.Answer | None:
    return whereabouts.whereabouts(hopper.connection, SPOT, pair)


# What the AI learned in an empty room: mostly the green, and too big a box, as on the
# real game. One of the crowd has more of the green than the player has of both.
OLD = ColourSignature(((packed(GREEN), 118), (packed(BLUE), 32)), 17, 30)


# ------------------------------------------------------------ the question


@pytest.mark.parametrize("after", [False, True])
def test_the_player_is_where_the_plays_differ(hopper: Hopper, after: bool) -> None:
    game = put(hopper, Crowded(after=after))
    before = game.snapshot()
    said_ = ask(hopper)
    assert said_ is not None and len(said_) == 2
    (_, left), (_, right) = said_
    assert HOLD == 16  # a pixel a frame: wider apart than the player is
    assert left == (120 - HOLD, 100, W, H) and right == (120 + HOLD, 100, W, H)
    assert game.snapshot() == before and hopper.adapter._game is game  # put back
    (_, up), (_, down) = ask(hopper, UPDOWN) or ()
    assert up == (120, 100 - HOLD, W, H) and down == (120, 100 + HOLD, W, H)


def test_each_answer_is_a_picture_and_the_place_in_it(hopper: Hopper) -> None:
    put(hopper, Crowded())
    for picture, (x, y, w, h) in ask(hopper) or ():
        px = np.frombuffer(picture.pixels, np.uint8).reshape(SCREEN_HEIGHT, SCREEN_WIDTH, 3)
        assert np.count_nonzero((px[y : y + h, x : x + w] == BLUE).all(axis=2)) == 32


def sliding(game: Crowded) -> Crowded:
    game.scrolls = True
    return game


def moves(**ways: tuple[int, int]) -> Moves:
    return lambda held: next((ways[w] for w in ways if w in held), (0, 0))


@pytest.mark.parametrize(
    "game",
    [
        lambda: Crowded(lambda held: (0, 0)),  # nothing answers
        lambda: Crowded(moves(right=(1, 0))),  # a wall on the left
        lambda: Crowded(moves(left=(1, 0), right=(-1, 0))),  # the other way about: no player
        lambda: Crowded(moves(left=(-1, -1), right=(1, 1))),  # not across alone
        lambda: sliding(Crowded()),
    ],
)
def test_what_tells_nothing(hopper: Hopper, game: Callable[[], Mover]) -> None:
    put(hopper, game())
    assert ask(hopper) == ()


class Follower(Crowded):
    """Something small goes where the player goes."""

    def render(self) -> Frame:
        plain = super().render()
        px = np.frombuffer(plain.pixels, np.uint8).reshape(SCREEN_HEIGHT, SCREEN_WIDTH, 3).copy()
        x, y = self.place
        px[y - 20 : y - 15, x : x + 6] = BLUE
        return replace(plain, pixels=px.tobytes())


def test_of_two_that_answer_the_much_bigger_is_the_player(hopper: Hopper) -> None:
    put(hopper, Follower(crowd=0))
    assert [box for _, box in ask(hopper) or ()] == [(104, 100, W, H), (136, 100, W, H)]


class Twins(Crowded):
    """Two of them answer to the pad alike."""

    def render(self) -> Frame:
        plain = super().render()
        px = np.frombuffer(plain.pixels, np.uint8).reshape(SCREEN_HEIGHT, SCREEN_WIDTH, 3).copy()
        x, y = self.place
        draw_player(px, x, y + 60)
        return replace(plain, pixels=px.tobytes())


def test_two_that_answer_alike_tell_nothing(hopper: Hopper) -> None:
    put(hopper, Twins(crowd=0))
    assert ask(hopper) == ()


def test_the_pad_is_let_go_and_a_lost_link_is_said(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(hopper, Crowded())
    let_go: list[object] = []
    real = hopper.adapter.set_input
    monkeypatch.setattr(hopper.adapter, "set_input", lambda b: (let_go.append(b), real(b))[1])
    assert ask(hopper)
    assert let_go[-1] == ()

    def broken(*a: object, **kw: object) -> object:
        raise EmulatorError("gone")

    monkeypatch.setattr(hopper.adapter, "step", broken)
    assert ask(hopper) is None


def test_bad_questions_are_refused(hopper: Hopper) -> None:
    for pair in (("left", "up"), ("right", "left"), ("a", "b"), ("left",)):
        with pytest.raises(ConfigurationError):
            ask(hopper, pair)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        whereabouts.whereabouts(hopper.connection, "", SIDEWAYS)


def test_the_pairs_are_those_the_moves_hold() -> None:
    assert opposites(ActionSpace.from_buttons(["up", "down", "left", "right", "a"])) == (
        SIDEWAYS,
        UPDOWN,
    )
    assert opposites(ActionSpace.from_buttons(["left", "right", "up"])) == (SIDEWAYS,)
    assert opposites(ActionSpace.from_buttons(["left", "a"])) == ()


# ------------------------------------------------------------ the count, and the choice


def picture(at: tuple[int, int], crowd: Iterable[tuple[int, int]] = ()) -> Frame:
    game = Crowded(crowd=0)
    game.crowd = list(crowd)
    game._ram[X], game._ram[Y] = at
    return game.render()


def moment(i: int, *, crowd: bool = True) -> whereabouts.Answer:
    """The two pictures of one moment."""
    out = []
    for at in ((30 + 9 * i, 100), (60 + 9 * i, 100)):
        others = [(200, 20)] if crowd else []
        out.append((picture(at, others), (*at, W, H)))
    return (out[0], out[1])


def asked(moments: int, *, crowd: bool = True) -> Whereabouts:
    where = Whereabouts()
    for i in range(moments):
        where.told(moment(i, crowd=crowd))
    return where


def test_looks_that_others_wear_give_way_to_its_own() -> None:
    where = asked(ENOUGH)
    assert where.enough and where.pictures == 2 * ENOUGH
    assert where.right(OLD) == 0
    new = where.better(OLD)
    assert new is not None
    assert dict(new.colours) == {packed(BLUE): 32}
    assert where.right(new) == 2 * ENOUGH
    # Found by its shirt, it is its whole body.
    frame = picture((77, 88), [(200, 20)])
    assert new.find(frame) == (77, 88, W, H)
    assert ColourSignature.from_dict(new.to_dict()) == new


def test_the_body_is_kept_on_the_screen() -> None:
    new = asked(ENOUGH).better(OLD)
    assert new is not None
    shirt = replace(new, body=None)
    x, y, w, h = shirt.find(picture((77, 88))) or (0, 0, 0, 0)
    assert (x, y, w, h) == (78, 91, 8, 4)
    # The top row of the screen cuts its head off.
    px = np.empty((SCREEN_HEIGHT, SCREEN_WIDTH, 3), np.uint8)
    px[:] = SKY
    px[0:4, 1:9] = BLUE
    cut = Frame(SCREEN_WIDTH, SCREEN_HEIGHT, 3, px.tobytes())
    assert new.find(cut) == (0, 0, W, H - 3)
    # And the bottom row its legs.
    low = picture((77, SCREEN_HEIGHT - H))
    rows = low.pixels[: 3 * SCREEN_WIDTH * 5]
    assert new.find(replace(low, pixels=rows + low.pixels[: -len(rows)])) == (77, 230, W, 10)


def test_looks_that_lie_on_the_player_are_kept() -> None:
    where = asked(ENOUGH, crowd=False)
    assert where.right(OLD) == 2 * ENOUGH
    assert where.better(OLD) is None
    shirt = ColourSignature(((packed(BLUE), 32),), 8, 4)
    assert asked(ENOUGH).better(shirt) is None


def test_nothing_is_said_before_enough_moments() -> None:
    where = asked(ENOUGH - 1)
    assert not where.enough and where.better(OLD) is None
    where.told(())  # told nothing: no picture
    assert not where.enough and where.better(OLD) is None
    where.told(moment(ENOUGH))
    assert where.enough and where.better(OLD) is not None


def test_where_nothing_new_was_told_nothing_is_worked_out_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    where = asked(ENOUGH)
    assert where.better(OLD) is not None
    monkeypatch.setattr(whereabouts, "_learnt", None)  # not called
    assert where.better(OLD) is None
    where.told(())
    assert where.better(OLD) is None


def test_new_looks_no_better_change_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    where = asked(ENOUGH)
    monkeypatch.setattr(whereabouts, "_learnt", lambda samples, own: OLD)
    assert where.better(replace(OLD, height=29)) is None


def test_no_looks_of_its_own_change_nothing() -> None:
    """The crowd wears all it wears: no colours tell it apart."""
    where = Whereabouts()
    for i in range(ENOUGH):
        out = []
        for frame, box in moment(i):
            px = np.frombuffer(frame.pixels, np.uint8).reshape(SCREEN_HEIGHT, SCREEN_WIDTH, 3)
            blue = (px == BLUE).all(axis=2)
            px = px.copy()
            px[blue] = GREEN
            out.append((replace(frame, pixels=px.tobytes()), box))
        where.told((out[0], out[1]))
    assert where.better(OLD) is None


def test_the_last_moments_are_kept() -> None:
    where = asked(KEPT + 3)
    assert where.pictures == 2 * KEPT
    # Nearly right is right enough: three quarters. Under that, looks learned from
    # pictures of which most show no crowd still leave out what the crowd wears.
    mixed = Whereabouts()
    for i in range(8):
        mixed.told(moment(i, crowd=i < 2))
    assert mixed.right(OLD) == 12 and mixed.better(OLD) is None
    mixed.told(moment(9))
    new = mixed.better(OLD)
    assert mixed.right(OLD) == 12 and new is not None and mixed.right(new) == 18


# ------------------------------------------------------------ the finding and the watch


def finding(looks: ColourSignature, *, checked: bool = False) -> PlayerFinding:
    dirs = frozenset({"up", "down", "left", "right"})
    return PlayerFinding(None, (125, 107), dirs, 4, Confidence.HIGH, looks, checked=checked)


def test_the_watch_goes_by_the_whole_body() -> None:
    new = asked(ENOUGH).better(OLD)
    assert new is not None
    watch = ScreenWatch(finding(new))
    watch.look(picture((77, 88), [(100, 80)]))
    assert watch.me == (77, 88, W, H) and watch.like_itself


def test_checked_looks_are_saved_and_an_older_record_reads_as_before() -> None:
    new = asked(ENOUGH).better(OLD)
    assert new is not None
    kept = finding(new, checked=True)
    assert PlayerFinding.from_dict(kept.to_dict()) == kept
    old = finding(OLD).to_dict()
    assert "checked" not in old and "body" not in old["colours"]
    assert not PlayerFinding.from_dict(old).checked
    with pytest.raises(ConfigurationError, match="checked"):
        PlayerFinding.from_dict({**old, "checked": 1})
    for body in ([1, 2, 3], [0, 0, 0, 5], ["a", 0, 1, 1], 3):
        with pytest.raises(ConfigurationError):
            ColourSignature.from_dict({**OLD.to_dict(), "body": body})


# ------------------------------------------------------------ the go


class Asked:
    """Stands before the question in the runner."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        lab: going_back.Lab,
        *answers: whereabouts.Answer | None,
    ) -> None:
        self.real, self.lab, self.answers = episode.whereabouts, lab, list(answers)
        self.calls: list[tuple[str, str]] = []
        monkeypatch.setattr(episode, "whereabouts", self)

    def __call__(
        self, connection: object, slot: str, pair: tuple[str, str]
    ) -> whereabouts.Answer | None:
        assert connection is self.lab.connection and slot == NOW_SLOT
        self.calls.append(pair)
        assert self.real(connection, slot, pair) is not None  # type: ignore[arg-type]
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def standing(lab: going_back.Lab, where: Whereabouts | None, steps: int) -> episode.EpisodeRunner:
    r = go(lab, None, watch=seen(lab), where=where, max_steps=1000)
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * steps)
    return r


def times(r: episode.EpisodeRunner, lab: going_back.Lab, asked: Asked, steps: int) -> list[int]:
    at = []
    for i in range(steps):
        was = len(asked.calls)
        play(r, lab, 1)
        if len(asked.calls) != was:
            at.append(i)
    return at


def test_a_go_asks_every_sixty_steps_until_enough_and_then_seldom(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab.teach()
    assert (HELD_AT, WHERE_EVERY, WHERE_LATER, WHERE_WAIT_MOST) == (60, 60, 600, 960)
    plain = play(standing(lab, None, 200), lab, 190)
    asked_ = Asked(monkeypatch, lab, moment(1))
    where = Whereabouts()
    with caplog.at_level(logging.INFO, logger=LOG):
        r = standing(lab, where, 200)
        played = play(r, lab, 190)
    assert played == plain  # the game was put back each time
    assert asked_.calls == [SIDEWAYS, UPDOWN, SIDEWAYS] and where.pictures == 6
    lines = [m for m in said(caplog) if "where it is" in m]
    assert lines[0] == (
        "The AI asked the game where it is, with left held and with right: "
        "at (44, 107) and (74, 107), 10 by 15 pixels."
    )
    where = asked(ENOUGH - 1)
    r = standing(lab, where, 800)
    assert times(r, lab, asked_, 700) == [HELD_AT, HELD_AT + WHERE_LATER]


def test_after_one_that_told_nothing_it_waits_twice_as_long(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab.teach()
    asked_ = Asked(monkeypatch, lab, (), (), moment(1), ())
    r = standing(lab, Whereabouts(), 700)
    with caplog.at_level(logging.INFO, logger=LOG):
        assert times(r, lab, asked_, 600) == [60, 180, 420, 480]
    lines = [m for m in said(caplog) if "where it is" in m]
    assert lines[0].endswith("with left held and with right: it could not be told here.")


def test_nothing_is_asked_without_a_watch_or_opposite_ways(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.teach()
    asked_ = Asked(monkeypatch, lab, moment(1))
    play(go(lab, None, where=Whereabouts()), lab, HELD_AT + 1)
    assert asked_.calls == []
    monkeypatch.setattr(episode, "opposites", lambda space: ())
    play(standing(lab, Whereabouts(), 100), lab, HELD_AT + 1)
    assert asked_.calls == []
    with pytest.raises(ConfigurationError, match="where"):
        lab.runner(where=3)


def test_a_lost_link_while_asking_ends_the_go(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.teach()
    Asked(monkeypatch, lab, None)
    r = standing(lab, Whereabouts(), 100)
    play(r, lab, HELD_AT)
    assert not r.step()


# ------------------------------------------------------------ the service


def test_new_looks_are_taken_kept_and_outlast_the_start(
    service_lab: saving.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab = service_lab
    k = saving.first_connect(lab)
    k.player = finding(OLD)
    monkeypatch.setattr(service_module, "find_player_in_game", lambda *a, **kw: None)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t._runner is not None and t._runner._where is t._where  # its goes ask
    first = t._watch
    assert first is not None and first.player.colours == OLD
    for i in range(ENOUGH):
        t._where.told(moment(i))
    with caplog.at_level(logging.INFO, logger=saving.SERVICE):
        a_go(t)
    assert k.player.checked and k.player.colours is not None
    assert dict(k.player.colours.colours) == {packed(BLUE): 32}
    assert k.player.buttons == {"up", "down", "left", "right"}
    lines = [r.getMessage() for r in caplog.records if "went by" in r.getMessage()]
    assert lines == [
        "What the AI went by was not itself: it lay on the player on 0 of 12 pictures. From "
        "those it knows itself by 1 colour of its own, 8 by 4 pixels, found on it on 12."
    ]
    while t.episodes < 2 and t._watch is first:
        assert t.step()
    assert t._watch is not first and t._watch is not None and t._watch.player == k.player
    # Found again at a start in an empty room, it keeps the looks that were checked.
    again = PlayerFinding("thing-1", (9, 9), frozenset({"left", "up"}), 6, Confidence.MEDIUM, OLD)
    t._know_itself(again)
    assert k.player.colours == t._watch.player.colours and k.player.checked
    assert k.player.start == (9, 9) and k.player.kind == "thing-1"


def test_looks_not_checked_are_replaced_at_the_start_as_before(
    service_lab: saving.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = service_lab
    k = saving.first_connect(lab)
    shirt = ColourSignature(((packed(BLUE), 32),), 8, 4)
    k.player = finding(shirt)
    again = finding(OLD)
    lab.training._know_itself(again)
    assert k.player == again


def test_another_game_starts_its_own_count(service_lab: saving.Lab) -> None:
    lab = service_lab
    saving.first_connect(lab)
    lab.training._where.told(moment(1))
    lab.connection.disconnect()
    lab.connection.connect("fake", seed=3)
    assert lab.training._where.pictures == 0


def test_a_new_go_asks_from_the_same_step_and_waits_as_long_again(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.teach()
    asked_ = Asked(monkeypatch, lab, (), moment(1))
    r = standing(lab, Whereabouts(), 200)
    assert times(r, lab, asked_, 70) == [60]
    assert (r._where_from, r._where_wait) == (180, 120)
    r.finish(ended_by="stopped")
    r.begin()
    assert (r._where_from, r._where_wait) == (HELD_AT, WHERE_EVERY)
