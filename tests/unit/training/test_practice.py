"""From play to rounds of study (T-1261)."""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError, Frame
from retro_ai_lab.learning.policy import SEEN, Policy
from retro_ai_lab.training import practice as module
from retro_ai_lab.training.practice import CELLS, Practice, grey


def screen(value: int = 0, height: int = 60, width: int = 64, channels: int = 3) -> Frame:
    return Frame(width, height, channels, bytes([value]) * (height * width * channels))


def drawn(pixels: np.ndarray) -> Frame:
    height, width, channels = pixels.shape
    return Frame(width, height, channels, pixels.astype(np.uint8).tobytes())


@pytest.mark.parametrize(
    ("height", "width", "shape"),
    [
        (224, 256, (74, 85)),  # NES, as BizHawk shows it
        (240, 256, (80, 85)),
        (224, 320, (56, 80)),  # Mega Drive
        (144, 160, (72, 80)),  # Game Boy
        (60, 64, (60, 64)),
    ],
)
def test_the_picture_is_as_fine_as_the_cells_allow(height, width, shape) -> None:
    picture = grey(screen(9, height, width))
    assert picture.shape == shape
    assert picture.size <= CELLS
    assert picture.dtype == np.uint8


def test_a_cell_is_the_mean_brightness_of_its_square() -> None:
    pixels = np.zeros((224, 320, 3), int)
    pixels[4:8, 8:12] = (255, 255, 255)
    pixels[8:10, 8:12] = (200, 200, 200)  # half of the cell below
    picture = grey(drawn(pixels))
    assert picture[1, 2] in (254, 255)
    assert picture[2, 2] in (99, 100)
    assert picture.sum() == int(picture[1, 2]) + int(picture[2, 2])


def test_colours_of_one_brightness_on_average_can_be_told_apart() -> None:
    red, blue = np.zeros((60, 64, 3), int), np.zeros((60, 64, 3), int)
    red[..., 0], blue[..., 2] = 200, 200
    assert grey(drawn(red))[0, 0] != grey(drawn(blue))[0, 0]


@pytest.mark.parametrize("channels", [1, 4])
def test_screens_without_three_colours_are_seen_too(channels) -> None:
    pixels = np.full((60, 64, channels), 120)
    if channels == 4:
        pixels[..., 3] = 255  # see-through or not is nothing it sees
    assert abs(int(grey(drawn(pixels))[0, 0]) - 120) <= 1


def test_how_see_through_a_screen_is_makes_no_difference() -> None:
    pixels = np.zeros((60, 64, 4), int)
    pixels[..., 1], pixels[..., 3] = 200, 90
    assert np.array_equal(grey(drawn(pixels)), grey(drawn(pixels[..., :3])))


def test_a_very_large_screen_is_seen_as_bright_as_it_is() -> None:
    picture = grey(screen(255, 1440, 1600))
    assert picture.size <= CELLS
    assert picture.min() >= 254


class Spy:
    """Stands in for the network: keeps what it is shown and told to study."""

    def __init__(self, moves: int = 3) -> None:
        self.real = Policy((60, 64), moves, seed=0)
        self.shape, self.moves = self.real.shape, moves
        self.seen: list[np.ndarray] = []
        self.studied: list = []
        self.events: list[str] = []

    def choose(self, picture, dice):
        self.seen.append(picture.copy())
        self.events.append("choose")
        return self.real.choose(picture, dice)

    def study(self, played, dice) -> None:
        self.studied.append(played)
        self.events.append("study")


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(module, "ROUND", 4)


def play(practice: Practice, values, **told) -> list[int]:
    moves = []
    for value in values:
        moves.append(practice.choose(screen(value)))
        practice.told(**{"rose": False, "lost": False, **told})
    return moves


def test_it_sees_the_last_four_pictures_the_latest_last() -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [10, 20, 30, 40, 50])
    stacks = [[int(p[0, 0]) for p in seen] for seen in spy.seen]
    assert stacks == [
        [10, 10, 10, 10],
        [10, 10, 10, 20],
        [10, 10, 20, 30],
        [10, 20, 30, 40],
        [20, 30, 40, 50],
    ]
    practice.begin_go()
    play(practice, [60])
    assert [int(p[0, 0]) for p in spy.seen[-1]] == [60] * SEEN


def test_it_studies_after_a_round_before_the_next_choice(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [1, 2, 3, 4])
    assert spy.studied == []  # what follows the last step isn't seen yet
    play(practice, [5])
    # It looks at the new moment for what follows, studies, and then chooses.
    assert spy.events == ["choose"] * 5 + ["study", "choose"]
    played = spy.studied[0]
    assert played.moves.shape == (1, 4)
    assert [int(p[-1, 0, 0]) for p in played.pictures[0]] == [1, 2, 3, 4]
    follows = spy.real.look(spy.seen[4][None])[1][0]
    assert played.after == pytest.approx([follows])


def test_a_round_holds_what_was_chosen_and_what_came_of_it(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=3)
    practice.begin_go()
    moves = []
    for i, told in enumerate(
        ({"rose": True}, {"rose": True, "lost": True}, {}, {"rose": False, "lost": False})
    ):
        moves.append(practice.choose(screen(i)))
        practice.told(**{"rose": False, "lost": False, **told})
    practice.choose(screen(9))
    played = spy.studied[0]
    assert played.moves[0].tolist() == moves
    assert played.pay[0].tolist() == [1, 1, 0, 0]
    assert played.ended[0].tolist() == [False, True, False, False]
    logs, worth = spy.real.look(played.pictures[0])
    assert played.chances[0] == pytest.approx(logs[np.arange(4), moves], abs=1e-5)
    assert played.worth[0] == pytest.approx(worth, abs=1e-5)


def test_rounds_do_not_share_steps(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, range(1, 10))
    seen = [[int(p[-1, 0, 0]) for p in played.pictures[0]] for played in spy.studied]
    assert seen == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_the_end_of_a_go_ends_the_sum_and_not_the_round(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [1, 2])
    practice.begin_go()
    play(practice, [3, 4, 5])
    assert spy.studied[0].ended[0].tolist() == [False, True, False, False]


def test_a_round_that_ends_with_a_go_counts_nothing_after_it(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [1, 2, 3, 4])
    practice.begin_go()
    play(practice, [5])
    assert spy.studied[0].ended[0].tolist() == [False, False, False, True]


def test_steps_somebody_else_chose_are_seen_and_not_studied(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [1, 2])
    for value in (100, 101, 102):
        practice.shown(screen(value))
        practice.told(rose=True, lost=False)  # not its doing
    play(practice, [3, 4, 5])
    played = spy.studied[0]
    assert [int(p[-1, 0, 0]) for p in played.pictures[0]] == [1, 2, 3, 4]
    assert played.pay[0].tolist() == [0, 0, 0, 0]
    assert [int(p[0, 0]) for p in played.pictures[0, 2]] == [100, 101, 102, 3]


def test_a_life_lost_on_somebody_elses_step_ends_the_sum_too(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [1, 2])
    practice.shown(screen(100))
    practice.told(rose=False, lost=True)
    play(practice, [3, 4, 5])
    assert spy.studied[0].ended[0].tolist() == [False, True, False, False]


def test_without_learning_nothing_is_studied_and_the_play_is_the_same(short) -> None:
    learning, playing = Policy((60, 64), 3, seed=0), Policy((60, 64), 3, seed=0)
    one, other = Practice(learning, seed=5), Practice(playing, seed=5, learns=False)
    for practice in (one, other):
        practice.begin_go()
    assert play(one, [1, 2, 3, 4]) == play(other, [1, 2, 3, 4])
    play(one, [5])
    play(other, [5])
    assert learning.steps == 4
    assert playing.steps == 0


def test_a_step_told_twice_or_never_chosen_is_refused() -> None:
    practice = Practice(Spy(), seed=0)
    practice.begin_go()
    with pytest.raises(ConfigurationError):
        practice.told(rose=False, lost=False)
    play(practice, [1])
    with pytest.raises(ConfigurationError):
        practice.told(rose=False, lost=False)


def test_a_choice_never_told_is_left_out(short) -> None:
    """The link dropped, or the go was given up, in the middle of a step."""
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [1, 2])
    practice.choose(screen(77))
    practice.begin_go()
    play(practice, [3, 4, 5])
    assert [int(p[-1, 0, 0]) for p in spy.studied[0].pictures[0]] == [1, 2, 3, 4]


def test_a_choice_that_was_not_played_is_not_studied(short) -> None:
    spy = Spy()
    practice = Practice(spy, seed=0)
    practice.begin_go()
    play(practice, [1, 2])
    practice.choose(screen(77))
    practice.shown(screen(78))  # something else took the step over
    practice.told(rose=True, lost=False)
    play(practice, [3, 4, 5])
    assert [int(p[-1, 0, 0]) for p in spy.studied[0].pictures[0]] == [1, 2, 3, 4]
    assert spy.studied[0].pay[0].tolist() == [0, 0, 0, 0]


def test_a_screen_the_network_was_not_made_for_is_refused() -> None:
    practice = Practice(Spy(), seed=0)
    practice.begin_go()
    play(practice, [1])
    with pytest.raises(ConfigurationError, match="60 by 64"):
        practice.choose(screen(1, 48, 64))


def test_steps_waiting_are_told() -> None:
    practice = Practice(Spy(), seed=0)
    practice.begin_go()
    assert practice.waiting == 0
    play(practice, [1, 2, 3])
    assert practice.waiting == 3


def test_it_learns_to_go_to_the_light(monkeypatch) -> None:
    """A made game: the light is on the left or the right; a step to it scores."""
    monkeypatch.setattr(module, "ROUND", 64)
    policy = Policy((40, 40), 3, seed=1)
    practice, dice = Practice(policy, seed=1), np.random.default_rng(1)

    def lit(side: int) -> Frame:
        pixels = np.zeros((40, 40, 3), int)
        pixels[8:30, 3 + 20 * side : 17 + 20 * side] = 230
        return drawn(pixels)

    def scored(steps: int) -> float:
        rises = 0
        for _ in range(steps):
            side = int(dice.integers(2))
            for _ in range(SEEN - 1):
                practice.shown(lit(side))
                practice.told(rose=False, lost=False)
            rose = practice.choose(lit(side)) == side + 1
            practice.told(rose=rose, lost=False)
            rises += rose
        return rises / steps

    practice.begin_go()
    assert scored(100) < 0.6
    scored(1200)
    assert scored(200) > 0.7
