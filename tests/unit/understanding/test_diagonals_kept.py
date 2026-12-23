"""T-1206: a "no diagonals" saved by an older check is asked again.

On the stage 4 check (T-1200) the diagonal check saved Smash T.V. as having no
diagonals, which is wrong, and with "no" saved a game is never asked again. A saved
"no" from before T-1206 is read as not yet known; a saved "yes" is kept.
"""

from __future__ import annotations

from retro_ai_lab.understanding.knowledge import DIAGONALS_CHECK, Knowledge


def saved(diagonals: bool | None, check: int | None) -> Knowledge:
    data = Knowledge("g").to_dict()
    data["diagonals"] = diagonals
    if check is None:
        data.pop("diagonals_check", None)
    else:
        data["diagonals_check"] = check
    return Knowledge.from_dict(data)


def test_the_figure() -> None:
    assert DIAGONALS_CHECK == 3


def test_an_old_no_is_asked_again() -> None:
    assert saved(False, None).diagonals is None
    assert saved(False, 1).diagonals is None
    assert saved(False, 2).diagonals is None  # T-1209


def test_an_old_yes_is_kept() -> None:
    assert saved(True, None).diagonals is True


def test_an_answer_saved_now_is_kept() -> None:
    k = Knowledge("g")
    k.diagonals = False
    data = k.to_dict()
    assert data["diagonals_check"] == DIAGONALS_CHECK
    assert Knowledge.from_dict(data).diagonals is False
    k.diagonals = True
    assert Knowledge.from_dict(k.to_dict()).diagonals is True
    k.diagonals = None
    assert Knowledge.from_dict(k.to_dict()).diagonals is None
