"""T-1095: the app shows the guesses the AI acts on, not all of them.

Boss, 2 Dec (Smash T.V., 128 KB of memory): "it had over 12000 addresses it was
unsure of and suggesting i check". The summary counted every guess the AI was
not sure of as one that "could use your help", and the list had a row for each.
The AI acts on the best few of each kind; the rest it only watches, and nobody
was ever meant to check them.
"""

from __future__ import annotations

import pytest
from pytestqt.qtbot import QtBot

from retro_ai_lab.services import DiscoveryService
from retro_ai_lab.ui.context import AppContext
from retro_ai_lab.ui.discovery_panel import EVERY_LABEL, DiscoveryPanel
from retro_ai_lab.understanding import Evidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.knowledge import BELIEVED_PER_KIND

MANY = 3000
WEAK = [Evidence("test", "", 1.0)]
STRONG = [Evidence("test", "", 4.0)]


@pytest.fixture
def context() -> AppContext:
    ctx = AppContext()
    ctx.discovery = DiscoveryService(
        ctx.connection, ctx.observation, ctx.bus, review_every=10**9, experiment_every=None
    )
    return ctx


@pytest.fixture
def panel(qtbot: QtBot, context: AppContext) -> DiscoveryPanel:
    p = DiscoveryPanel(context)
    qtbot.addWidget(p)
    p.show()
    return p


def _plant(context: AppContext, panel: DiscoveryPanel, count: int = MANY) -> list[Variable]:
    """``count`` progress guesses the game never gave: the first 16 the stronger."""
    context.connection.connect("fake", seed=2)
    k = _k(context)
    assert len(k) == 0
    planted = [
        k.propose(
            "ram",
            10_000 + i,
            kind=VariableKind.PROGRESS,
            evidence=STRONG if i < BELIEVED_PER_KIND else WEAK,
        )
        for i in range(count)
    ]
    panel.refresh()
    return planted


def _k(context: AppContext) -> Knowledge:
    k = context.discovery.knowledge
    assert k is not None
    return k


def test_the_summary_says_what_it_acts_on_and_asks_for_no_help(
    panel: DiscoveryPanel, context: AppContext
) -> None:
    context.connection.connect("fake", seed=2)
    assert context.discovery.summary().startswith("Watching 0 values.")
    context.connection.disconnect()
    _plant(context, panel)
    line = context.discovery.summary()
    assert line.startswith("Watching 3,000 values; the AI acts on its best 16.")
    assert "help" not in line and "sure" not in line
    assert panel.summary_text == line
    # A rejected guess is not watched, and one alone is acted on.
    context.connection.disconnect()
    one = _plant(context, panel, 1)
    assert context.discovery.summary().startswith("Watching 1 value; the AI acts on it.")
    _k(context).reject(one[0].id)
    assert context.discovery.summary().startswith("Watching 0 values.")


def test_the_list_shows_what_the_ai_acts_on_until_the_box_is_ticked(
    panel: DiscoveryPanel, context: AppContext
) -> None:
    planted = _plant(context, panel)
    acted = tuple(v.id for v in planted[:BELIEVED_PER_KIND])
    assert not panel.shows_every_guess
    assert panel.visible_ids() == acted
    assert len(panel.variable_ids()) == MANY  # the rows are there, not shown
    assert panel.every_text == f"{EVERY_LABEL} (3,000)"
    panel.show_every_guess(True)
    assert len(panel.visible_ids()) == MANY
    panel.show_every_guess(False)
    assert panel.visible_ids() == acted


def test_what_a_person_had_a_say_in_is_shown(panel: DiscoveryPanel, context: AppContext) -> None:
    planted = _plant(context, panel)
    k = _k(context)
    named, yes, no = planted[100], planted[200], planted[300]
    k.correct(named.id, name="Door")
    k.confirm(yes.id)
    k.reject(no.id)
    panel.refresh()
    shown = set(panel.visible_ids())
    assert {named.id, yes.id, no.id} <= shown
    # Exactly those and the guesses acted on (a person's yes and name take seats of
    # the 16; a rejected guess has none and is shown beside them).
    seated = {v.id for v in k.believed()}
    assert len(seated) == BELIEVED_PER_KIND and no.id not in seated
    assert shown == seated | {named.id, yes.id, no.id}
    assert planted[400].id not in shown
    # More names than there are seats: every named guess is shown all the same.
    # (Named as shared knowledge names them: a name, and no yes with it.)
    more = [
        k.propose("ram", 20_000 + i, kind=VariableKind.PROGRESS, evidence=WEAK, name=f"Thing {i}")
        for i in range(20)
    ]
    assert not any(v.confirmed for v in more)
    panel.refresh()
    assert {v.id for v in more} <= set(panel.visible_ids())
    assert len({v.id for v in more} & {v.id for v in k.believed()}) < len(more)


def test_the_selection_stays_and_the_find_box_counts_what_is_shown(
    panel: DiscoveryPanel, context: AppContext
) -> None:
    planted = _plant(context, panel)
    far = planted[2000]
    panel.select(far.id)  # picked from elsewhere in the app (a reward's row, say)
    assert far.id in panel.visible_ids() and len(panel.visible_ids()) == BELIEVED_PER_KIND + 1
    panel.select(planted[0].id)
    assert far.id not in panel.visible_ids()  # left: one of the thousands again
    panel.find_rows("ram[1000")  # ram[10000] ... ram[10009] are acted on
    assert panel.found_text == "10 of 16" and len(panel.visible_ids()) == 10
    panel.show_every_guess(True)
    assert panel.found_text == "10 of 3000"
    panel.find_rows("ram[12")  # ram[12000] ... ram[12999]: none acted on
    assert panel.found_text == "1000 of 3000"
    panel.show_every_guess(False)
    assert panel.found_text == "0 of 16" and panel.visible_ids() == ()


def test_a_change_of_seats_changes_the_rows_without_a_rebuild(
    panel: DiscoveryPanel, context: AppContext
) -> None:
    planted = _plant(context, panel)
    k = _k(context)
    rows = {v.id: panel._items[v.id] for v in planted}
    riser = planted[1500]
    risen = k.support(riser.id, Evidence("test", "", 9.0))  # now the strongest
    panel.update_rows([risen])
    shown = panel.visible_ids()
    assert riser.id in shown and len(shown) == BELIEVED_PER_KIND
    assert planted[BELIEVED_PER_KIND - 1].id not in shown  # the weakest seat went
    assert all(panel._items[v.id] is rows[v.id] for v in planted)  # the same rows
