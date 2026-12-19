# Stage 2: the brain plays most of each go where the remembered way has stopped helping. Implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** once the remembered way has gone a few route-led goes without getting better, three goes in five hand over to the brain at a point drawn along the way, and play on from there with no going back. One in five stays route-led so the way can still grow, and one in five stays the AI's own from the start, as in stage 1.

**Architecture:** the runner learns to play the first `handover` steps of the kept way before an own go (T-1183). The `Route` counts route-led goes since the way last got better (T-1184). The service picks each go's kind from that count, draws the handover step, logs it, and the bench reports handover goes apart (T-1185).

**Tech Stack:** as stage 1.

**Spec:** `docs/superpowers/specs/2026-12-19-own-play-design.md` (stage 2). Stage 1 plan: `docs/superpowers/plans/2026-12-19-own-play-stage-1.md`.

## What the baseline showed (19 Dec, Boss's PC, c7edd1a, one hour a game, goes until game over)

- Own goes (3 a game): Bubble Bobble paid 21.8, 768.0 and 408.0; Balloon Fight 49.5, 66.8 and 164.5; Smash T.V. 30.2, 199.5 and 47.0.
- Route-led goes that had stopped helping: Balloon Fight's goes 6, 7 and 8 were the same 959 steps for −3.0 each. Bubble Bobble's goes 12, 13, 14 and 16 were the same 1,558 to 1,561 steps for 204 to 252. Its own go 10 (768) beat every route-led go after go 7.
- So the brain alone already does as well as a stale way on two of the three, and a way that has stopped getting better is replayed for the same result.

## Global Constraints

As stage 1's, and:
- `own_every` keeps its meaning. Handover goes happen only where `own_every` is set, so tests and other callers stay as they are.
- A handover go changes nothing the way remembers (as an own go does), and its losses do not feed T-961's check.
- The stage 1 figure (`describe_own`) counts own goes from the start only (`handover == 0`), so it stays comparable with the baseline.

## Review Focus

1. **A way shorter than two steps** has no point to hand over at. Such goes are route-led or own from the start, never a handover at step 0 or at the way's end (T-1185 test).
2. **A wake press** in the way (`WAKE`) must not be left half done at the handover. The handover step moves back to before the press (T-1183 test).
3. **The way forgotten** (a new start, or the person's "Start from scratch") sets the count of stale goes back to 0 (T-1184 test).
4. **A saved way taken up** after a restart is not stale until it has been played without getting better (T-1184 test).
5. **The handover step is drawn with the service's seed**, so a run is the same run again (T-1185 test).

---

### Task 1 (T-1183): a go handed over part of the way along

**Files:** modify `src/retro_ai_lab/training/episode.py`; test `tests/unit/training/test_handover_go.py` (new); docs.

**Interfaces:**
- Produces: `EpisodeRunner.begin(*, restore=True, own=False, handover=0) -> State` (`handover` > 0 needs `own`; refused otherwise, and refused when negative or not a whole number); `EpisodeResult.handover: int = 0` (written down, 0 for older records); `EpisodeResult.describe_own()` gives `", played on its own"` for `handover == 0` and `", played on its own from step N of the way it remembers"` otherwise.

- [ ] Tracker section; commit.
- [ ] Failing tests (fixtures of `test_own_go.py`): `test_a_handover_plays_the_way_up_to_the_step` (a planted way of 30; `begin(own=True, handover=12)`; the first 12 moves are the way's, unasked; the 13th asks the brain; `result.handover == 12`, `result.remembered == 0`); `test_a_handover_goes_back_for_nothing_and_leaves_the_way` (as `test_an_own_go_never_goes_back` and `..._leaves_the_way_as_it_was`, with `handover=12`); `test_a_handover_past_the_way_s_end_plays_the_whole_way` (`handover=50` on a way of 30 plays 30, `result.handover == 30`); `test_a_handover_leaves_no_wake_press_half_done` (a way with `WAKE` at step 10: `handover=11` plays 10 and the result says 10); `test_handover_needs_own_and_a_whole_number`; `test_the_record_says_where_it_handed_over` (round trip, older dict reads 0).
- [ ] Run them: FAIL.
- [ ] Implement: in `begin`, after `_begin_route` (which plays nothing in an own go), where `handover` > 0 and the kept route's `start` is this go's start (as `_begin_route` works it out), queue `moves[:n]` in `_forced`, with `n` = `min(handover, len(moves))` moved back to before a `WAKE` at `n - 1` or earlier within the unpaid tail (reuse `Route._woken_whole(n)`, made public as `Route.whole_up_to(n)`). `_route_left` stays 0, so `_doubt_way` and `failed` are not asked. Keep `self._handover = n` for the result.
- [ ] Run new tests and `tests/unit/training`; deliberate breaks (the queue not filled; the learner asked during it; `_route_left` set; no wake trim; result not told; record not written); lint, types; PR; CI; merge.

### Task 2 (T-1184): the way counts the goes since it last got better

**Files:** modify `src/retro_ai_lab/training/route.py`; test `tests/unit/training/test_way_gone_stale.py` (new); docs.

**Interfaces:**
- Produces: `Route.unbettered -> int`: route-led goes ended (`end()` called) since the way last got better. `end()` returning True sets it to 0, False adds 1. `forget()` and `take_up()` set it to 0. Not written down. `STALE_AFTER = 3` in `route.py`; `Route.stale -> bool` is `bool(self.moves) and self.unbettered >= STALE_AFTER`.

- [ ] Tracker section; commit.
- [ ] Failing tests with the route-level helpers of `test_same_go_again.py` (`remembering_way`, `again`, `played`): a better go sets it to 0; three that are not make it stale; a fourth stays stale; a better go after that is not; `forget` and `take_up` set it to 0; an empty way is never stale; a trial taken back (T-1168) counts as not better.
- [ ] Implement in `Route.end` (after `better` is known, the final answer), `forget`, `take_up`.
- [ ] Deliberate breaks; lint, types; PR; CI; merge.

### Task 3 (T-1185): the service hands over where the way is stale, and says so

**Files:** modify `src/retro_ai_lab/training/service.py`, `src/retro_ai_lab/training/curve.py`, `tests/real_games/bench.py`; tests `tests/unit/training/test_handover_in_training.py` (new), `tests/real_games/test_bench.py`; docs (README, ARCHITECTURE, CHANGELOG, TESTING_STRATEGY, tracker).

**Interfaces:**
- Consumes: T-1183's `begin(handover=)`, `EpisodeResult.handover`; T-1184's `Route.stale`.
- Produces: `TrainingService.next_go_kind -> str`, one of `"route"`, `"own"`, `"handover"`. With `own_every` set and going back possible, position `p = (episodes + 1) % own_every`: `p == 0` is `"own"`; else, where the route is stale and its way is at least 2 steps, `p == 1` is `"route"` and the rest `"handover"`; else `"route"`. `next_go_own` stays (`next_go_kind != "route"`). The handover step is drawn from `random.Random(seed)` kept by the service, uniform in `1 .. len(way) - 1`. Log lines: once when the way becomes stale ("The way the AI remembers has not got better in its last 3 goes, so from now on it plays most goes itself: it plays the way up to a point picked at random and carries on from there on its own, with no going back.") and once when it stops being stale (a route-led go made it better). `curve.describe_own` counts `own and handover == 0` only; a new `curve.describe_handover(goes, window=OWN_WINDOW)` gives the same figures for handover goes, plus the average step handed over at ("... handed over at step 640 on average ..."). The bench report gains `handover` goes and `handover_thirds`, as `own` did in T-1181.

- [ ] Tracker section; commit.
- [ ] Failing tests (lab and `goes` of `test_own_goes_in_training.py`; make the way stale by monkeypatching `Route.stale` to True after go 2): the kinds of goes 3 to 10 are `route, handover, handover, own, route, handover, handover, own` for positions 1 to 0 (with `own_every=5`, go numbers 6..10 as positions 1,2,3,4,0); a way of 1 step gives no handover; handover steps are inside `1 .. len(way) - 1` and the same for the same seed; the way is unchanged by handover goes; the two log lines fire once each; `describe_own` ignores handover goes and `describe_handover` counts them; the bench puts handover goes in `report.handover`.
- [ ] Implement as in Interfaces.
- [ ] Deliberate breaks; lint, types; Airstriker bench against main (2 seeds, 30 minutes); PR; CI; merge.

### After Task 3: on Boss's PC

The same three games for one hour each, then compare with the 19 Dec baseline: the own-go figures, the handover-go figures, and the best route-led score. Then stage 3 (what stops the brain learning) is planned from what those show.
