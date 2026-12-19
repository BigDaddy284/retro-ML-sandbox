# Stage 1: the AI's own play, measured and shown. Implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** every fifth go of training is played by the brain alone (nothing remembered, no going back), and the log, the go's record and the real-game bench say how those goes do.

**Architecture:** the runner gets a per-go switch, `begin(..., own=True)`, that turns off for that one go everything that plays moves for the brain or puts the game back: the remembered way, the searches after a loss, standstills and looks ahead, the life-count keep, and pressing on. The training service decides which goes are own goes and writes a running summary. The real-game bench reports own goes apart, by the game's true score.

**Tech Stack:** Python 3.12, NumPy, pytest; the practice hopper (`emulator/fake/toy_hopper.py`) behind the real services, as the existing going-back tests use it.

**Spec:** `docs/superpowers/specs/2026-12-19-own-play-design.md` (stage 1).

## Global Constraints

- Builds on main after PR #414 (T-1178) is merged. Branch: `claude/project-thread-om8zoo`, restarted from that main; one PR per task, squash-merged, then a tracker commit on main with the results and PR number (the repo's process).
- CLAUDE.md: a TASK_TRACKER.md row and section (objective, scope, acceptance criteria, expected changes, test plan) committed before any code of the task; tests first; 100% of tests pass; README, CHANGELOG, ARCHITECTURE, TESTING_STRATEGY kept current.
- Nothing about any named game in the code. No third practice game. No existing test changed except for a deliberate, generic change of behaviour recorded in the tracker; never `tests/unit/emulator/fake/test_fake_adapter.py:202`/`:244`, `tests/unit/tools/test_learning_bench.py:691`, the `connect` helper in `tests/ui/test_learning_panel.py`, `tests/unit/observation/test_backdrop_counted_faster.py`.
- Saved brains, ways and go records from before still load (new fields default).
- Per task: deliberate breaks of each new line, each failing a test; `ruff format`, `ruff check`, `mypy`; the whole suite; CI green on all five jobs before merging.
- Log words are plain English for a non-developer, in the style of the existing lines.

## Review Focus

1. **An own go must not move the start.** Three own goes losing their first life early would trip T-961's doomed-start check (`_note_doomed_start`), which takes a new checkpoint and so forgets the route. Own goes are left out of that check (Task 2 test).
2. **An own go must leave the route exactly as it was**: moves, figure, the kept-aside trial, T-1177/T-1178 counts. A route-led go after it behaves as if the own go had not happened (Task 1 test).
3. **The switch lasts one go.** A go after an own go, and a go after an own go that ended by a disconnect without `finish()`, plays the route and goes back again (Task 1 test).
4. **No going back at all**: no save state loaded in an own go but the checkpoint at its start, whatever happens in it (life lost, standstill, a thing that cost a life coming near) (Task 1 test).
5. **Old records load**: a go record written before has `own == False` (Task 1 test).

---

### Task 1 (T-1179): an own go in the runner

**Files:**
- Modify: `src/retro_ai_lab/training/episode.py`
- Test: `tests/unit/training/test_own_go.py` (new)
- Docs: `TASK_TRACKER.md`, `CHANGELOG.md`, `ARCHITECTURE.md`

**Interfaces:**
- Produces: `EpisodeRunner.begin(self, *, restore: bool = True, own: bool = False) -> State`; `EpisodeRunner.own -> bool` (property, this go's switch); `EpisodeResult.own: bool = False` (in `to_dict` as `"own"`, `from_dict` defaulting to False); `EpisodeResult.describe_own() -> str` giving `", played on its own"` or `""`.

- [ ] **Step 1: Tracker row and section for T-1179; commit.** Acceptance criteria are the tests below.

- [ ] **Step 2: Write the failing tests** in `tests/unit/training/test_own_go.py`, using the fixtures of `tests/unit/training/test_remembered_way.py` (`lab`, `remembering`, `planted`, `steps`, `across`, `DIED_AT`) and recording `lab.adapter` loads as `test_going_back.py`'s fixture does:
  - `test_an_own_go_plays_nothing_remembered`: plant a way of 30 moves; `r.begin(own=True)`; `r.own is True`, `r.remembered == 0`; the first step asks the learner (`lab.agent.asked` goes up by one).
  - `test_an_own_go_never_goes_back`: own go, walk into the gap (`steps(r, DIED_AT)`) and on until the lives are out or 400 steps; slots loaded after the checkpoint load at begin == `[]`; `result.ways_sought == result.ways_ahead == result.pressed_on == result.parts_kept == 0`; `r.times_back == 0`; at least one life lost.
  - `test_an_own_go_leaves_the_way_as_it_was`: plant a way; snapshot `route.to_dict()`, `route.paid`, `route.aside`, `route.restored`, `route.again_cut`; play an own go across the gap and finish; all equal after; no log line containing "remembers" from the go.
  - `test_the_switch_lasts_one_go`: own go, finish; `r.begin()` → `r.own is False`, `r.remembered == len(route.moves)`; and an own go ended by `lab.connection.disconnect()`-style drop (as `test_going_back.py` drops the link) followed by reconnect and `r.begin()` → `r.own is False`.
  - `test_the_result_says_it_was_own`: `result.own is True`, `result.describe_own() == ", played on its own"`; `EpisodeResult.from_dict(result.to_dict()).own is True`; a dict without `"own"` gives False; a route-led go's `describe_own() == ""`.
  - `test_an_own_go_without_a_route_or_checkpoint`: a runner with no route and no harness accepts `begin(own=True)` and plays.

- [ ] **Step 3: Run them**: `pytest tests/unit/training/test_own_go.py -v`. Expected: FAIL (`begin()` takes no `own`).

- [ ] **Step 4: Implement.** In `EpisodeRunner`: the constructor's route is kept as `self._route_kept`; `_route` becomes a read-only property returning `None` while `self._own` is set, else `self._route_kept` (every existing `self._route` use then sees no route in an own go, which the existing code already handles). `begin` sets `self._own = own` first thing, and where `own` sets `_ways_left`, `_keeps_left`, `_stood_left` and `_ahead_left` to 0 after they are worked out. `_press_on` returns False in an own go. The public `route` property keeps returning the kept route. `finish` puts `own=self._own` in the result; `EpisodeResult.own` and `describe_own` as in Interfaces. The service's "Go N ended" line is Task 2's.

- [ ] **Step 5: Run the new tests, then `tests/unit/training/`**. Expected: all pass.

- [ ] **Step 6: Deliberate breaks** (each on a copy, each must fail a test): `_own` not reset at begin; route property ignoring `_own`; one of the four budgets not zeroed (four breaks); press on left on; `own` not in `to_dict`; `from_dict` without a default.

- [ ] **Step 7: Lint, types, whole suite, docs, PR, CI, merge, tracker commit on main.**

### Task 2 (T-1180): one go in five is the AI's own, and the log says how they go

**Files:**
- Modify: `src/retro_ai_lab/training/service.py`, `src/retro_ai_lab/training/curve.py`
- Test: `tests/unit/training/test_own_goes_in_training.py` (new)
- Docs: `TASK_TRACKER.md`, `CHANGELOG.md`, `ARCHITECTURE.md`, `README.md`

**Interfaces:**
- Consumes: Task 1's `begin(own=)`, `EpisodeResult.own`, `describe_own()`.
- Produces: `service.OWN_EVERY = 5`; `curve.OWN_WINDOW = 5`; `TrainingService.next_go_own -> bool`; `curve.describe_own(goes: Sequence[EpisodeRecord], window: int = OWN_WINDOW) -> str`.

- [ ] **Step 1: Tracker row and section for T-1180; commit.**

- [ ] **Step 2: Write the failing tests**, using `tests/unit/training/test_remembered_way_in_training.py`'s `lab`, `goes` and `counting`:
  - `test_every_fifth_go_is_its_own`: training with going back on; 10 goes; `[r.result.own for r in t.history] == [False]*4 + [True] + [False]*4 + [True]`.
  - `test_no_own_goes_where_it_cannot_go_back`: no save states (`NO_SAVES`), and going back off (`ways_per_go=0`): 10 goes, none own.
  - `test_own_goes_leave_the_way_alone`: `t.remembered` before go 5 == after it.
  - `test_own_goes_do_not_move_the_start`: monkeypatch the go so its first life goes at step 3 in every go; play 15 goes; `t.harness.taken` unchanged by own goes (only route-led goes count for T-961; the three route-led goes in a row still trip it as today).
  - `test_the_log_says_it_played_on_its_own`: go 5's "Go 5 ended" line contains `", played on its own"`; after it, one line from `describe_own`.
  - `test_describe_own` (pure, with made-up `EpisodeRecord`s): fewer than one own go → `""`; with 3 own goes of 100/200/300 steps, 1/2/3 lives, paid 10/20/30: `"On its own, with nothing remembered and no going back, the AI's first 3 goes: 200 steps, 2.0 lives lost and 20.0 paid a go on average."`; with 10 own goes, the last 5 against the 5 before: `"On its own, with nothing remembered and no going back, the AI's last 5 goes: <s> steps, <l> lives lost and <p> paid a go on average (the 5 before: <s> steps, <l> lives, <p> paid)."` with one decimal for lives and pay, whole steps. Route-led records are ignored.

- [ ] **Step 3: Run them.** Expected: FAIL.

- [ ] **Step 4: Implement.** `next_go_own` is True in an AI mode where the runner goes back (`self._can_save and self._ways_per_go > 0`) and `(self._episodes + 1) % OWN_EVERY == 0`. `_ensure_runner` passes `own=self.next_go_own` to `begin`. `_record` adds `result.describe_own()` to the "Go N ended" line after `describe_remembered()`, and after an own go logs `describe_own(self._history)`. `_note_doomed_start` returns at once for an own go, leaving `_early_losses` as they were.

- [ ] **Step 5: Run the new tests, then `tests/unit/training/`.** Expected: all pass. An existing test that counts goes and now meets an own go at go 5 is a deliberate change only if what it asserts is about going back in go 5; record each such case in the tracker, or make the test's service begin no own goes by keeping its go count below 5. No assertion is weakened.

- [ ] **Step 6: Deliberate breaks:** every go own; no go own; off-by-one in the schedule; own goes in a service that cannot go back; doomed-start check fed by own goes; the log line not saying it; `describe_own` counting route-led goes.

- [ ] **Step 7: Benches** (practice bench 8 seeds; Airstriker 8 seeds from in the game) against main: scores as played may fall by up to the own goes' share; the report says so. Lint, types, whole suite, docs, PR, CI, merge, tracker commit.

### Task 3 (T-1181): the real-game bench reports own goes apart

**Files:**
- Modify: `tests/real_games/bench.py` (and `tests/real_games/compare.py` only if it rejects the new key)
- Test: `tests/real_games/test_bench.py`
- Docs: `TASK_TRACKER.md`, `CHANGELOG.md`, `TESTING_STRATEGY.md`

**Interfaces:**
- Consumes: `TrainingService.history`, `EpisodeResult.own`.
- Produces: `Report.own: list[tuple[int, Played]]` (frame it ended at, played); `Report.own_thirds() -> tuple[tuple[Played, ...], ...]`; `to_dict()["own_thirds"]`.

- [ ] **Step 1: Tracker row and section for T-1181; commit.**
- [ ] **Step 2: Failing tests:** `test_the_report_puts_own_goes_in_thirds_apart` (a `Report` with goes and own goes: `own_thirds()` by end frame; `text()` has a line `"On its own (nothing remembered, no going back):"` followed by `"  third N: <goes> goes, <Played.describe()>"`; `to_dict()["own_thirds"]` in the shape of `"thirds"`); and in `test_the_whole_bench_runs_the_app_on_a_core`, `report.own` holds exactly the goes whose record says own.
- [ ] **Step 3: Run:** `pytest tests/real_games/test_bench.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement:** in `run`, where a go is appended to `report.goes`, append it to `report.own` too when `training.history[-1].result.own`.
- [ ] **Step 5: Run the bench tests and the compare tests.** Expected: PASS.
- [ ] **Step 6: Deliberate breaks, lint, types, whole suite, PR, CI, merge, tracker commit.**

### After Task 3: the baseline on Boss's PC

One run, asked for once with the PC connected to this thread: Smash T.V., Balloon Fight and Bubble Bobble, 60 minutes each, goes until game over, on the merged commit. Report per game: each own go's score, steps and lives (from the "Go N ended" lines with "played on its own"), the `describe_own` lines in order, and the best route-led score. That baseline decides stage 2's plan (or stage 3 first, if own goes do not improve at all).
