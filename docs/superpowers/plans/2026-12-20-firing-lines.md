# Stage 4: firing lines and diagonal moves. Implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** in games that shoot, the brain sees whether a thing that hurts is on one of the lines its shots travel along, and whether it is aiming along that line. It finds out for itself which games use diagonals, and gets diagonal moves only in those.

**Architecture:** a new off-the-record test, run the way the holding test is run (`training/held.py`, T-1111), asks the game whether two directions held together move the player on both axes. The answers are counted per session and saved with the knowledge. Where they say yes, the action space gains diagonal moves, appended after the old ones, and the brain is widened to fit. A shot finder watches the screen watch's tracks for small new things that leave the player just after a press. The directions it has seen become the game's firing lines, and two new screen seats give the brain the line a hurting thing is on and whether the last shot went that way. A go counts score rises that come soon after a "lined up and aimed" step, so the check can compare them with chance.

**Tech Stack:** as stage 1 (Python 3.11+, NumPy, pytest; the fake emulator for the runner tests).

**Spec:** `docs/superpowers/specs/2026-12-19-firing-lines-design.md` (approved by Boss on 20 Dec, with diagonals worked out per game).

## Global Constraints

- Generic: no game, button or sprite is named in the code. Directions come from `learning.actions.DIRECTIONS`, and the fire buttons are whichever presses are followed by shots.
- The game's score stays the only teacher. There is no pay for hits, lining up or aiming.
- A game with no shots seen gets no new seats. A game whose test does not say "diagonals" keeps its moves, so its brain and remembered way are unchanged.
- New moves are appended after the old ones, so old move numbers (in a remembered way, a saved brain or the demonstrations) still mean the same move.
- No third practice game (standing rule). Tests use stub adapters and made-up frames and tracks inside the test files, as the holding tests do.
- Nothing runs on Boss's PC without Boss's yes (Boss, 19 and 20 Dec). Tasks 3 and 8 are on the PC and wait for that.
- Each task is a tracker task (T-1193 to T-1200), with its section written before any code, tests first, deliberate breaks, the documents, a PR, and a merge only on green CI.

## Review Focus

1. **A game whose player is not seen** (no watch, or the player lost): the diagonal test and the shot finder say "tells nothing", and nothing is added (Task 1 and Task 4 tests).
2. **Gravity and scrolling:** a jump game moves on both axes when the stick and a jump are held, without using diagonals. The test compares two directions against each one alone, never against a button, and measures in the level (`ScreenWatch.spot`), not on the screen (Task 1 test, a made-up falling player).
3. **A saved brain from before the diagonals were found:** it is loaded with the old menu and widened. It is not thrown away as "another game's controls" (Task 2 test).
4. **The player's own shots** never become "the nearest moving thing", "the nearest thing that hurts", a threat, or a mover the look-ahead plays around (Task 6 test).
5. **An enemy behind the player on a line** is on the line. One the player is facing away from is still `line` set and `aim` "no", so the brain learns to turn (Task 5 test).

---

### Task 1 (T-1193): ask the game whether two directions together move the player on both axes

**Files:** create `src/retro_ai_lab/training/diagonals.py`; modify `src/retro_ai_lab/training/episode.py`; test `tests/unit/training/test_diagonals_asked.py` (new); docs.

**Interfaces:**
- Produces:
  - `class Crossed(Enum)`: `BOTH = "moves both ways at once"`, `ONE = "moves as one alone does"`, `NOTHING = "it tells nothing here"`.
  - `crossed(connection, slot, vertical: str, horizontal: str, *, watch: Callable[[], ScreenWatch], frames_per_step: int, steps: int = HOLD) -> Crossed | None`. None means the link dropped.
  - `class Diagonals` with `told(answer: Crossed) -> None`, `counts -> tuple[int, int, int]` (both, one, nothing), `uses -> bool | None` (True once `BOTH >= SAYS` and `ONE < TWICE`; False once `ONE >= TWICE`; None until then), and `worth_asking() -> bool` (unsettled, and fewer than `ASK_UP_TO` answers).
  - Constants: `HOLD = 8`, `MOVED = 4` (pixels in the level), `SAYS = 3`, `TWICE = 2`, `ASK_UP_TO = 8`.
  - `EpisodeRunner(..., diagonals: Diagonals | None = None)`. At `HELD_AT`, after `_ask_held`, it runs `_ask_diagonals()` once a go, but only while it has a watch that sees the player, the moves hold at least one vertical and one horizontal direction, and `diagonals.worth_asking()`. It asks one pair a go, in turn: (up, left), (up, right), (down, left), (down, right).

- [ ] **Step 1: Write the failing tests** with a stub adapter whose player box moves by what is held. The stub draws the player on made-up frames, as `test_held.py`'s stub plays.
  - `test_a_player_that_walks_both_ways_at_once_is_both`: up moves (0, -2) a step, left (-2, 0), both (-2, -2). Expect `Crossed.BOTH`.
  - `test_a_player_that_ignores_one_direction_is_one`: up moves (0, 0), left (-2, 0), both (-2, 0). Expect `Crossed.ONE`.
  - `test_falling_on_both_axes_is_not_both`: every play falls (0, +3) a step; left adds (-2, 0); up adds nothing. Expect `Crossed.ONE`, because both held is measured against each alone.
  - `test_a_player_not_seen_tells_nothing`: the watch never sees the player. Expect `Crossed.NOTHING`.
  - `test_the_game_is_put_back_after_asking`: the stub's state after the call equals the state saved before it.
  - `test_three_boths_and_at_most_one_one_say_diagonals`: `Diagonals` told BOTH ×3 gives `uses is True`. BOTH ×3 with ONE ×2 gives False. NOTHING ×8 gives `worth_asking()` False and `uses is None`.
  - `test_the_runner_asks_once_a_go_at_the_holding_step`: a runner over the fake hopper with a watch and `Diagonals()` asks exactly once, at `HELD_AT`, and logs one line naming the pair and the answer.
- [ ] **Step 2: Run them and see them fail** (`QT_QPA_PLATFORM=offscreen python -m pytest tests/unit/training/test_diagonals_asked.py -q -p no:cacheprovider`). They fail because there is no module yet.
- [ ] **Step 3: Implement.** `crossed` follows `held()`'s shape: load the slot, play `HOLD` steps with nothing held first, then the plan, and take a screenshot each step into a fresh `watch()` (a `ScreenWatch.trial`). The displacement is the difference of `spot` between the first and the last look. BOTH means both-held moved at least `MOVED` on each axis, vertical alone moved less than `MOVED` across, and horizontal alone moved less than `MOVED` up or down. NOTHING means any of the three plays did not see the player at its last look, or neither single direction moved at all. Anything else is ONE. Put the game back to the slot at the end.
- [ ] **Step 4: Run the tests and see them pass.** Also run `tests/unit/training/test_held*.py` and `test_episode.py`, which must pass unchanged.
- [ ] **Step 5: Deliberate breaks:** measured on the screen, not in the level; both-held compared against nothing held; the game not put back; asked every step. Then update the docs, commit, open the PR, and merge on green CI.

### Task 2 (T-1194): diagonal moves, saved with the knowledge, and the brain widened

**Files:** modify `src/retro_ai_lab/learning/actions.py`, `src/retro_ai_lab/learning/qlearning.py`, `src/retro_ai_lab/understanding/knowledge.py`, `src/retro_ai_lab/training/service.py`; test `tests/unit/training/test_diagonal_moves.py` (new); docs.

**Interfaces:**
- Consumes: `Diagonals`, `Crossed` (Task 1).
- Produces:
  - `ActionSpace.with_diagonals() -> ActionSpace`. It keeps every existing move in order, then appends `{v, h}` for each vertical and horizontal direction the moves hold (up before down, left before right), then `{v, h, o}` for each other button `o`, in the order `from_buttons` uses. The tapped set is kept. A space that already holds them is returned unchanged.
  - `ActionSpace.has_diagonals -> bool`.
  - `QTable.widen(actions: int) -> None` appends `0.0` to every row. `QLearningAgent.widen(space: ActionSpace) -> None` requires the new space to start with the old one's moves.
  - `Knowledge.diagonals: bool | None`, saved under `"diagonals"` as `wake_button` is, and optional when loading.
  - `TrainingService`: on connect, it builds the space with diagonals where `knowledge.diagonals` is True. A saved brain whose menu is the space without diagonals is loaded with that space and then widened. It owns a `Diagonals()` per connection and passes it to the runner. At a go's end, when `uses` has newly become True, it sets `knowledge.diagonals = True`, widens the agent (a Q-table keeps what it learned; any other learner is made anew with a log line saying so), widens the demonstrations' space, and logs: "Holding two directions together moves the player both ways at once, so the AI can now press diagonals (N more moves)." When `uses` becomes False it sets `knowledge.diagonals = False` and asks no more.

- [ ] **Step 1: Write the failing tests:**
  - `test_diagonals_are_appended_after_every_old_move`: `from_buttons(["up","down","left","right","a","b"])` gives 15 moves, and `with_diagonals()` gives 15 + 4 + 8 = 27. The first 15 labels are unchanged.
  - `test_a_widened_table_keeps_what_it_learned`: values of old moves are kept, and new moves start at 0.0.
  - `test_the_finding_is_saved_and_read_back`: `Knowledge.to_dict` and `from_dict` round-trip `diagonals`. Data without the key reads None.
  - `test_a_saved_brain_from_before_is_widened_not_dropped`: a brain saved with 15 moves and a knowledge with `diagonals=True` reconnect to 27 moves, with the rows kept and no "Couldn't use the saved brain".
  - `test_the_service_widens_between_goes_once_the_game_says_so`: a `Diagonals` told BOTH ×3 during a go leads to 27 moves after that go, one log line, and the remembered way still replays.
  - `test_a_game_that_says_one_keeps_its_moves`: told ONE ×2 leaves 15 moves and `knowledge.diagonals is False`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement**, following the interfaces above.
- [ ] **Step 4: Run them and see them pass**, with the learning, training-service and brain tests unchanged.
- [ ] **Step 5: Deliberate breaks:** inserting instead of appending; dropping the saved brain; widening mid-go; not saving the finding. Then update the docs, commit, open the PR, and merge on green CI.

### Task 3 (T-1195): capture what shots look like (Boss's PC, with Boss's yes)

**Files:** create `devtools/capture_shots.ps1` (a PC-side script, never committed with outputs); notes in `/mnt/project-files/stage4/capture.md`.

- [ ] **Step 1: Ask Boss for the go-ahead.** One go each of Smash T.V., Bubble Bobble and Balloon Fight, about 10 minutes in all, at the merged head.
- [ ] **Step 2:** With Boss's yes, run one go each with `--pictures` (a screenshot at every look) and, for 300 frames from step 200, one every frame. Log the presses. Use the worktree as before and put it back afterwards.
- [ ] **Step 3: Read the screens and the tracker's log.** For each game, note what a shot looks like: its size in pixels, its colours, how far from the player's box it first shows, how far it moves between two looks, whether the tracker keeps it as one track, and how many steps after the press it first shows. Write the figures into `capture.md`.
- [x] **Step 4: Fix Task 4's thresholds from those figures** (`SHOT_AREA`, `REACH`, `SOON`, `AWAY`) and write them into this plan before Task 4 starts.

### Task 4 (T-1196): find the player's shots and count the lines they travel along

**Files:** create `src/retro_ai_lab/training/shots.py`; modify `src/retro_ai_lab/training/vision.py`; test `tests/unit/training/test_shots.py` (new); docs.

**Interfaces:**
- Produces:
  - Directions numbered 0 to 7: E, NE, N, NW, W, SW, S, SE, with screen y pointing down. `direction_of(dx: float, dy: float) -> int` uses 45° sectors centred on each direction.
  - `@dataclass(frozen=True) class Shot: direction: int; at: tuple[int, int]; step: int`.
  - `class ShotFinder` with `look(me: Box, tracks: Sequence[Track], *, step: int, pressed: frozenset[str]) -> Shot | None`. A shot is a track first seen within `REACH` (16) pixels of `me`'s edge, of area at most `SHOT_AREA` (100), within `SOON` (4) steps after a step that held a button that is not a direction, and seen at its next sighting at least `AWAY` (8) pixels further from the player's centre. Its direction is that of its motion between those two sightings. The next sighting is found by place, not by track id (Task 3: Smash T.V.'s tracker gives a shot a new id at nearly every look): it is the track of area at most `SHOT_AREA` at the next look that is at least `AWAY` further from the player's centre, nearest to where the shot was. A shot taken is followed the same way at each later look until no such track is found. The finder also has `shots(track_id) -> bool`: is this track, at the latest look, a shot the finder is following. Figures in `/mnt/project-files/stage4/capture.md`.
  - `class FiringLines` with `saw(shot: Shot) -> None`, `lines -> frozenset[int]` (directions seen at least `LINE_SEEN = 3` times), `shooting -> bool`, `aim(step: int) -> int | None` (the last shot's direction while within `AIM_FOR = 30` steps of it, else None), and `to_dict` / `from_dict`.
  - `Knowledge.firing_lines: dict | None`, saved as `diagonals` is.
  - `ScreenWatch` gains `shots: ShotFinder` and `lines: FiringLines`, fed at each look with the step's pressed buttons. `look(..., pressed: frozenset[str] = frozenset())` is a new keyword, and the runner passes it.
- [ ] **Step 1: Write the failing tests**, on made-up tracks:
  - `test_a_small_thing_leaving_the_player_after_a_press_is_a_shot`.
  - `test_a_thing_appearing_without_a_press_is_no_shot`.
  - `test_a_thing_coming_towards_the_player_is_no_shot`.
  - `test_eight_directions_each_counted` (one per sector, with diagonals at 45°).
  - `test_a_direction_is_a_line_after_three_shots`.
  - `test_the_aim_lasts_thirty_steps`.
  - `test_lines_round_trip_through_the_knowledge`.
  - `test_with_the_capture_figures`: Task 3's measured sizes and distances, one case per game, give one shot each.
  - `test_a_shot_whose_track_id_changes_is_followed` (Smash T.V.: a 5x1 thing first seen 8 px from the box, then 32 px further at each look under a new id each time, with a new dash appearing where the last was; one shot, `shots(id)` true for each new id).
  - `test_a_thing_that_stays_put_is_no_shot` (a 2x2 speck by the player after a press that does not move away).
- [ ] **Step 2: Run them and see them fail. Step 3: Implement. Step 4: Run them and see them pass.** The vision tests must pass unchanged.
- [ ] **Step 5: Deliberate breaks:** no press needed; direction taken from the player's centre to the first sighting instead of from the motion; a line after one shot; the aim never expiring. Then update the docs, commit, open the PR, and merge on green CI.

### Task 5 (T-1197): the two seats

**Files:** modify `src/retro_ai_lab/training/vision.py` (`parts`), `src/retro_ai_lab/learning/state.py` (labels); test `tests/unit/training/test_firing_seats.py` (new); docs.

**Interfaces:**
- Consumes: `FiringLines`, `direction_of` (Task 4).
- Produces: in `ScreenWatch.parts()`, only while `lines.shooting`:
  - `("screen:line", d + 1)` for the nearest hurting thing within `PART_REACH` that lies on a counted line `d` from the player's centre, or `("screen:line", 0)` when none does. "On the line" means its perpendicular distance from the line through the player's centre is at most `LEVEL` (8) pixels, measured with the diagonal's unit vector.
  - `("screen:aim", a)`, where `a` is 0 when the aim is not known, 1 when it is not along that line, and 2 when it is. With no thing on a line, `a` is 0.
  - The labels "an enemy on its firing line" and "aiming along it" in `state.py`'s label table. The seats count within `SCREEN_SEATS` (12; the parts today use at most 9).
- [ ] **Step 1: Write the failing tests:**
  - `test_no_seats_in_a_game_with_no_shots`.
  - `test_an_enemy_level_to_the_right_is_on_line_e` (seat 1).
  - `test_an_enemy_at_45_degrees_is_on_a_diagonal_only_if_it_is_a_line`.
  - `test_the_nearest_on_a_line_wins_over_a_nearer_one_off_it`.
  - `test_aim_yes_no_unknown`.
  - `test_an_enemy_behind_is_on_the_line_and_aim_says_no` (Review Focus 5).
  - `test_the_state_holds_both_seats` (through `StateEncoder.set_screen`).
- [ ] **Steps 2 to 5:** see them fail, implement, see them pass (with the vision and state tests unchanged), and run deliberate breaks: no tolerance on diagonals; the nearest hurting thing taken whether on a line or not; seats shown with no shots. Then update the docs, commit, open the PR, and merge on green CI.

### Task 6 (T-1198): the player's shots are none of the other things

**Files:** modify `src/retro_ai_lab/training/vision.py` (`parts`, `threats`, `movers`, the role learner's input); test `tests/unit/training/test_shots_are_mine.py` (new); docs.

- [ ] **Step 1: Write the failing tests:** a shot track (`shots.shots(id)` true) is never `screen:mover` or `screen:hurts`, is not in `threats()` or `movers()`, is not learned as a kind that hurts or is picked up, and does not end a look-ahead. A non-shot track next to it still is all of those.
- [ ] **Steps 2 to 5:** see them fail, implement by leaving shot tracks out where `mine` is left out today, see them pass, and run deliberate breaks (shots left in `threats`; the role learner fed shots). Then update the docs, commit, open the PR, and merge on green CI.

### Task 7 (T-1199): count kills that follow a lined-up, aimed step

**Files:** modify `src/retro_ai_lab/training/episode.py` (`EpisodeResult`), `tests/real_games/bench.py` (report); test `tests/unit/training/test_aimed_kills_counted.py` (new); docs.

**Interfaces:**
- Produces: `EpisodeResult.aimed_steps: int` (own steps with `screen:line` > 0 and `screen:aim` == 2), `EpisodeResult.scored: int` (score rises in own steps), and `EpisodeResult.scored_after_aimed: int` (score rises within `KILL_SOON = 12` steps after an aimed step). The bench's text gains "Kills after a lined-up, aimed step:" for each third of the run: scored_after_aimed / scored, against the chance share min(1, aimed_steps × KILL_SOON / own_steps).
- [ ] **Steps 1 to 5:** failing tests (counts on a scripted go with made-up seats; the bench line with made-up results), fix, deliberate breaks (counting route-led steps; the window counted before the step). Then update the docs, commit, open the PR, and merge on green CI.

### Task 8 (T-1200): the check on Boss's PC (with Boss's yes)

- [ ] Ask Boss. With a yes, run one hour of the three games side by side at the merged head, as before.
- [ ] Report, per game, against stage 3c: whether diagonals were found (Smash T.V. yes; Balloon Fight and Bubble Bobble as their own tests say), the counted lines (Bubble Bobble left and right), the own goes' game score over the hour, and the kills-after-aimed share against chance in the first and last thirds. Report plainly if the shot finder found nothing, or the share stayed at chance.
