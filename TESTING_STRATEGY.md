# Testing Strategy

How Retro AI Lab is tested, and the quality gates every task must pass.

## 1. Tooling

| Purpose | Tool |
|---|---|
| Test runner | `pytest` |
| Qt UI tests | `pytest-qt`, run with `QT_QPA_PLATFORM=offscreen` (set automatically by `tests/ui/conftest.py`) |
| Property / fuzz tests | `hypothesis` (parsers, protocol framing, reward maths) |
| Coverage | `pytest-cov` (reported per task; no global percentage gate replaces real criteria coverage) |
| Lint / format | `ruff` |
| Types | `mypy` |
| CI | GitHub Actions on `windows-latest` (target platform) and `ubuntu-latest` |

Single command for the full regression suite: `pytest` (plus `ruff check .` and `mypy src`).

## 2. Test layers

### 2.1 Unit tests (`tests/unit/`)
Pure logic with no I/O: reward calculation, objective graphs, confidence scoring, memory-diff analysis, Q-table updates, serialisation round trips. Fast (whole layer under ~30 s). Every public function covers normal input, boundaries, invalid input and failure paths.

### 2.2 Integration tests (`tests/integration/`)
Components wired together through their real interfaces: adapter ↔ observation pipeline, rewards ↔ learning loop, storage ↔ SQLite on a temp file. Use the **Fake Emulator** (below) instead of a real emulator.

### 2.3 Emulator bridge tests (`tests/unit/emulator/bizhawk/`, `tests/unit/emulator/mgba/`)
Two layers, both over real TCP on 127.0.0.1. (a) The shipped Lua scripts run inside `lupa` (Lua 5.4 in-process) against stubs of the emulator's globals that play the Toy Racer (`lua_host.py` in each folder), so the script itself is what is tested: handshake, reads, input, step timing, screenshots, save states, bad requests, a vanished app. (b) `BizHawkSimulator`, a Python peer speaking the same protocol with switchable faults (garbage, silence, drops, short reads), covers the adapters and the services above them. The `AdapterContract` in `src/retro_ai_lab/testing/` is run against every adapter.

### 2.4 Real-emulator tests (`tests/real_emulator/`, marker `real_emulator`)
Run against an installed BizHawk or mGBA on the user's PC with a user-supplied ROM. These cannot run in CI (no emulator, no ROMs) and are skipped unless configured: `test_bizhawk.py` needs `RETRO_AI_LAB_EMULATOR_PATH` and `RETRO_AI_LAB_TEST_ROM`; `test_mgba.py` needs `RETRO_AI_LAB_MGBA_PATH` and `RETRO_AI_LAB_TEST_ROM` (a module names its variables on the marker). The guides are `docs/BIZHAWK.md` and `docs/MGBA.md`. When a task's acceptance criteria depend on real-emulator behaviour, the task's results must record either a passing real run or an explicit exclusion plus a manual verification checklist for the user.

### 2.4a The real-game bench (`tests/real_games/`, T-1096)
`python -m tests.real_games.bench <game> --minutes 90 --seed 0` runs the app's own services on a real console core (stable-retro, installed with `pip install -e ".[realgames]"`; Linux and macOS) and scores the AI by the game's own score, which the app never reads. The console starts inside the game, as a person has it going before starting the AI (T-1098; `--start power-on` for the title screen and menus first). It reports what the goes came to as played, and what the AI learned: its best move with no learning and no rewinds, against random buttons through the same controls. It cannot run in CI (no console cores there, and no ROM belongs in the repository); its own sums are tested everywhere with a stub (`test_bench.py`). **A change to what the AI learns, is paid for or believes is measured here, on three seeds at least, before a build goes to the user**: the practice games alone have passed changes that were wrong for a real game (T-1092). Only free homebrew games are used. The bench makes its training service as the app does: looking ahead, and going back by the life count alone (T-1099), with one go in five played by the AI on its own (T-1180). It reports those goes apart too, by thirds of the run ("On its own (nothing remembered, no going back)", and `own_thirds` in its numbers, T-1181): how the AI plays by itself while it trains, beside the goes as played, which are mostly its remembered way's. Goes handed over to the AI part of the way along, where its way has stopped getting better (T-1185), are reported apart again ("Handed over part of the way along", `handover_thirds`), and are not among the own goes.

**Comparing two builds (T-1132).** One run is one draw: any change to the AI sends a seed's goes otherwise from early on, and two halves of 12 seeds of the *same* code came out 12% apart. So a build is never judged by adding up a few seeds by eye. Each run writes its numbers with `--json`, and `python -m tests.real_games.compare --before DIR --after DIR` says for each measure the change, a 95% range from resampling the seeds, and "better", "worse" or "can't tell". The rule:
- Run **both builds on the same 12 seeds at least** (0 to 11), 90 console minutes from in the game: `for s in $(seq 0 11); do python -m tests.real_games.bench Airstriker-Genesis-v0 --minutes 90 --seed $s --json out/$s.json; done` (about 8 minutes a run; four at a time on four cores).
- Judge by the headline, **points per 1000 frames over the whole run**. The other measures are context: the AI's own best move in the evaluation was called better or worse in 6 of 40 splits of one build and is not a verdict on its own.
- At 12 seeds a build the headline can tell a change of about **±20%**; at 6, ±25%. "Can't tell" is the answer for anything smaller, and a report says so rather than calling a gain. To tell ±10%, about 40 seeds a build are needed.

### 2.5 UI tests (`tests/ui/`)
`pytest-qt` drives widgets offscreen: panels render, controls change view-model state, long operations don't block the UI thread, error states display a child-friendly message.

### 2.6 Learning tests (`tests/learning/`)
Deterministic (fixed seeds) checks that algorithms actually learn on synthetic environments: e.g. tabular Q-learning reaches the goal in a small grid within N episodes; changing the reward changes the learned policy (DESIGN.md §17 item 10). Marked `slow` where needed but still mandatory in the regression gate.

### 2.7 Manual verification
For anything not automatable (look and feel, real-emulator behaviour on the user's PC), the task records a numbered manual procedure with expected results. A task depending on it is `Done` only after the procedure has been carried out and its outcome recorded.

## 3. Test doubles

- **Fake Emulator adapter** – an in-process implementation of the emulator adapter interface backed by a small deterministic **synthetic game** (a toy racing / grid game with real "memory" bytes for position, speed, lap, lives, score). It lets every layer above the adapter be tested end to end, including the Game Understanding Engine discovering those variables without being told where they are.
- **BizHawkSimulator** – a Python peer speaking the bridge protocol with switchable faults, used by the adapter and service tests (`src/retro_ai_lab/emulator/bizhawk/simulator.py`).
- **Lua script hosts** – `lupa` runtimes with stubbed emulator globals that run the real bridge scripts (`tests/unit/emulator/*/lua_host.py`).
- The Fake Emulator ships in `src/retro_ai_lab/emulator/fake/` because it is also the app's practice console; `src/retro_ai_lab/testing/` holds the adapter contract tests.

## 4. Coverage of each task's test plan

Each task's test plan must address, where relevant:
normal operation · expected behaviour · invalid input · unexpected input · edge cases · failure handling · data integrity · integration · regression · performance · UI behaviour.

"Not relevant" is allowed per item but must be stated, not omitted.

## 5. Quality gates

A task may be marked `Done` only when all of these hold:

1. Every test in the task's plan exists and passes (100%).
2. The full regression suite passes (100%), including lint and type checks.
3. CI is green on both Windows and Linux.
4. Any exclusions are recorded with justification and a covering manual procedure.
5. Every acceptance criterion maps to at least one test or manual check.
6. The application still launches (smoke test, from the task that creates the app shell onward).
7. Docs (`TASK_TRACKER.md`, `CHANGELOG.md`, and `ARCHITECTURE.md` if structure changed) are updated.

## 6. Prohibited practices

Skipping or disabling failing tests · `xfail` on a real failure · weakening assertions · swallowing exceptions to make a test pass · test-only branches in production code · marking unfinished functionality complete · moving forward with a known regression.

## 7. Flaky tests

A flaky test is a failing test. Fix the cause (usually timing, ordering or unseeded randomness). Use fixed seeds and injected clocks; never add retries to hide flakiness.

A failure by chance is traced to what the chance decides before anything is rerun. T-1102: a UI test that trains unseeded, as the app does, failed about one run in twenty after T-1099 made goes longer; a tracing copy run 141 times showed the long look changing the kind of a taught, unconfirmed value in the runs with long goes. The trace found a real fault beside it (the long look changed confirmed guesses too), which was fixed. The test itself is not changed without the user's word. He gave it for one change (T-1104): the test confirms the value before it trains, and what it had shown on the unconfirmed value became a test of its own with no training in it.

A rule about what the AI believes is measured on both kinds of game before it ships, the built-in practice game through the app's own services from a clean memory and the real-game bench, and a rule that passes its tests and fails either measurement is not shipped. T-1105: the first rule kept the practice racer's life count in five runs of five and passed the suite; on the real game it tripled the wrong life counts, so it was replaced and both were measured again.
