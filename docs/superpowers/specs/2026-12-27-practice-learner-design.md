# A learner that lives on practice

Status: proposal, 27 Dec 2026. Boss has been asked whether to replace the learner; nothing is built until he answers or an off-by-default part is ready to show.

## Why

Boss asked whether the AI will ever work or whether we are adding band-aids for ever. A plain, well-known method (PPO) was set against the app's learner from the same starts. Points a go, playing alone:

| | Random buttons | The app's learner | PPO |
|---|---|---|---|
| Free shooter | about 150 | 313 | 1,725 (four emulators, 92 minutes) |
| Smash T.V. | 30,500 | 32,100 to 34,600 | 51,000 (with the app's search for the way out) |
| Balloon Fight | 3,075 | 950 | 6,775 ± 1,942 |

In three hours of the free shooter's clock the app plays about 10,700 steps of its own, 7% of the frames. PPO learns from every step it plays, and needs hundreds of thousands. One run of each, unequal times; the score and lives were pointed out to PPO by hand.

## Goals

- A learner that sees the picture and is paid for the game's score alone, working from what the app finds by itself (score, lives, live moves, start of play, game over).
- Most of the emulator's time goes to steps that are learned from.
- Any game with a score that rises in play. Nothing named, nothing set by hand.

## Not goals

- Games without a score, and long adventures.
- Changing how a remembered route is played in games that play the same every time.

## What stays, what goes quiet

Stays: the link to the emulator, finding the score, lives and moves, starting play, telling a game over, the search for the way out, remembered routes, the panels.
Goes quiet while this learner plays: lessons, aiming inputs, questions about firing, going back after a death. They stay in the code until the new learner has won on Boss's PC, and are then taken out.

## Approaches

1. **PPO as the learner, in NumPy (chosen as the proposal).** Tested today through the app's own services. Nothing new to install.
2. The app's screen network fed with more practice. Less new code, but it learns from old steps with a value for each move, which was not tested at this amount of practice.
3. Keep the lessons learner and tune it. A week of this gave small steps.

## Order of work

1. The network and its sums (forward, backward, one round of study), tested against finite differences.
2. A practice loop on one emulator: eight places of the game kept as saves, 128 steps in each, then a round of study.
3. Its pay from the app's own score and lives, a game over from the app's own signs.
4. The search for the way out inside the practice loop.
5. Saving, going on in the next session, and playing alone in a race.
6. Several emulators at once, only as many as the PC has room for, and a cheaper picture: at 4 frames a step EmuHawk makes 1,004 frames a second without a picture and 341 with one.

## When to stop

After step 5 it plays Smash T.V., Balloon Fight, Bubble Bobble and one Mario-type game against the app's learner and against random buttons that change every step, with equal time, three runs each. If it does not beat both on at least three of the four by more than twice the standard error, that is reported to Boss as it is, and no patches are added to make it look better.
