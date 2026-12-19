# The AI plays by skill, not by a remembered route: design

19 December 2026. Asked for by Boss; written by Claude with the Superpowers brainstorming skill.
To be built on top of T-1178 (Fix 15, PR #414) once that is merged.

## Why

Boss, 19 Dec: "i thought the app was learning how to play the game and understanding things
like enemies", and "games like Mario where every time you start a level the level plays the
same, remembering a path is fine ... the games it's struggling with are ones with mini ai
enemies that follow you and act differently each time".

What the app does today:

- Every go begins by playing the best route it remembers from the saved start
  (`training/route.py`, the "way"), move for move. The learning brain is only asked for a
  move once the route has run out. The brain does learn from the route's steps, but it does
  not choose them.
- When a life is lost the go puts the game back to a saved moment and tries other moves
  until one keeps the life (`training/search.py`). What works is added to the route.
- So a go's score is the route's score. On the four-hour run of 18 Dec, Smash T.V. replayed
  one finished game 53 times, and Bubble Bobble and Balloon Fight settled the same way.
- The brain on its own is weak. The real-game bench's last check (the brain's best move, no
  route, no going back) has been **below random buttons** on Airstriker at every
  measurement recorded in the tracker (T-1096 to T-1112). Nothing in the app shows this
  figure: the log and the window show only the goes as played, route and all.

That last point shapes the whole design. Handing the brain more of each go is easy; it
would also drop scores to below random buttons unless the brain gets better. The work is
therefore to make the brain's own play visible, give it most of the practice, and then fix
what stops it learning, in that order, with each step measured.

## Goals

1. In games with enemies that react, most of each go is played by the brain choosing from
   what it sees, and the brain's own play gets better over a session.
2. The app says, in plain words, how well the AI plays on its own, apart from what the
   route scores.
3. Games with a fixed layout, where the route keeps getting further, keep using the route.
4. Generic: nothing about any named game. The app works out which kind of game it is on
   from what happens, not from a list.

## Non-goals

- Removing the route or going back. They stay, as aids.
- A new learning algorithm or a new dependency. The brains stay the table, the first
  network and the screen network, in NumPy.
- A third practice game (Boss's standing rule). Tests use the two practice games and small
  made-up games inside test files, as existing tests do.
- Fixing game-over detection on title screens (handoff item 2). Separate work.

## Anti-goals

- Scores that look good because the route is replayed while the log calls it learning.
- A change that makes fixed-layout games worse (the practice hopper and racer benches must
  not get worse).
- A switch Boss has to set per game.

## Constraints

- CLAUDE.md: one task at a time, a tracker section before code, tests first, 100% pass.
- Boss's PC is the judge (nine-game NES panel; Smash T.V., Balloon Fight and Bubble Bobble
  are the reactive three). PC runs cost credits: short and purposeful.
- Saved brains and saved routes from before must still load.
- A replay from a save state is exact: the same moves give the same game, "reactive"
  enemies included. The route therefore never fails by surprise; it fails by ending at a
  game over with nothing left to improve. Variety has to come from the brain's own moves.

## Approaches considered

**A. Cap the route.** A route may fill at most a set share of a go; the brain plays the
rest. Simple, and it answers "the brain plays most of each go" at once. But the cut is
blind: it throws away route that still helps in a fixed-layout game, and it does nothing to
help the brain learn. Scores fall to the brain's level, which is below random today.

**B. Route while it helps, own play when it has stopped helping (chosen).** The app keeps
score of the route itself. While the route is still getting further from go to go, goes are
played as now. Once it has stopped (the signs Fix 15 already counts: played whole for no
better result, taken back, let stand), most goes become *own-play goes*: the route is
played only up to a handover point picked afresh each go somewhere along it (the start
included), and from there the brain plays, with no going back. Each own-play go therefore
starts the brain in a different part of the game, which is what gives it practice against
enemies in many situations rather than only at the route's end. A share of goes stays
route-led so a route can still grow if the brain finds something new. This is the known
method of learning from one demonstration by starting from points along it (Salimans and
Chen, 2018), fitted to what the app already has.

**C. Drop the route in reactive games and teach the brain by copying it.** Train the brain
to imitate the route's moves, then let it play alone. The brain already learns from every
route step, and it still plays below random, so this is what is failing now; and the routes
in these games are stitched from retries, which play badly straight through (Balloon
Fight, handoff item 3).

B is chosen (Claude's call, under Boss's "you make the best call"): it is the only one that
keeps the route where it works, takes it away where it has stopped working without naming a
game, and puts the brain in front of varied situations.

## The design

Three stages, each one or more tracker tasks, each measured before the next begins.

### Stage 1: the AI's own play is measured and shown

- An **own-play go** is a go from the saved start with nothing played from the route, no
  going back, no searching and no looking ahead. The brain chooses every move, exploring
  as it normally does, and learns from the go as from any other.
- Once goes can go back, every fifth go is an own-play go (the builder may tune the
  share; it must be a named constant). The route is neither played nor changed by it.
- The go's end line in the log and the go's record say that it was the AI's own play, and
  the log keeps a running line in plain words, for example: "On its own, with nothing
  remembered and no going back, the AI's last 5 goes: 310 steps and 2 lives lost a go on
  average, paid 41.0 (the 5 before: 180 steps, 3 lives, paid 22.5)."
- The real-game bench reports the same split, by the game's true score: route-led goes and
  own-play goes separately, by thirds of the run.
- Measurement on Boss's PC straight after: the three reactive games, an hour each, own-play
  goes early against late. This is the baseline everything after is judged by.

### Stage 2: the brain plays most of each go where the route has stopped helping

- The route keeps a plain count of how it is doing: **getting further** (a go within the
  last few made it better) or **stopped** (it was played whole for no better result,
  taken back, or let stand, per T-1177/T-1178, with no better go since).
- While it is getting further: as stage 1 (route-led goes, one own-play go in five).
- Once it has stopped, of every five goes: one is an own-play go from the start as in
  stage 1 (so the stage 1 figure goes on being measured the same way, and only these goes
  feed it), three are **handover goes**, and one stays route-led, with going back, so the
  route can still improve; a go that makes it better puts it back to "getting further".
- A handover go plays the route up to a handover step drawn at random along it (a wake
  press never left half done), then the brain plays to the go's end with no going back.
- The brain learns from the replayed steps of a handover go as it does from any route
  step today. Whether that swamps its own moves is a stage 3 question, not changed here.
- "Stopped" is not written down with the saved route (no change to the file). After a
  restart the route is taken as getting further and found stopped again by the same signs.
- T-1178's signs (`let_stand`, the count of takings back) are on branch
  `claude/t1178-way-stuck` until PR #414 merges; stage 2 is planned against that code.
- A handover go never changes the route: not shortened, not replaced, not counted as
  "left the way" for T-1167, not a trial for T-1168/T-1177. Only route-led goes do.
- Fixed-layout games: the route keeps growing level by level, so they stay route-led until
  it stops, which is the point at which the route has nothing more to give anyway.
- The log says which kind of go each was and why the balance changed, in plain words.

### Stage 3: what stops the brain learning, fixed by evidence

Not designed in detail here on purpose: what to fix depends on what stages 1 and 2 show.
The tracker already names suspects (the reward is dominated by guessed "progress" values;
a lost life costs more than a kill earns, so the brain learns to hide; the AI's "score"
guess is often not the game's score; which of the three brains is in use). Each fix is its
own task, found with the systematic-debugging skill, and judged by the own-play figure of
stage 1 on the reactive three and by the real-game bench's check against random buttons.

**The aim for the whole piece of work:** on the reactive three, own-play goes late in a
session clearly better than early in it, and better than random buttons through the same
controls; the practice benches and the other six panel games not worse.

## Left to the builder

- Exact constants (the one-in-five share, how many goes "the last few" is), each named and
  tested.
- Where the go kind is decided (expected: `TrainingService`, which already builds the
  runner per go and owns the `Route`) and how the runner is told (expected: arguments to
  `EpisodeRunner.begin` or its constructor, alongside `route=` and `ways_per_go=`).
- How the record and the window show an own-play go, within the existing go record and
  log; no new panel.
- The made-up game used in tests for "enemies that react" (inside the test file).

## Risks

- Scores as played will fall on the reactive games when stage 2 lands, because goes stop
  being replays. That is expected and is the honest figure; the best replayed score is not
  lost (the route is kept and still played one go in five).
- The order is fixed: stage 1, its baseline, stage 2, then stage 3. Claude decides when a
  stage is done (Boss: "you make the best call"); nothing waits on Boss except connecting
  his PC for a run. Where the PC is not to be had, the real-game bench (Airstriker) stands
  in and the PC run follows.

## Calls made by Claude, for Boss to overrule

- Approach B, and the three stages in this order.
- One own-play go in five, always; three handover goes in five once the route has stopped.
- Own-play and handover goes do not go back when a life is lost.
- Scores as played are allowed to fall on the reactive games while the brain learns.
