# Firing lines: let the AI see an enemy on the line it can shoot along (Stage 4)

Date: 19 Dec 2026. Follows `2026-12-19-own-play-design.md` (stages 1 to 3).

## Intent

In games whose enemies come at the player (Smash T.V., Balloon Fight, Bubble Bobble),
the AI should learn to play by skill, not by replaying a remembered route. Boss's
video of Smash T.V. (19 Dec) showed the AI learning to move so as not to die, but its
kills "look like luck while moving and shooting". It does not pick up that shooting an
enemy kills it and the score goes up.

The game's score already pays the AI for each kill (+5 a rise of the score row). What
is missing is sight: the brain cannot tell that an enemy is on a line it can shoot
along, or which way its shots go. So it cannot link "enemy lined up, press fire that
way" to the score that follows.

Boss chose (19 Dec): **give it the sight only; the game's score stays its only
teacher.** No bonus for hits, no rule about shooting.

## What the brain sees today

For the nearest moving thing and the nearest thing found to hurt (an enemy or a
hazard), the screen seats give the distance across in 5 bands (far/close before,
level, close/far after; level is within 8 pixels, close within 48) and up or down in
3 bands (`training/vision.py`, `ScreenWatch.parts`, `side`). So "straight left, right,
above, below" can be told apart in part; the four diagonals cannot. Nothing says which
way the player's shots go. Up to 12 screen seats fit in a state (`SCREEN_SEATS`,
`learning/state.py`).

## Goals

1. The brain sees, for the things found to hurt within reach, whether one is on one of
   the lines the player can shoot along, and which line (of up to 8: left, right, up,
   down and the four diagonals). The nearest such thing counts.
2. The brain sees which way the player is shooting now, when it can tell.
3. Which lines exist, and which way the player shoots, are found out by watching the
   player's own shots on the screen, not written in for any game. In Smash T.V. (Boss,
   19 Dec) the shot goes the way the stick points as fire is pressed, diagonals
   included (up + left + fire); other games aim differently (Bubble Bobble's bubbles go
   only left or right, the way the player faces), and the same code must serve both.
4. In a game where the AI never sees its own shots (Mario without fireballs, Balloon
   Fight), nothing changes: no new seats, so its states do not grow.

## Non-goals

- No pay for hitting, lining up or aiming. The score pays, as it does now.
- No change to how the score, lives or the remembered way work.
- No rule naming a game, a button or a sprite. Everything is generic (standing rule).
- Not the speed of learning in general (exploration rates, the learner itself).

## Anti-goals (failure even if it works)

- The brain's state grows so much in non-shooting games that they learn more slowly.
- A thing the player fires is taken for an enemy, or for the player itself, and
  changes what "the nearest thing that hurts" or "the player" is.
- The AI is told where to shoot rather than shown where things are.

## Approaches considered

1. **Aim from the stick (last direction held).** Cheap, and right for Smash T.V. as
   Boss describes it. Wrong for games that aim another way (facing only left or right,
   locked aim, a second stick), and it says nothing about whether the game shoots at
   all, so the seats would appear in every game.
2. **Aim from the shots seen on the screen (chosen).** A shot is a new thing that
   appears next to the player just after a press and moves away fast in a straight
   line. Its direction is the aim; the directions seen over time are the lines the
   player can shoot along; a game where none is ever seen gets no seats. Right whatever
   the controls are. More work: shots are small and fast, and the watch must be able
   to pick them out.
3. **Both: shots when seen, else the stick.** Brings back approach 1's problems in
   every game where shots are missed.

Chosen: 2, because it is the only one that is right across games and keeps
non-shooting games as they are. (Boss picked "sight only" and all 8 directions; the
approach is my call.)

## The design

### Seeing the player's shots

- A shot: a thing that first appears within a short reach of the player's box, not of
  the player's own colours, within a few steps after a press, and then moves away from
  the player in a near-straight line faster than the player moves.
- Its direction is put in one of 8 directions (by the angle of its motion, 45° each).
- The watch keeps, per go and across goes for this game, how often each direction has
  been seen. A direction counts as a **line** once seen at least a few times. The
  game is a **shooting game** once any line counts.
- The press that came before a shot is noted with it, so the aim can be read as "the
  direction of the last shot fired" and, once the link between held buttons and shot
  direction is clear, as "the direction the shot would go with what is held now".
- Shots are the player's own: they are kept out of "the nearest moving thing" and
  "the nearest thing that hurts", and never become the player.

### What the brain is given (only in a shooting game)

Two new screen seats:

- `screen:line` — of the things that hurt within reach, the nearest one that lies on
  one of the counted lines: which line, or none when no such thing is on any line (my
  call, after the builder check: in Smash T.V. many enemies are on screen, and the
  nearest one is seldom the lined-up one). "On a line" means within a small distance of it, the same
  tolerance as "level" today (8 pixels), measured square to the line, so a diagonal
  line needs |dx| and |dy| about equal.
- `screen:aim` — whether the player's aim is along that same line: yes, no, or not
  known.

The existing seats stay as they are. The line seat has at most 9 values and the aim
seat 3, so a state grows by at most 27 times in a shooting game and not at all
elsewhere.

### Success, as it will be judged

On Boss's PC, the usual one-hour side-by-side check of Smash T.V., Balloon Fight and
Bubble Bobble against the stage 3 results:

- Smash T.V.: the game's score from own goes rises over the hour. And the share of
  score rises that come within a short while after a step where the line seat had a
  thing on a line and the aim seat said yes is above the share of all own steps where
  the seats said so (chance), and higher in the last third of the hour than in the
  first (my call: one run, two log counts, no extra run with the seats off).
- Bubble Bobble: its lines come out as left and right only.
- Balloon Fight: no seats and no moves added unless its own test says it uses
  diagonals; its results are unchanged within the usual spread.
- Smash T.V. finds that it uses diagonals, and its counted lines include diagonals.

## Moves the AI can press

The AI's moves today are nothing, one button, or one direction with one other button
(`ActionSpace.from_buttons`, `learning/actions.py`). No move holds two directions, so
in Smash T.V. it can neither walk nor shoot diagonally, and the four diagonal lines
could never be seen.

Boss decided (19 Dec): the AI works out for itself which games use diagonals; it is
not set for any one game. So:

- The AI tries two directions held together (each pair of a vertical and a horizontal
  direction) from the same saved spot as each direction alone, as its other button
  experiments do, and reads the player's position (the believed position values, and
  the screen where it sees the player).
- Where holding both moves the player differently from either alone (it changes both
  axes, where each alone changes one), the game **uses diagonals**. Only then are the
  diagonal moves added: two directions, and two directions with each other button.
- A game that does not (Mario: up + right moves as right does; Balloon Fight) keeps its
  moves as they are, so its brain and remembered way are untouched.
- Adding moves changes the menu, so a brain and a way remembered with the old menu are
  handled as the app already handles other controls (the way is forgotten; the
  builder checks what the brain does and keeps what it has learned for the old moves
  where it can).
- The finding is saved with what the AI knows of the game, and the log says it in a
  line ("Holding two directions together moves the player both ways at once, so the
  AI can now press diagonals.").

## Constraints

- Python and the existing screen watch, tracker and state encoder; no new
  dependencies.
- Tests first, 100% passing, no test weakened; the protected tests in the handoff stay
  as they are.
- Generic: no game names in the code.
- PC checks stay short (one hour, three games side by side).

## Left to the builder

- How shots are picked out of the looks (the screens come from a short capture run
  on Boss's PC, my call: one go of each of the three games, a screenshot at every look
  and at every frame for a few hundred frames, with presses logged; it is the first
  task): the tracker may lose small fast things
  between looks (it allows a jump of 24 pixels; the watch looks every 2 steps), so a
  shot may need to be seen as a change next to the player between two looks rather
  than as a track. A spike on real screens from the PC (the run keeps screenshots)
  should settle this before the tasks are fixed.
- The exact reach, speed and "a few times" thresholds.
- Whether the aim is read from the last shot or from the held buttons once the link is
  clear, and how long a last shot's direction stays the aim.
- How the line and aim seats are named in the log and the brain's panel.
- Splitting the work into tasks (the capture run; the diagonal test and moves; seeing
  shots; counting lines; the two seats; keeping shots out of the other seats; the log
  lines; the PC check).
