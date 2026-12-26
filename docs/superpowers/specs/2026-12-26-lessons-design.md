# Lessons: the AI tries every move from the same moment and learns which was best

Date: 26 Dec 2026. Follows `2026-12-19-firing-lines-design.md` (stage 4).

## Intent

In games whose enemies come at the player the AI should play by skill. After stage 4
and T-1239 to T-1242 it knows where it is, which way its shots go and what to aim at,
and on Boss's Smash T.V. it still scores no more than random buttons do (26 Dec: 29,000
to 59,000 points per 1,000 play steps by the half hour, against 48,000).

## What was measured (free console shooter, scratch set-ups, 26 Dec)

Points a go, 20 goes each unless said, at most 2,400 frames a go. Random buttons made
171 to 243.

1. **The controls allow far more.** Choosing each move by playing the same moment with
   every move, from a save, and taking the best: 550 to 725 (16 goes).
2. **One step of a move says nothing.** Each move for one step and the same random moves
   after it: the best move by one such try was worth 0.10 when judged by other tries.
   Each move held for 8 steps and 16 random ones after it: 0.70.
3. **What the brain sees is too rough.** A network was fitted to lessons and judged on
   goes it never saw (gain of the move it picks; the best possible is 1.37): with what
   the brain is told today 0.22 to 0.32, no better than always making the same move
   (0.43); with the place and size of each thing round the player 0.70 to 0.75.
4. **It is enough to play well.** The network fitted to 32 goes of lessons, playing
   alone with nothing tried: 447 to 465. To 8 goes (1,159 lessons): 398.
5. What a lost life counts for (1.5 or 5 rises of the score) made no difference there.
6. Half the moves in each lesson (3 of 6, drawn by chance): 405. Without where things
   will be 8 steps on: 369.
7. How fine the view is matters little: five grids tried on the same lessons came out
   within 0.71 to 0.78 of each other's gain, so the smallest is taken.
8. On Boss's PC, with two games running, a frame off the record takes 0.6 ms and a load
   68 ms; the AI has 27 moves in Smash T.V. A lesson of all of them is about 3.5 s, one
   of 9 about 1.2 s.

So two things are missing together: an exact view, and a teacher that can tell which
move it was. Either alone has not been shown to be enough.

## Goals

1. In a game with a score to go by, the AI now and then plays the moment it is at with
   several of its moves, off the record, and notes what each came to: a **lesson**.
2. A small network of its own learns from lessons which move is best, from **the exact
   places** of the things round the player.
3. Once that network has shown on lessons it had not learned from that its choice is
   worth more than a move at random and more than the ordinary brain's, it chooses the
   moves the ordinary brain would have chosen. If that stops being so, the brain does again.
4. What it learned is saved with the AI and goes on from there.

## Non-goals

- No rule about shooting or enemies; no pay besides the score and the lives.
- The remembered way, going back for a lost life and the ordinary brain stay as they
  are. Games with ground to cover are not touched (goal 3 and the gate below).
- No new screen or setting. The log says in plain words what it does.

## Constraints

- Generic: nothing about any game is named in the code.
- The same limits on the console's time as going back has (T-1233), so that the AI goes
  on playing; and nothing off the record is counted as play, reward or a lost life.
- Everything the tries change is put back.

## Approaches

- **A. Lessons and an exact view, in a player of their own beside the brain (chosen).**
  Shown to work above. It costs console time, and it only takes over where it has shown
  itself better, so no other game can be hurt by it.
- **B. The exact view as more inputs of today's brain, no lessons.** No console time.
  Tried in
  scratch (26 Dec, three seeds, a move held for 4 steps, only the score and the lives as
  its pay): 170 to 200 after 10 goes of play, 197 to 360 after 20 to 50, no better with
  more of it. Better than random buttons, not as good as lessons, and 20 goes are about
  what Boss's PC plays in an hour and a half. It may help later as a second teacher.
- **C. Try every move at every step and never learn.** The best scores of all, but the
  game would crawl on a real emulator, and it is not learning to play.

These are Claude's choices under Boss's standing instruction to decide and go on.

## The parts

1. **The exact view** (`learning/places.py`). From the screen watch's box and tracks: a
   grid of 11 by 11 points round the player, finer close by, for each size of thing (up to 6, 9, 15 and 30
   pixels) and for its own shots; each thing is shared between the four nearest points.
   A second grid holds where each will be 8 steps on, by its own speed on the screen.
   Then where the player is across the screen. The numbers do not depend on which
   values the AI believes in, so they mean the same in every run.
2. **A lesson** (`training/lessons.py`). From a save: each of some moves (all, or
   `MOVES_A_LESSON` drawn by chance where there are many) held for 8 steps, then the
   same 16 moves drawn by chance. What it came to is the number of steps the score rose
   in, less `LIFE` for a life lost, where the try ends. Read from the values the AI
   takes for the score and the lives.
3. **The learner of lessons.** A network (the app's own `Network`) trained on what each
   move came to against the lesson's mean. It learns between
   goes, and each lesson of a go is first a test of what it knew before the go: what its
   choice came to there against the average move and against the brain's. That is its
   proof.
4. **In a go.** Every 4th step of the AI's own it chooses, and holds that. Lessons are
   asked at such steps, within the time limit, in games where the score pays (the row
   "score rises", T-1089 and T-1226).

## Left to the builder

Names, how many lessons are kept, how often the network trains, the log lines.
