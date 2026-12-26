# The way out of an emptied room

Status: draft, 26 December 2026. For T-1250 on. Boss asked for an AI that plays by
skill in games whose enemies react; this is what stops it next.

## What happens now

With lessons (T-1243 to T-1249) the AI clears the first room of Smash T.V. on Boss's PC
in nearly every go, by about step 600. The room then stands empty with one of its doors
open. Nothing it can do in the room pays, so its lessons tell nothing, its brain wanders,
and 600 steps on the go ends for nothing gained. In six goes of nine it never left the
room; the two in which it did were the two best of the night (123,100 and 99,570 points
against about 55,000).

Its searches for a way on (T-1018) do not help: they are for games that scroll. They ask
for ground the life has not been on, and count a standstill by the place on that ground.

## Goals

1. Where a score that pays for every rise has stopped rising on a screen that does not
   scroll, the AI looks for a way to another screen and takes it.
2. It works in any game of rooms: no place, door, colour or game is named in the code.
3. It costs little where there is no way out: a search is rare, and rarer after each one
   for nothing.
4. Games with ground to cover are not touched.

Not a goal: choosing between several ways out, a map of rooms, finding keys.

## How a way out is told

A room is left when the picture becomes another one and stays another: most of what is
drawn differs from the picture at the save. The player walking about, shots and blood
change little of it: 1.6 to 9% of the picture's 8 by 8 blocks on Boss's PC. A life lost is
no way out, and a try in which one goes is thrown away. A screen the AI knows from before
play or from after a game over (T-1216, T-1165) is no room either.

## Ways to look for it

- **A. Two legs (chosen).** From a save, off the record: hold one of the directions until
  the wall is reached, then hold another for as long. A second leg that leans on the wall
  slides along it and falls through any opening in it, so 8 first legs and 8 second ones
  reach every door in the middle of a wall or at its end. 64 tries of 120 steps took 47.6
  seconds on the PC with a picture at every step, and should take about 20 with one at the
  end of each leg.
- **B. The brain learns it.** Pay it for a new room. It would have to find the door by
  chance first, and it has not once walked past the middle of the screen towards it.
- **C. Look for the word or the arrow.** Reading EXIT is naming a game's own sign, and
  another game has another.

## The parts

1. **When.** The value that pays for every rise (`RewardService.paid_score`) has not risen
   for some 60 own steps, the ground has not scrolled for a good while (`Ground.still`),
   moments may be saved, and no list of moves is being played. After a search for nothing
   the wait doubles; a rise of the score sets it back.
2. **The search.** The two legs, the one that led out last time first, then second legs
   that lean on the wall the first one goes to, then the rest. It stops at the first try
   whose picture is another room, and asks once more, played on 20 steps, that it stays so.
3. **Taking it.** The game is put back and the moves are played through the ordinary step,
   as a way past is.
4. **The log** says so in plain words, once at the first.

## Still open

The probe on Boss's PC did not get to run in a cleared room (its trigger was wrong twice).
What has to be known before building: that leaning on the wall does slide through the
door, how much of the picture another room changes, and how long the walk through a door
takes until the next room can be played. It needs about ten minutes on the PC.
