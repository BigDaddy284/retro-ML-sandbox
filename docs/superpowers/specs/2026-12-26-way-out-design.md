# The way out of an emptied room

26 December 2026. For T-1250 and T-1251. Boss asked for an AI that plays by
skill in games whose enemies react; this is what stops it next.

## What happens now

With lessons (T-1243 to T-1248) the AI clears the first room of Smash T.V. on Boss's PC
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

## What the PC showed (26 December, probes 1 to 5)

- From the empty room, holding right from the middle walked through the EXIT door in 25
  steps. It lets the player in a little above where he stands at the wall: 146 went
  through, 149 and 150 did not (three cases).
- Share of the picture's 8 by 8 blocks that differ from the picture at the save: at most
  0.09 in the same room, 0.03 after a life lost, 0.63 on the map screen that comes after the
  last kill, 0.83, 0.88 and 0.89 at 20, 40 and 80 steps after going through the door.
- The map screen comes and goes by itself, whatever is held. After the door the screen
  scrolls for more than 80 steps before the player can be moved.
- Of 56 tries from a room with one soldier left, 8 shot him: the score rose.

## How a way out is told

A try has found something when, with no life lost,

- the picture is another one: half of its 8 by 8 blocks or more differ from the save's, and
  still do 20 steps on; and it is no screen known from before play (T-1216); or
- the score rises. That is no way out, but it is what was missing, and it is taken.

Before the tries the same moment is played with nothing held. If the picture becomes another
one then too, the game is changing it by itself (a map, a cut scene, a moving background),
and nothing can be told by it: there is no search.

## Ways to look for it

- **A. Two legs (chosen).** From a save, off the record: hold one of the directions, then
  another. A second leg that leans on the wall slides along it and falls through an opening
  in it. All single legs first, since the one door that was tried needed only one; then the
  second legs from where each first one ended, but never straight back.
- **B. The brain learns it.** Pay it for a new room. It would have to find the door by
  chance first, and it has not once walked past the middle of the screen towards it.
- **C. Look for the word or the arrow.** Reading EXIT is naming a game's own sign, and
  another game has another.

## The parts

1. **The search** (T-1250, `training/way_out.py`): `find_way_out`. Moves are held for 10
   steps with one request, and a picture is taken after each. First legs of 80 steps, second
   ones of 60, 15 seconds at most (the time every search has).
2. **When, and taking it** (T-1251): `WayOut` says when a search is due: the value that pays
   for every rise (`RewardService.paid_score`) has not risen for 60 of the go's own steps, on
   a screen that has stood still for a good while (`ScreenWatch.still`), while no list of
   moves is being played. After a search that led to no other room the wait doubles, up to
   480 steps, for the goes after it too; a room found sets it back to 60, and one that
   tried nothing, as the game was moving by itself, leaves it (T-1253). So a game without
   rooms is searched a few times and then nearly never. The moves found are played through
   the ordinary step, as a way past is, and the log says so in plain words.

## Not in it, and why

- A race has no saves and so no search: an AI judged alone will not leave the room yet.
  Playing the way that last led out without a search could come next.
- Which way is best where a room has several doors: the first one found is taken.
