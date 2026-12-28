# Retro AI Lab

An emulator-based machine learning sandbox that lets children train an AI to play retro video games by choosing goals and adjusting rewards, with no code and no hexadecimal.

> Status: **alpha.** Phases 1–8 of [`DESIGN.md`](DESIGN.md) are implemented and tested on the built-in practice console (Toy Racer); the BizHawk and mGBA bridges are tested against simulators and wait for a run on a real emulator (see `docs/`). Task-by-task detail is in [`TASK_TRACKER.md`](TASK_TRACKER.md).

## Documents

| Document | Purpose |
|---|---|
| [`DESIGN.md`](DESIGN.md) | Product vision and requirements (source of truth for *what* to build) |
| [`CLAUDE.md`](CLAUDE.md) | Rules for the autonomous developer (source of truth for *how* to build) |
| [`DEVELOPMENT_RULES.md`](DEVELOPMENT_RULES.md) | Day-to-day workflow, task template, Git workflow, stop conditions |
| [`TASK_TRACKER.md`](TASK_TRACKER.md) | Task list, current task, test results, commits, blockers |
| [`TESTING_STRATEGY.md`](TESTING_STRATEGY.md) | Test architecture and quality gates |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Module layout, interfaces and recorded architecture decisions |
| [`CHANGELOG.md`](CHANGELOG.md) | Notable changes per task |

## Setting up on Windows

### Option A: the built app (no Python needed)

Every change to `main` builds a Windows app on GitHub. Signed in to GitHub,
open the repository's **Actions** tab, click the newest green **Package** run,
and download **RetroAILab-windows** under *Artifacts* at the bottom of the page.
Only the three newest builds of `main` are kept; older ones are deleted after each build.
Unzip it anywhere and run `RetroAILab.exe` (SmartScreen may ask once because
the app is unsigned: *More info > Run anyway*). The emulator bridge scripts are
inside that folder at `_internal\retro_ai_lab\emulator\bizhawk\retro_ai_lab.lua`
and `_internal\retro_ai_lab\emulator\mgba\retro_ai_lab.lua`. GitHub keeps each
build for 14 days, so fetch a fresh one when it is gone.

### Option B: from source with Python

If the PC cannot reach PyPI (pip times out), use option A instead. Once:

1. Install Python 3.11 or newer from <https://www.python.org/downloads/> and
   tick **Add python.exe to PATH** in the installer.
2. Get this repository onto the PC (GitHub's **Code > Download ZIP**, unzipped,
   or `git clone`).
3. Open a Command Prompt in that folder (type `cmd` in the folder's address bar
   in Explorer) and run these three lines one at a time, pressing Enter after
   each and waiting for the prompt to come back. The second takes a minute or
   two and prints a lot.

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -e .
   ```

Every time after that, in a Command Prompt in the same folder:

```
.venv\Scripts\activate
retro-ai-lab
```

The desktop window opens with the console box at the top. To play on a real
emulator, follow [docs/BIZHAWK.md](docs/BIZHAWK.md) or
[docs/MGBA.md](docs/MGBA.md).

The Windows build shows a small "starting" window as soon as it is started and
closes it when the main window is up. The first start after unzipping a new
build can take a minute, because Windows reads every new file once; the
starting window says which of four steps it is on, so wait for it rather than
starting the app a second time. Later starts are much quicker.

If the app does not appear or closes on its own, every run writes a log at
`%LOCALAPPDATA%\RetroAILab\logs\retro-ai-lab.log` (paste `%LOCALAPPDATA%\RetroAILab\logs`
into Explorer's address bar); send that file with your report. The log names
each stage of the start before it begins, so its last line is the stage that
did not finish. If the window is not up after 10 seconds, or the app dies
inside one of its libraries, exactly where is written to a small file next to
the log (`start-1234.txt`), and the next time the app starts it copies that
into the log; so if it would not open, start it once more before sending the
log, or send the whole folder. While a game is
connected the log also records, every few seconds, how long the emulator took to
answer each kind of request, which is the first thing to look at if the game
runs slowly in the app.

## Running it (developers)

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
retro-ai-lab            # opens the desktop app
pytest                  # runs the test suite (headless Qt)
```

The Console list offers only real emulators. To play on the built-in practice console (Toy Racer, what the tests use) set `RETRO_AI_LAB_PRACTICE_CONSOLE=1` before starting the app.

On Linux, Qt needs `libegl1 libopengl0 libxkbcommon-x11-0 libxcb-cursor0 libdbus-1-3 libfontconfig1`; see `.github/workflows/ci.yml`.

## Playing on BizHawk or mGBA

The app connects to BizHawk's EmuHawk, and to mGBA, through shipped Lua
scripts. See [docs/BIZHAWK.md](docs/BIZHAWK.md) and [docs/MGBA.md](docs/MGBA.md)
for setup and for the opt-in real-emulator tests that verify each bridge on
your machine.

While the game runs, your own controller or keyboard in the emulator's
window plays as usual: the app only takes the pad while a button is held on
its on-screen pad. In "You play" and "With your help" the AI learns from
whatever you press, on the real controller or on screen. While you play on
BizHawk the game runs at the emulator's own pace: the app lets it run when
you press Play, only watches it (memory, your pad, a picture) a frame at a
time, and holds it still again when you press Pause, so there are no
bursts and stalls between the app's requests. On an emulator that can only
be stepped, the game keeps real time: when the link is slower than a frame,
the app asks for several frames at once (a tenth of a second at most)
rather than letting the game crawl. When the AI starts playing it holds the
game between its steps again.

### The built-in emulator

"Built-in emulator" in the Console list needs no emulator beside the app. Press
Connect, pick a game file (`.nes`, `.sfc`, `.smc`, `.md`, `.gen`, `.smd`, `.gb`,
`.gbc`, `.sms` or `.gg`), or a zip with one in it, and play with the keyboard or the
pad on the screen. Of a zip with several games the app asks which; 7z and rar
files have to be unpacked first. There is no sound and no real controller yet. The AI
practises faster here than through BizHawk: on Smash T.V. 88 steps a second
against 20 on the user's PC.

The games are run by *cores*, the files RetroArch uses. None comes with the
app, as each has a licence of its own. The app looks in its own folder `cores`
(on Windows `%LOCALAPPDATA%\RetroAILab\cores`) and where RetroArch keeps
them. When there is none it says which file it needs, such as
`fceumm_libretro.dll` for NES games, and offers **Download it**: pressed, it
gets that one file from libretro's own site (buildbot.libretro.com) and opens
your game. That is the only thing the app goes online for, and only when you
press it. A core that crashes ends the connection, not the app.

What the AI has learned about a game goes with the game file, and the built-in
emulator tells games apart by the whole file. For Smash T.V. and Balloon Fight
that is what BizHawk does too, so what the AI learned in one it knows in the
other. Where BizHawk tells a game apart in another way, the AI starts on it from
nothing here.

To see what playing costs on your PC, run the profiling tool while the
bridge script is loaded:

```bash
python -m retro_ai_lab.tools.profile_play --adapter bizhawk   # or: --adapter mgba
python -m retro_ai_lab.tools.profile_play                     # the built-in simulator, no emulator needed
```

It plays for five seconds (`--seconds` changes that) in the real window and
prints how many frames the clock managed against how many it wanted, what each
bridge command cost, what the app's own bookkeeping took per step and per
picture, and the longest stall of the window's thread.

To measure the AI itself without a game of your own, run the practice bench:

```bash
python -m retro_ai_lab.tools.practice_bench --goes 40
```

It runs the whole app on Toy Hopper, the built-in practice platform game
(gaps that need a held jump, walkers, coins), with nobody watching, and
prints how well the AI sees (how often it follows itself on the screen and
whether that really is the player), what killed it against what it thought
killed it, what it reads from memory, how far it gets, and how often going
back after a life lost found a way past. The practice game
knows the truth, so each number has it beside it. `--seed` picks another
level, `--algorithm q_table` the simple table. A go of the default 300
steps is too short to reach the end of a level: `--steps 700` gives it the
time, and the "Brain" line then says in how many goes the level was
finished and in how many of those before any life was lost. A level
finished, undone when the go was put back to a moment before its flag, and
finished again is one level, and its ground is counted once. `--no-memory`
trains without the way the AI remembers (see "When the AI loses a life"),
and `--no-standstill` without going back where a go stands still, for
comparing. `--dying-frames 200` makes the game take that many frames (1 to
255; its own is 48) from the fatal touch to the life going. Real games can
take about that long over their dying animation, and the life counter then
moves long after the mistake: what works with a short pause need not work
with a long one, so both are worth measuring. The report's first line says
which pause it ran with. `--dice 1000` gives the AI other dice on the same
level (0 to 65535; 0 is the usual): the level and the scripted first go are
the same, and what the AI happens to try is not. How a build does on one
level depends a good deal on its dice (over the 48 practice levels the same
build finished a level 423 times with one set and 332 times with another),
so a change is only called better where it is better on several sets. The first line says
which dice too. A death that had only begun when its go ended costs no life (the
next go starts from its save): the "Deaths" line counts those apart, and
not among the deaths the eyes are asked to explain. `--look-ahead` trains
as the app does and looks ahead when a thing of a kind that has cost a life
comes near (see "Before the AI loses a life"); the first line then says
"looking ahead" and a last line, "Looking ahead:", says how often it did,
how often a life would have gone and how often it found the way past
first. Without it the bench measures as it did before. On the bench a search
may make all its tries; in the app it has 15 seconds, and on a PC like the
one whose log of 27 Nov set the figures almost every search ran out of them
first. `--pc-time` gives each search those 15 seconds, timed on a clock that
the practice game moves on by what each step, screenshot, save and load
took on that PC, so the run is still repeatable; the first line then says so.

To measure what the AI learns by itself, on either practice game, run the
learning bench:

```bash
python -m retro_ai_lab.tools.learning_bench racer
python -m retro_ai_lab.tools.learning_bench hopper --goes 200
```

It trains with every helper switched off: the AI never goes back after a
life lost, remembers no way, and looks ahead at nothing. What is left is the
learner and its rewards, which is the part that has to work on any game. It
prints one line for every 25 goes (`--block` changes that), by the game's
own account: the lives lost a go, how far it got (the racer's laps and its
place on the track, the hopper's levels and its place in the level, as one
number), and the goes in which no life was lost. The last line puts the
first block beside the last. A learner that learns shows it from one line
to the next. `--goes`, `--steps`, `--seed` and `--algorithm` are as on the
practice bench; `--helpers` trains as the app does, to compare. Where the
app has moved the spot its goes start from past a life (it does that to get
a game going), each such go counts that life as lost, and a line says how
many goes that was. How far such a go got is counted from where it began:
the ground it was put past is not ground it got.

### The real-game bench

The practice games are the app's own, and a change can be right for them and
wrong for a real game. The real-game bench is the developer's check against
that. It is not part of the app: it lives with the tests, and needs the
console cores of stable-retro (Linux and macOS):

```
pip install -e ".[realgames]"
python -m tests.real_games.bench Airstriker-Genesis-v0 --minutes 90 --seed 0
```

It connects the app's own services to the game with the game already going,
as when a person starts the AI (`--start power-on` starts at the title
screen instead, menus and all), trains on its own for that long by the
console's clock, and scores the AI by the game's
real score and lives, which the app never reads. It prints what the goes
came to as they were played (play that a search put back is not counted),
and then what the AI learned: its best move with no learning and no
rewinds, beside random buttons through the same controls. For each third
of the run it also says how many of the game's score rises in the AI's own
steps came within 12 steps after a step where an enemy was on one of its
firing lines and it was aiming along it, against the share that chance
alone would give: more than chance means it is shooting what it lines up,
not hitting things by luck. It also says on how many of its own steps an
enemy was on a firing line, and on how many of those the AI was aiming
along it: those shares going up from third to third is the AI learning to
aim (T-1222; in the app, each go's line in the log gives the same
counts). `--tell
score=ram:592:u16le` tells the AI a value as a person who knew it would,
and `--value setback=-1` changes what a kind of reward row is worth, to ask
"what if?" without changing the app. Airstriker is a free homebrew game
that comes with stable-retro; no ROM is kept in this repository.

### The screen network

"How the AI learns" has a fourth choice, **Screen network**. The simple
table and the neural network are fed a handful of numbers the app has found
in the game's memory, and can learn nothing those numbers do not say. The
screen network is fed what every game shows: the screen, shrunk to a small
grey picture of 32 by 28, what changed in it since the step before, and the
buttons it last pressed. It learns from the same rewards as the others.
Nothing in it knows any game, and it is the same for a console of any
screen size.

It learns from pictures and the others from numbers, so neither can take
the other's learning along: changing to it or away from it starts the AI
afresh for this game, and the app asks first when there is something to
lose. "Choose for me" does not pick it yet. An emulator that cannot give a
picture of its screen leaves it with nothing to learn from, and the log
says so.

Measure it like any other:

```bash
python -m retro_ai_lab.tools.learning_bench racer --algorithm screen --goes 300
```

On the practice racer it learns by itself where the other two do not (see
the tracker, T-1055, for the figures). On the practice hopper it does not
yet: it gets a little further and loses more lives. That is the next work.

The app's own log does the same every five seconds while it runs: next to the
emulator link's line, an "App work" line counts the stalls of the window's
thread and names what that thread did, event by event (`on DiscoveryUpdated`),
panel refresh by panel refresh, and the picture's paint, leaving out anything
that never took a millisecond. When the window stutters, that line says which
part of the app was busy. One line says how big a game's knowledge is when it
is picked up (guesses, relationships, file size), and one per save adds how
long the save took. The AI's step is on the same line stage by stage:
`step: choose` (picking the buttons), `step: emulator` (the frames), `step:
observe` (reading the memory, with its parts as `observe: track` and the
`discovery: …` stages), `step: encode` and `step: learn`. When "Practise
fast" is not fast, those names say which stage of each step is slow.

Every go leaves two lines: "Go 12 ended by …" with the rewards that paid, and
"The brain after go 12: Simple table. Knows 840 situations … tries something
new 60% of the time. It sees 14 values: 2 positions (1 moving), 1 distance to
a moving thing, 1 life count, …". The second line is how to tell, from a log
alone, which brain the AI was using, how much it was still guessing, and what
it could see of the game. A go that lost lives says so on its line (", lost a
life 2 times, the first at step 120"), and every tenth go from the twentieth a
"Survival over the last 10 goes" line compares lives lost per go, and how many
steps the first loss took, with the ten goes before: the plain measure of
whether the AI is getting past what kills it. The same line gives the points
per go and names the reward that moved most between the two windows, so a
survival bought by hanging back ("x position goes down, -84.0 a go, was
-26.0") shows up as the trade it is. The counts are of the drops of the
value your own rewards penalise most, if you made one ("Lives goes down",
below zero; a life count or health value you penalise comes first, however
lightly, so "x position goes down" at -2 is a step back and not a death),
else of the AI's best life count and best health (yours first, if you
confirmed one), not of every guess of those kinds; the log names what is
counted whenever that changes. Beside it, when the ten goes had three deaths
or more, a line says what the AI saw a moment before them and seldom
otherwise ("Before the 12 deaths in the last 10 goes the AI saw Position at
ram[520] from x position=1 in 9 of them (15% of all steps)"), or that nothing
stood out and it may not see what kills it. Every go starts by putting the
game back to its checkpoint, and that jump is the AI's doing, not the game's:
the change statistics behind the "went up N times and down N" warnings skip
it, so a life count that only ever drops in play is not told it bounces.
Goes that end early hide lives lost, too, so the AI also looks at how a value
moves: one only ever lost one at a time and put back to its top is kept as a
life count however its ups and downs add up, and a "lives" guess that keeps
falling by more than one at a time is dropped.
The app looks at the game every few frames, and two lives can go between two
looks where two dangers lie close together; a fall no deeper than the frames
between two looks is not held against a life count while such falls are the
odd ones, at most one fall in three (T-1105).
A game that hands out extra lives makes a good player's life count go up as
often as down. So a value that has only ever moved by one, either way, through
values that lie next to each other, and changes at most once in a hundred
steps is kept as a life count as well (T-1101); one that weaves up and down
every few steps is not, and neither is one that reads 0, 1 and 255.
What the app has learned about a value it keeps the next time you start it. It
changes its mind only once it has seen the value change as often as when it made
up its mind, or 30 times (T-1259). And a count it knows is not taken for an on/off
switch because it has shown only two values so far this time (T-1258).
If three goes running lose their first life at the same early step, the app
checks whether the spot the goes start from loses it by itself (it runs the
game from there holding nothing, then holding each of the AI's buttons in
turn); when the life goes whatever is held, the goes restart from just after
that loss, once the game listens again, and the log says so. A life a held
button keeps, or one the AI loses by what it presses, is left for it to learn
from, and the start is moved at most three times from one checkpoint.

## Letting the AI start the game

Press Start in the Learning panel wherever the game is, even on its title
screen. The AI first checks whether its buttons change anything in the game.
It holds them one after another and looks at where the game ends up; where
that changes nothing (left then right can put a player back exactly where it
stood), it asks each button by itself before it decides.
A go can also look as if the game were ignoring the AI when it is not: early
on the AI knows nothing of the game and so sees nothing change, and two goes
that lose a life at once look alike. So before it presses anything to wake the
game, it goes back to the spot the goes start from and asks the game there
(T-1100). If its buttons do something there, nothing is pressed and the goes
keep starting where you had the game. The log says so: "Asked at the spot the
goes start from, the game does listen there".
If the game ignores it (a demo is playing, or the game is over), it tries
every button on the controller, one at a time, until it finds the one that
gets the game going (pressing a button again, a few times at most, when a press
changed the screen but the game still ignores it, as Start does on a title
demo, and first letting the game run a while longer, since a level's banner
can ignore every button for a few seconds), remembers it for that game, and presses it whenever the game stops
listening again. If no button works after three tries, training stops and the
Learning panel says so: get the game going yourself, or pin a spot inside it,
then press Start again. It checks again after a go that ended stuck or
with the game starting over.
Inside a go, when nothing the AI watches has changed for a while, it used to
take the screen for dead and press that button at once. Early on it watches so
little that this happens in the middle of play, and in most games Start
pauses. So it asks the game first (T-1164): if its buttons still do something
there and the press would take that away, nothing is pressed and the go plays
on ("it takes the controls away, as a pause does" in the log). If its buttons
do nothing, it lets the game run a few seconds off the record with nothing
held: a game that is only taking its time, as over a lost life, listens again
by itself, and then too nothing is pressed ("left alone they work again").
With no such button known, a go whose game still listens, or will again by
itself, is no longer ended as stuck. A screen that stays dead is woken exactly
as before.

The same question guards "game over" (T-1165). The AI calls the game over when
a value it has guessed to be your lives runs out and is set anew; a counter that
runs down and starts again looks the same. So before a go ends on one of its own
guesses, it asks the game whether the screen is really dead. If the game still
plays, the go goes on and the log says so ("this is no dead screen, the game
plays on"). A lives value you named yourself is trusted as before.

And where the game is plainly being played, that button is not pressed at all
(T-1166). The AI notes what the pad moves where each go begins; if the pad moves
the same things when the screen seems to have stopped, the game is in play ("the
game answers as it does in play" in the log). On a menu, where the pad moves a
cursor instead, the button is pressed as before. The Discovery panel's summary says
what it found ("Start gets the game going."). To practise one part of a game,
play to it yourself and press "Pin this spot" first. Each time it checks
whether the game listens, it also notes which values change while nobody
presses anything and ignore the controller (timers, enemies, a demo) and, after
two such checks, drops any "score" or "progress" guess among them. The same
goes for the value just above a clock that counts how many times the clock has
gone round (the minutes over the seconds): it changes too rarely to be caught
in the act, so the AI goes by the clock under it, and no longer takes time
passing for progress. It also drops a "progress" guess that turns out to go
up whenever a life is lost and hardly ever otherwise (the game's own "dying"
or "game over" marker): what goes up when you lose is not progress. If you
confirmed such a guess yourself it is kept, and the Learning panel asks you
about it. The Discovery
panel still lists a dropped guess, and you can put it back.

Two boxes in the Learning panel set the go timers: "Each go lasts" (40
seconds unless you change it; the way the AI plays from memory at the start
of a go, see "When the AI loses a life", comes on top) and "Give up when nothing changes for" (about
two seconds), both in seconds and remembered for that game. Change them while
training is stopped.

Beside "Each go lasts" is a list: "for a set time" or "until the game is
over". Until the game is over, a go has no timer. It ends when the game
starts over, and the restart is the next go. The AI cannot always tell that
a game is over (some games just sit there), so such a go also ends when the
AI has been paid nothing, by the rewards you set, for as long as the seconds
box says: a game that is over pays nothing more. That means a go that stands
about or keeps failing at one spot ends too, with lives still in hand; give
it more seconds (up to 600) if you want it to keep trying longer. No go lasts
more than 30 minutes. The goes table says "nothing more was paid" for a go
that ended this way. The choice is remembered for that game.

Either way, a go also ends when every life is gone. The AI reads that from
the count of lives it follows (the value your "goes down" penalty is on, or
else its own best guess at the life count). A count it has seen fall one life
at a time in this go, which then drops below nought (many games show 255
there) or jumps back to what it read when the go began, means the game is
over. Where the AI can still look for a way past the life it just lost, it
does that first. The goes table says "the game was over" for a go that ended
this way, and the go's line in the log says what the count did ("Lives at
ram[7] went from 0 to 255: it fell below nought, so every life is lost").

That last life costs points like any other. A count kept this way cannot read
below nought, so one life taken from none reads the most it can hold (0 to
255 in a byte). No count gains that much in one step, so on a value the AI
has seen fall by one it is read as a fall: "Losing Lives" and your own "goes
down" penalty are paid for it, and "Gaining Lives" is not (it used to be, which
was pay for dying). Health is left as it was, since games fill it up from
nothing, and so is a value that only ever switches between 0 and 255.

In a game where the score pays for every rise (one played on one screen, or
one whose buttons fire shots), the AI practises. From the go after it has found
the score, a network plays by itself from what is on the screen: it sees the
last four pictures, picks each move, and is told whether the score rose and
whether a life went. Every 1,024 steps it learns from all of them. It plays
nothing it remembers and goes back for nothing while it does, so the goes start
out clumsy, and it takes hours of play to get good: give it a fast emulator and
time. After each go the log says how far it is ("Practice after go 12: 14,336
steps studied, 312 waiting for the next round."). What it learned is saved with
the AI and plays for it in a race. To train the way other games are trained,
take out the reward "Your score goes up".

In such a game the AI also looks for the way out of a room it has emptied. When
the score has not gone up for 60 steps on a screen that stands still, it tries
from that moment, off the record, to walk each way and then each other way from
there, for 15 seconds at most. If one leads to another screen, or makes the
score go up, it walks it. The log says so ("holding ... leads to another
screen"). If none does, it waits twice as long before it looks again.

While a go is being played, the panel's status counts it down under the
go's line: "This go has 23 s left." For a go that lasts until the game is
over it is the wait instead, "This go ends if nothing is paid in the next
23 s.", and that goes back up to the full seconds each time the AI is paid.
The seconds are the game's own, so in "Practise fast" they go by much faster
than a clock's. The way the AI plays from memory at the start of a go does
not use the time up, so the countdown stands still until that is played.

"Speed" in the same panel is "Watch it play" (one step a game tick) or
"Practise fast": the emulator runs flat out, the picture drops to two a
second and the Discovery and Rewards panels refresh once every two seconds
instead of several times a second, since every refresh takes time from the
AI's steps and nobody is watching. They catch up the moment you pause, stop
or switch back to "Watch it play".

For "Practise fast" the app turns BizHawk's own speed up, and BizHawk
remembers its speed. The bridge script puts 100% back when the app leaves.
If BizHawk was closed first, while the AI was still practising fast, it used
to start at that speed the next time, with the game racing and the app not
even running. Now the script also puts 100% back when it is stopped, and
when it starts it sees whether the speed was left turned up last time and
puts it back, with a line in BizHawk's Lua console saying so. That needs the
script to be running: a BizHawk started without it is as it was closed, and
you put it right in BizHawk under Config > Speed/Skip > "Speed 100%".

## When the AI loses a life

On an emulator that can save and load the game's state (BizHawk and mGBA
both can), the AI does not just carry on after losing a life. While it
plays it quietly keeps a few saved moments in slots of its own (`back0` to
`back5`; your own save slots are not touched). When a life goes, it loads
a moment from a little before and looks for a way past the place with the
life still there. It tries the plain way first: simply holding the button
that has paid it best so far, with one small change at a time (a jump
here, a button held longer there). If that finds nothing it plays its own
last seconds again, again with one small change at a time. If it finds a
way it plays on from there, so the go continues beyond the spot that
killed it, and the brain learns from the way that worked. Right after a
life goes it saves no moment until it has looked at the screen again: a
moment saved before that would remember the AI as still standing where it
died, and going back to it, the walk from where the game restarted it would
count as new ground.

What counts as "past" depends on the game. Where the screen scrolls, a try
must keep the life and reach ground the go had not been on: standing still
in front of a gap keeps the life too, and is no way across. On a game of
one screen (a catcher, a paddle, a maze, a shooter that stays put) there is
no new ground once the floor has been walked, and nothing is lost there for
want of ground: something came at the player. So where the screen has not
scrolled for about 20 seconds of play, the first change that keeps the life
is taken for the way, and the log says so once a go ("The screen has not
scrolled for a good while, so there is no new ground to get to here"). One
move of the screen and the AI asks for new ground again.

Some places want two changes and not one: a jump onto something and another
off it, or one pit close behind another. Every single change loses the life
there, however often it is tried. Once the AI has tried every single change
at a place and found nothing, its next search there also goes on from a
change that got further: one that loses the life all the same, but later
than waiting could have put it off, and on ground the go had not reached.
From there it tries a second change, and the two together are the way. The
log says when it starts doing this at a place ("Every single small change
has been tried about here and none got past"), and names both changes when
it finds such a way. It takes a few searches at the place before that
happens: the single changes are all tried once first.

Some places want more than two: three pits close together, a row of
platforms over a drop. Two changes do not get past those either. A search
that tried and found nothing now keeps the change that got furthest before
it lost the life ("One change got further before it lost the life … so the
AI keeps it"). The AI goes back and plays that change; the life then goes
further on, and it searches there for the rest. So a long obstacle is got
past a piece at a time, and it can cost a life or two for each piece. The
summary of a go counts these ("and once kept the change that got furthest").

Most games put the player back when a life goes: at the start of the level,
or at a point part of the way along. Everything near there is ground the go
has already walked, so a try from there could never get "somewhere the go
had not been", and every search after a put-back came to nothing. The second
and third lives of a go went at things the AI had got past minutes earlier.
A way past is now one that keeps the life and gets somewhere this life has
not been. The log says so the first time it sees the game put the AI back
("A life was lost and the game put the AI back …"). What is paid for getting
somewhere new does not change: ground walked a second time still pays
nothing.

Many games put you back at the start of the level when a life goes, and
the app takes the game starting over for the end of a go. Where it can go
back it looks for the way past first, and the go only ends there if it
finds none. It tells the game starting over by the values it follows going
back to where they started, together. Some values do that all the time in
play (after a jump the fall speed is back at nothing and "on the ground" is
on again), so the AI keeps count of where each value comes to while nearly
everything else it follows stays exactly as it was. A value seen coming to
its starting value that way three times is named in the log, and values like
that going back by themselves are no longer taken for the game starting
over. When a game really starts over nearly everything changes at once, so
the life count and the score are never counted that way.

Where a value starts is something the AI has to work out as well, because
it first sees most values in the middle of a game. It goes by which way a
number runs: what it takes for a score or for progress starts at the lowest
it has been seen at, and what it takes for lives or health at the most. Once
it has seen a value there, the value coming back there counts as going back
to its start, so the very first time a game starts over under its eyes may
pass unnoticed and the later ones do not. A life count going down is a lost
life and never the game starting over, even where the game puts you back at
the start of the level for it, which used to be taken for a restart.

A search runs at the emulator's top speed and is over within 15 seconds
(at most half of them for changes to holding its best-paid button, the
rest for changes to what it did itself);
a go searches at most three times. In a game where eight searches in a row
find nothing and none has ever found a way, the AI stops going back for the
rest of that session, because there it only costs time. Where going back has
found a way past before in that game, eight in a row for nothing say
something about the place and not the game: the AI leaves going back alone
for the next 4 goes and then goes back again (the log says "the AI leaves
going back alone for the next 4 goes and then goes back again"). If that
comes to nothing again it leaves it for 8 goes, then 16, and never more
than 32; a way found makes the next rest 4 goes again. In a game where the AI's
buttons fire shots, or whose screen stands still, what matters is what comes at
the player and not a way along, so there going back takes no more of the game's
time than playing does: where the searches so far took more, the AI plays on
without one until it has caught up (the log says
"Going back has taken as much of the game's time as it may"). A search has time for part of its
list of changes only, so one that found nothing is not made again from
the top: the next search at that place carries on with the changes the
last one did not get to (the log says "This search carries on with the
changes the last one did not get to"). And what got past a place is tried
first the next time a life goes, or is seen going, about there: the same
press, held as long, as many steps before the loss as it was the last time
(the log line then ends "That is the change that got past about here
before, tried first."). The AI keeps that for as long as the app is open.
What got the AI past one place is tried at the others too: the last eight
ways that got past anywhere, newest first, are played before the list of
changes wherever a life next goes or is seen going, each as many steps
before that loss as it was before its own (a wait then a jump that got past
one enemy often gets past the next). The log line then ends "That is a way
that got past another place, tried first."
Where a search about a place has already found nothing, and something that
moves was near (an enemy pacing where the AI lands, say), the next search
there first waits for an opening: the thing may have to be let by. It lets go of every button for a few
steps (2 to 16), then holds its usual move with one button more (on the
practice game, the jump) for 16 steps, trying that from each step back from the loss; that list gets at most
half the search's tries and time. The log then says "letting go of
everything for ... A search about here found nothing before: something had
to be let by first."
Each try in a search costs a step of the game and a look of the AI's eyes,
so the less a look costs, the more tries fit in those 15 seconds; finding
the things on a screen takes about half the time it did (T-1076),
telling them from the backdrop a twelfth (T-1078), weighing how far
the camera moved about six tenths (T-1077, T-1079), and each screen is
turned into numbers once a look instead of seven times over two
(T-1080), all with exactly the same answers. Where the camera's last move
explains the whole new screen, nothing else having moved, that move is
taken without weighing the others (T-1082).
Where a search finds nothing, the next line says what its tries came to:
how many ran into the same loss no later, how many lost the life later and
by how much, and how many kept it but were not counted as getting anywhere
("The 52 changes it played came to this: …"). If you send a log, that line
tells which of those is holding your game up.
The log says what happened each time ("Lost a
life at step 152. Went back 49 steps and found a way past on try 19...
holding right instead of what it did, with right + a for 4 steps..."),
and each go's line ends with how often it went back and what it found.
Nothing is saved while you play yourself.

A game does not take the life the moment the mistake is made. The player
falls, or the game plays the dying out, and only then does the counter drop:
on Super Mario Bros. about 50 steps later. Nothing pressed in that time
changes anything, and going back 30 steps from the counter lands in the
middle of it. So before it searches, the AI finds out where that time began.
It plays what it did again from a saved moment with another button held from
some step on, and narrows down the first step from which the life goes on the
very same step whatever is pressed. Then it goes back to a saved moment before
that step, as far back as its six saved moments reach (100 to 119 steps), and
tries its changes before that step only. The log says what it found ("Lost a
life at step 74. That was settled 53 steps before: nothing pressed from then
on changes it (87 plays, 0.1 s to find out). The AI goes back 74 steps, not
34, and tries its changes before then."). That line is from the practice
game; on a real game the plays take some seconds. Finding this out may take
as long as one search, so a life lost can hold the game up for 30 seconds at
the most, where it was 15.

Where the time for that runs out before the step is found, the AI goes by
what it knows by then: the latest step it has found to be too late. It goes
back to a saved moment before that one and tries its changes before it; some
of those are then tried at steps that were too late as well, which costs
tries and nothing else. The log says "settled at least 34 steps before" in
that case, and that the time ran out.

A game takes nearly the same time over every lost life, so the AI remembers
it: how many steps lay between the last one that could still change the loss
and the one the counter dropped at. At the next life lost it goes straight to
a saved moment that leaves room before that step by what it remembers, and
asks about that step first and then the next, one at a time, until one is too
late. On the practice game with a long dying pause the first life lost costs
73 plays to find the step, the second 19 and the third 16. What it remembers
is a guess and decides nothing: where a loss takes longer or shorter than
remembered, the asking goes on as it did and finds the same step at more
plays, and the AI goes back to the same saved moment as it would without
remembering. It keeps the longest time it has found, or the newest one where that
is more than 8 steps shorter (then it was another kind of loss). It is kept
while training runs with the same settings, and not from one session to the
next: the first life lost after you start is asked about in full.

Some of what a game counts goes up whatever you do: a clock, a count of
frames. Taken for progress, it pays the AI for standing still and staying
alive. So where the AI is paid for a value going up, it asks the game whether
that was earned. It goes back to a saved moment eight steps or more before,
plays those steps again with each other move held instead, and looks whether
the value still ends as high. If one other move leaves it lower, the rise was
earned. If it goes up just the same with every move, that counts against the
value. After two such answers, where they are at least half of the answers
about that value, the AI doubts the guess at its next review and drops it at
the one after, and it is paid nothing more. The log says what it asked and
what it found ("Progress at ram[22] went up at step 64 and was paid. The AI
asked the game: played again from 24 steps before with each other move held,
it went up just the same (15 plays). What goes up whatever is pressed is not
progress, so that counts against it."). It asks about one value six times at
most, then puts the game back exactly where it was; none of those plays is
learned from or counted. A value you confirmed yourself is never dropped: the
AI asks you about it instead. It asks only where the console can save the
game and the AI goes back for lost lives. On the practice game with a long
dying pause, the four levels where the clock was paid as progress and none
was ever finished are now finished 9, 9, 3 and 3 times in 12 goes.

Lives can be mistaken the same way. A timer that counts down one every so often
looks like a count of lives: it falls by one, now and then, and starts again at
the top. In Batman (NES) the AI took one for its lives and counted 16 or 17 lives
lost a go. So when a life is lost, the AI asks the game: from its newest saved
moment it plays on with each move held in turn, about three seconds each, and
looks at the steps the value falls at. A timer falls at the same steps whatever
is held; a real life count does not (one move or another loses the life at
another time, or not at all), and that is usually told by the first play. After
two answers that it fell whatever was played, where they are at least half of
the answers about that value, the AI doubts the guess and then drops it, as
above, and counts lives lost on its next best guess from the next go. The log
says what it asked ("Lives at ram[602] fell at step 21 and a life was counted.
The AI asked the game: played again from 1 steps before with another move held,
it fell at other steps or not at all (1 plays), so that life was the play's.").
It asks about one value six times at most; while the game ignores every button
(a dying pause, a game-over screen) the plays tell nothing and nothing is
counted.

Some games act once a press. In Airstriker a shot is fired when fire goes down,
so holding fire fires once and scores nothing; Kung Fu's punches and kicks are
the same. Others want a button held: a jump that goes higher the longer it is
held, a run button, an accelerator. So early in each go (after 60 steps) the AI
asks the game, button by button: from where the game is, it holds the button
for a few steps and, again, presses it once, standing still and walking each
way, and compares what the game went through once both had let go. One press
doing all that holding did, three times, makes that a button the AI presses
again and again: down on one step, up on the next, for as long as it holds it.
Holding doing more twice (a higher jump) keeps it held. Holding only does more
where it shows on the screen, if the emulator can show it: a game's memory can
note how long a button was held and do nothing with it. A moment where one
press does nothing at all (in the air, a pause) is not counted. The log says
what the game answered ("a, holding does more; b, one press does it all") and
when a button starts being pressed again and again. It needs save states and
going back, and each button is asked about eight times at most.

A pad often has buttons that a game doesn't use, and with each of them in the
AI's moves, alone and with every direction, most of its practice goes on moves
that are the same. So the AI finds out which do nothing: at a few moments of a
go (after 60 steps, 120, 240 and so on) it goes back to the same moment with
each button pressed and not pressed, and compares the pictures. A button that
shows nothing at six different moments is left out of its moves and of the ways
it tries from a saved moment. It goes on asking about those once a go, and one
that does something after all (a weapon found, a new move) is back for good.
The log says which are left out. It needs save states, going back and an
emulator that can show its screen, and it is found out again each time a game
is connected.

A brain that has lost lives at a spot can turn timid: it stops short and
waits, loses nothing, and so never finds the way past. Where the AI can go
back, it does not let that stand. When a go has been paid nothing for 24
steps, it holds the button it has been paid for most often for 16 steps
(in a game that scrolls to the right, that is Right), whatever the brain
would have done. If that costs a life, going back looks for the way past,
and the go carries on from there. Each go's line in the log ends with how
often it pressed on.

If that press gets it nothing, the next one holds the button paid next most
often, and when the buttons it has been paid for have all had a turn it
tries each button it has never been paid for, one after another, before it
starts again from the first. A button can be paid by accident (a jump on the
spot that happens to move a number the AI takes for the score), and the way
on can need a button that never was. The log says so the first time: "...so
it tries left, which it has not been paid for yet, for 16 steps." Measured
on 24 practice levels with three sets of dice and both pauses after a life
lost, the AI finished a level 1,390 times where it had finished one 1,213
times, and lost 646 lives where it had lost 633.

A wall costs no life, so nothing above would ever get the AI over one: it
would walk up to it and stand there until the go ran out. So it also goes
back where it gets no further. When a go that has got somewhere stays about
one spot (within 64 pixels either way) for 60 steps without losing a life,
or the screen stops changing altogether, it loads a moment from before it
came to that spot and looks for a way on in the same manner: the plain way
with one small change at a time, a jump as it arrives. The earliest change
that works is the one it takes, so the way has no waiting in it, and a way
on is only one that ends out of the spot: a small hop and standing again
does not count. It judges all this by where it sees itself on the screen
and how far the screen has scrolled, not by what it is paid, because
something nearly always pays a little while it stands. A spot where it
found nothing is not searched again, and after eight such searches in a row
that find nothing it stops looking at standstills for that session (the
same count as for the searches after a life lost, kept apart from theirs).
These searches used to be among the three a go may make, and a go that
spent all three where it stood had none left when it then lost a life. Now
they are counted apart: a go may search as many standstills as it may
search lives lost (three of each), and a standstill never takes a search
from the lives. A go that has already used up its searches for lives lost
searches no standstill either, as before.

The log says "Stayed about one spot for 60 steps, with no life lost.
Went back 64 steps and found a way on at try 3...", and the go's line says
how many of its searches were made where it stood still.

Many games stand still for a few seconds after a life is lost and only
then count it. That is no standstill, and the AI used to take it for one:
it looked for a way on from the middle of that pause, where there is none,
and then pressed the button that wakes the game, after which it could no
longer go back. The life then went with no search at all, and a fall into a
pit, where the pause is longest, was the place it never looked for a way
past. Now, when nothing has changed for as long as counts as stuck, it
first plays on off the record for a few seconds, once with the button that
pays best held and once with another. If a life goes on the same step both
times, nothing it presses changes that: it waits for the game to count the
life, without searching where it stands or pressing the wake button, and
then goes back and looks for the way past, as after any life lost. The log
says "Nothing has changed for 25 steps. Played on off the record from here,
a life is lost 36 steps on whatever is pressed: this is the game's pause
over a life already lost, and no standstill." If no life goes, or only one
of the two plays loses it, the standstill is handled as before, on the same
step. (A pause in which something the AI watches keeps changing, and which
lasts longer than the 60 steps of a standstill, is still searched as one.
That costs one of the go's searches; the life still gets its own.)

A way that a search finds is always played to its end, even if the go's
length runs out part of the way through it. Otherwise the go would end on
ground it had already covered, nothing of the way would be remembered, and
the next go would stand at the same wall and search again.

One go in five is different: the AI plays it on its own. It plays nothing
it remembers and goes back for nothing, so the go shows how well the AI
plays by itself, apart from what its remembered way scores. Such a go
changes nothing it remembers. Its line in the log ends "played on its own",
and the line after it says how those goes are doing, for example "On its
own, with nothing remembered and no going back, the AI's last 5 goes: 800
steps, 3.0 lives lost and 16.0 paid a go on average (the 5 before: 300
steps, 8.0 lives, 6.0 paid)." Expect these goes to score less than the
others at first: they are where the AI's own skill is measured.

When the way it remembers has not got better for three goes, the AI leans on
it less. Of every five goes, one still starts with the whole way (so the way
can still get better), one is the AI's own from the start, and three play the
way up to a point picked at random and then hand over to the AI, with no
going back. The log says when this starts ("has not got better in its last 3
goes") and when the way gets better again. A handed-over go's line ends
"played on its own from step N of the way it remembers", and the line after
it says how those goes are doing.

What it finds is not lost when the go ends. Where the AI can go back, it
remembers the best go it has played from the spot the goes start from: its
own button presses, step by step, up to the step at which the go had been
paid the most by the rewards you set, without the steps that lost a life.
The next go begins by playing that way again, arrives where it ends with
every life and its three searches unused, and practises from there. A go
that is paid more becomes the new way. It is your rewards that decide: with
the usual ones (getting somewhere new, progress) the best go is the one
that got furthest; with every reward that pays switched off there is no
best go, and nothing is remembered. If a life goes while the way is being
played (a game does not always do the same thing twice), the way is cut
back to before that place. The same happens when a life goes within a few
steps of the way's end and the AI finds no way past: the next go then
arrives a little earlier, with room to do something else. Where that room
was not enough, and a life goes for good at about the same place in a later
go, the AI backs off twice as far, and twice as far again the time after
(30 steps, then 60, 120 and at most 240): it comes at a place that keeps
costing a life from further back each time, plays more of the stretch
before it itself, and so arrives there differently. The log says so when it
does. "Before that place" means before the mistake, not before the moment
the game takes the life: many games play a lost life out for a while (Super
Mario Bros. for about three and a half seconds) and nothing pressed in that
time changes anything, so once a lost life has shown the AI how long your
game takes over one, what it remembers ends that much earlier as well. The
log says so once: "This game takes about 54 steps over a lost life …".
Before, what it remembered could end in the middle of the dying, and the
next go had lost a life before it made a move of its own. And a way is
worth what it is paid now, not what it was paid when it was found: when
something stops paying (the AI drops a guess one of your rewards went by,
or a goal is reached once and for all) and the way, played again, is paid
less than it was remembered for, the AI takes the new figures, and keeps
the way only up to the step at which it was paid the most this time. A way
that is paid nothing any more is forgotten. Otherwise no later go could
ever be paid as much as the old figure, and every go would begin with a
way that leads nowhere. The same holds for a way the AI no longer follows
to its end (T-1167): when two goes running begin with it, leave it at the
same step (to get past a danger, say) and end the same without doing
better, the steps they did not play are dropped and the rest is paid what
it was paid this time ("Two goes running the AI left the way it remembers
at the same step" in the log). Before, such goes were held against the old
figure for ever, and every go was the same go. And a way cut back for a lost
life is not lost (T-1168): the cut is a trial. The AI keeps the way as it was
aside, the next go comes at the place from further back, and if at its end
nothing it remembers is paid as much as the way kept aside, it takes that way
back whole ("it takes that way back" in the log). Before, every such cut was
for good, and over half an hour the way wore away and the play with it.
The same trial is made where the AI plays all of its way and nothing after it
pays more (T-1177): when two goes running do that and are as long, the next
go leaves the way 32 steps before its end and plays on from there itself,
and further back each time the way is taken back and played the same again
("Two goes running the AI played all of the way it remembers" in the log).
A way is taken back three times running at most (T-1178): when no go has
done better with it by then, the next trial stands though it was paid less
("this time the other way stands" in the log), and the AI plays on from
there. Each cut is twice as far back as the last, down to the whole way.
One cut is for good: where the game stands dead (asked, its buttons change
nothing) and three presses of the button that gets it going have changed
nothing the AI sees, the go ends there and the way ends a little before the
screen went dead (T-1169, "The game has stood dead since step N" in the log).
A screen that does answer its buttons, but not as the game does in play (a title
or a menu the game goes to when it is over), ends the go too when there is no
button to press that gets a game going: the AI holds what its buttons change there
against what they change where its goes start, and at the third time running that
it is not half the same, with nothing it sees changing in between, the go ends and
what it remembers ends a little before that screen (T-1170, "This is a screen that
is not play" in the log).
And where the app was started on a title or a menu and found its own way into play,
it remembers what those screens look like: when a game goes back to one and stays
there for four seconds, the go ends, even if a cursor moves on it (T-1216, "the
screen shows what it showed before play began" in the log). A menu that lights
the whole row its cursor is on is known by its outlines, whatever row is lit
(T-1221).
Where the AI's own count of lives ran out a little before such a screen, or
before a dead one, and has not changed since, the go ends as a game over with
the last life counted (T-1171, "So that was the last life going" in the log):
asked in the very step the last life goes, a game still shows the level and
plays on, so that sign is kept until the game stops being played. A title
screen or a demo keeps the picture moving, so with such a sign kept the AI
also asks the game every 40 steps whether its buttons still do what they do
in play, and three answers of "no" running end the go as a game over
(T-1175).
A way that leads onto such a screen leaves the go nothing to play. The AI also keeps, for every step of the way,
which of the rewards paid for it. So when a reward goes for good (the AI
drops the guess it went by), the points it had paid are taken out of the
way at once, to the point, and nothing has to be played again to find out:
the way is worth what the rewards that are left paid for it, and where that
is the most at an earlier step, the way ends there. And when the AI goes
back to a moment before a place to get past it, the ground it then walks a
second time pays it nothing, because it has been there. Its count of that
go used to run short by that much, and a go that got further could look
worse than the way it began with, so the next go began at the same place
and did the same. That ground is now counted back in as it is walked
again: a go is worth what the same moves would be paid played straight
through. The steps played
from memory do not count towards "Each go lasts": every go has its full
length of its own play after them. The log says when the way grows or is
cut and each go's line says how many steps it began with. The way is kept while training runs: pressing Start again makes
wherever the game is the new spot the goes start from, and a way from the
old spot is forgotten, as it is when you start the AI from scratch. With a
pinned spot ("Pin this spot") the goes start from the same spot at every
Start, and the way from it is kept when you stop and start again; pin
another spot, or unpin it, and the way goes with the old one.

The way is kept when the app is closed, too. The app writes it down in a
folder `ways` beside the brains, and keeps the spot it starts from in a save
state of the game's own. The first time you press Start after connecting the
game, the game is put back to that spot and the AI begins with the way; the
log says "Took up the way the AI remembered for this game from before".
Where the spot cannot be found again (the emulator no longer has that save
state, or the game's memory there is not as it was), the game is left where
it is, the log says why, and the AI starts from there with no way. To start
somewhere else on purpose, pin a spot before you press Start, or start the AI
from scratch. Later in the same sitting a Start with no pinned spot is from
where the game is, as before.

What is written down waits for that first Start. Until you press it, closing
the app or the emulator, a link that drops, changing a setting of the AI,
loading a saved AI or playing yourself for a while does not lose the way.
Nor does racing your saved AIs, before that Start or after it.
Starting the AI from scratch does, as it is meant to.

On BizHawk the save states the app asks for are files in a folder `states`
beside the brains and the ways. They used to be written to Windows' temp
folder, which Windows empties now and then, and with them went the spot a
remembered way starts from. A new build brings a new bridge script: if
BizHawk still has the old one open, the app says so when you connect and
names the script to open instead. On mGBA save states live only as long as
its script runs, so there a way is not taken up again once mGBA was closed.

The link to BizHawk no longer drops when the app's window is busy for a few
seconds (a game with hundreds of guesses can do that). The bridge script used
to send each answer once and lose the part that did not fit while the app was
not reading; the answer never ended, the app said the emulator "did not
answer", and the rest ran into the next answer ("not JSON"). The script now
sends every answer whole, waiting up to 30 seconds for the app to take it, and
the app takes an answer that arrived in time even if it got round to reading
late. The new script says so when you connect, and the app asks you to load
it if BizHawk still has the old one open.

Every ten seconds or so the AI looks over its guesses again, and its play
waits while it does. With hundreds of guesses that look used to take about a
second on a home PC. It now does less of the same work twice, so the pause
is shorter, and the log names each part of it ("review: ...") so that a pause
still too long can be traced. In a game with a large memory (Smash T.V. has
128 KB) it looks only at the values that have changed, not at every byte of
the memory, so the pause is a fraction of what it was.

### On a game where the AI has not found itself

All of the above is told how a try went by the screen: the AI has to be
sure which thing on it is itself, and a try has to reach ground the life
had not been on. That suits a platform game. On a shooter, a game of one
room or anything the AI cannot pick itself out of, it used to mean that
nothing went back at all, and every go lost every life.

Since T-1099 such a go still goes back. When a life goes it loads a moment
from a little before (one to two seconds of play) and plays other moves
from there: what it did up to some step, then buttons picked by chance,
each held for a moment. A try that reaches a little past where the life
went with no life gone is the way, and the AI plays on from it. It needs
only the life count, and it asks the game nothing else. It makes up to 24
tries a search, from up to three moments (a game may take longer over a
life than the newest moment lies back), and goes back up to 30 times a go.
After eight searches in a row that kept nothing it leaves it for the rest
of that go. The log says each time what came of it:

```
Lost a life at step 439. Went back 46 steps and kept the life on try 6, after 0.4 s: other moves from 31 steps before the life went.
```

What such a go wins is kept from go to go as well (T-1103). The best go
played is remembered and the next go begins by playing it again, by the
same rules as above; before, a go on a game where the AI had not found
itself began from nothing every time.

Once the AI is sure which thing on the screen is itself, the searches
described above take over.

## Before the AI loses a life

The AI's eyes learn which kinds of thing have cost it a life (see "What the
AI sees"). Knowing that used to change nothing in what it did: the next
thing of the same kind cost a life again, and only then did the AI go back
and look for a way past. Now it looks first. Whenever a thing of a kind
that has cost it a life comes near (within 128 pixels to either side), the
AI looks ahead before it carries on: it saves the game, plays what it was
about to do for the next 40 steps and for as long again as this game takes
over a dying, and puts the game back exactly as it was. None of that is
counted, paid or learned from.

If it stays alive, nothing changes and it carries on as it would have. If
the life would go, it does what it does after losing a life, only before:
it goes back to a saved moment a little earlier, looks for a small change
that gets it past, and plays that. The life is never lost. The log says so
in one sentence: "Something of a kind that has cost a life (thing-5) came
near at step 131, and carrying on would cost one 88 steps on. Went back 11
steps and found a way past on try 3, after 0.7 s: holding right instead of
what it did, with right + a for 4 steps, starting 54 steps before that
would lose the life." The way it found becomes part of the way it
remembers, so the next go plays it without looking.

These searches are counted apart from the three a go may make after a life
is lost, and one that finds a way costs nothing, so a go can get past
enemy after enemy. A go stops looking ahead once three such searches have
found nothing, and when eight in a row find nothing the AI stops looking
ahead for the rest of that session ("here it only costs time"); after a
life lost it still goes back. It looks ahead once for each thing, at most
every ten steps, and not again while it is still playing a way it found.
Each go's line in the log says how often: "saw a life going 3 times before
it went and found a way past 2 times".

It needs what going back needs: an emulator that can save and load the
game, and a lives value the AI follows. What it does not do yet: the first
thing of each kind still costs a life, because a kind is only known to
hurt once it has; a pit is not a thing, so a fall is not seen coming; it
plays ahead its plain way of carrying on (the moves already lined up, then
the button that has paid best), not every move the brain might choose; and
what it has learnt about kinds is forgotten when the app is closed.

## Reading the rewards

The AI keeps every guess it makes about the game's memory, but the Rewards
panel, the Progress panel's steps and the step-detection list only show its
best guess of each role, in plain words (a suggested step or reward whose
guess the AI has changed its mind about, or no longer has at all, goes with
it; steps you wrote stay): "Your score jumps up", "Losing a
life", "Progress goes up" (and "Progress (2nd guess) goes up" when it offers
a second progress value, as a game can have a level and a checkpoint). To
call something by its real name, pick it in the "What the AI is doing"
panel, type the name and press Rename; every list follows. Picking a line
shows why the AI thinks so, and the "Yes, that's right", "No, that's wrong"
and Rename controls, just above the list. A game has one life count, one
health and one score, so confirming or naming one of those sets the AI's
own other guesses of that kind aside: they leave the rewards, the steps,
what the AI sees and the survival line together. The AI watches every
value that moves (thousands, on a big game) and acts on its best few of
each kind: the line at the top says how many of each ("Watching 12,239
values; the AI acts on its best 31."), and the list shows the ones it acts
on with any you named or answered. Nobody needs to check the rest; tick
"Show every guess" to see them. The find box above the list keeps only the
lines containing what you type (a name, an address such as `ram[12]`, or
"Confirmed by you"), and the box next to it sorts by address, by name or
"Most sure first", which puts what you confirmed at the top and what you
rejected at the bottom. Between its own guesses at the life count the AI also
asks the game: at a fall of such a value, could the player still play just
before it, and at the fall itself (T-1172)? A game takes the controls away as
a life goes, some a moment after the hit and some in the very step of it; a
clock or an ammunition count falls while the player plays on. The answers
show on the guess ("Fell as the controls went; they came back 8 steps
after." or "Fell while the player could still play."), and the guess with
more of the first is the one lives are counted on. The value lives are counted on keeps its place against a
guess that is no better: only something found out about the two, or the
other moving less than half as often in play, moves the count (T-1174). One
answer more or less from the game is no finding: while lives are counted on a
value, the answers move the count only on a clear verdict, three more one way
than the other (T-1176). When the value lives are
counted on changes, the log says which gave way and why (T-1173, "takes the
place of" in the log). When the AI cannot find a counter on its own (a life
count changes too rarely for it to be sure), tell it: the "Tell the AI:" row
has "I just lost a life", "I just got further" and "My score just went up".
Press one right after it happens; the AI keeps only the bytes that moved the
right way, and steadily, in the last five seconds (a life counter changes
once, down by one; a score never goes down), like a cheat finder, and after two
presses that agree it takes the one byte left as your word, names it, and
drops its own guesses of that kind that did not move. The note under the
buttons says what each press found. The AI presses "I just lost a life" for itself, too: every time the game throws the player back to a start point it looks for the byte that went down by one just before, and after a few restarts that agree it takes that as its lives guess (your own Yes or No still wins). The "What the AI is doing" panel, the log and
the Rewards table's last column (Address) still show the memory address for
grown-ups. Pick a reward and the line under
the table says what it means and what it is worth ("Losing a life: the AI
loses 7.5 points each time."); hover a group's name for what the group is.
The Points box next to + and − takes any number you type (0.65, -3); press
Enter or click elsewhere to apply it.
The AI offers first the values that moved a few times while it played, go
after go: after some goes in which you collected something, the counter
appears as a new "Progress" or "Your score" row, and the Memory table in the Research window shows its value now,
so the row reading the same number as the screen is the one to name.
"Progress goes up" and "Your score jumps up" only pay when the value beats
its best so far in the go: dying and covering the same ground again earns
nothing until the AI gets further. "Something switches on" and "switches
off" rows pay the first time in a go and not again until the next go: a door
that opens is worth its points once, and a value that flips every time the
AI presses a button does not pay for the pressing. Your own "goes up" rows
pay every time.
To reward something the AI did not think of, use "Add a reward" under the
table: pick a value ("Your position"), "goes up" or "goes down", and the
points (below zero takes points away), then press Add. "Going right is good,
going left is bad" is two rows: goes up +2 and goes down -2. "Remove" takes
any picked row out, and it stays out for that game: a suggested row such as
"Losing Lives" is not put back for the AI's next guess of that kind, and
"Starting over" and the button rows go the same way. Removing a row does not
tell the AI its guess is wrong; use "No, that's wrong" under What the AI is
doing for that. "Bring back suggestions" undoes every removal at once.
The Controls group lists every button of the connected game ("Pressing A")
and "Pressing the same button again"; all start at 0, so they change nothing
until you give one points (below zero to put the AI off hammering a button).
"Getting somewhere new" (under Progression) is the one reward that needs no
guess about the game's memory: once the AI has found itself on the screen, it
counts how far it has got by the picture alone, and every step of its own
size past the furthest it has been this go pays the row, 1 point to start
with. On a game whose screen scrolls, how far it has got is how far the
camera has travelled since the go began, so jumping on the spot and falling
into a pit are not somewhere new; on a screen that never scrolls it is where
the AI stands. The row appears the first time there is ground to pay for;
change its points, switch it off or remove it like any other. The same
ground never pays twice in a go. When the screen jumps altogether, the AI
works out where it is. Just after a life was lost the game has put it back,
and the ground it walks again pays nothing. On plain ground the start of a
level can look so much like the spot where the life went that nothing on the
screen jumps. Then the AI goes by the game's own count of its camera, once it
has found that count: when a life is lost, the AI is suddenly somewhere else
on the screen and the count reads what it read where the place began, the
game has put it back (the log says so the first time: "the game put it
back"). With no life lost it is
somewhere else: the next level, a room behind a door, a bonus room. Then
the first steps there pay, because that ground is new (before, a new level
paid nothing until the AI was further into it than it had got in the level
before). The AI knows a place again by its screen, so going in and out of
the same door pays each side once, and a flash of the whole screen starts
nothing new. The log says so the first time it comes to each new place in a
go ("the AI takes it for a new place"). Up, down, left and right all count. Where the picture scrolls too fast
for the AI to follow (on a very small screen, or a very fast game), it says
so in the log ("It cannot follow the camera here") and counts no new ground
at all, rather than pay for the slow stretches it can measure.

"<score> goes up" (under Collection) is for games played on one screen, like
an arena shooter. "Your score jumps up" pays only a rise of three times the
score's usual one, so where every enemy shot adds the same amount the AI was
paid for two or three rises a go. When a whole go has found no new ground
since the game was connected, and the AI's best guess at the score goes up in
separate jumps rather than step after step (a score that counts the way
driven is left to the progress and ground rows), this row is added: every
rise of the score pays, 5 points to start with, once it is past the best
the go has reached. The log says when it comes ("from now on each rise of it
pays"). It follows the AI's best score guess; change its points, switch it
off or remove it like any other.

In a game where the AI has seen its buttons fire shots, the row is added
even where there is new ground to find (T-1226). There the score is what
tells the AI that a shot hit something, and a shooter's background often
scrolls by itself, which counts as new ground. New ground still pays too.

The app uses the same look as Stills & Reels and StackSpace: dark by default,
with the blue-to-purple accent. The button at the right of the toolbar switches
between "Dark mode", "Light mode" and "Match Windows", and the app remembers
the choice.

Grown-ups can open the Research window (toolbar) for a Memory table: each
address the AI is watching, its value now, how often it changes, what the AI
thinks it is and how sure, and any name given to it. Filter by address
("ram[12]", "0x0c") or name, pick a row, type a name and press "Name it";
every panel then uses that name. The AI still learns everything itself; the
table only shows what it worked out and lets you name it. When a game
rewrites a large part of its memory at once (a new screen or level being
loaded, or a saved state put back), the AI does not count that moment as
the game changing those values: otherwise every one of them would look like
a switch flipped once. The log says so the first time ("it is loading
something"). A switch the AI guessed that has not moved once in 1,000 steps
of play since the game was connected is dropped, unless you named it, said
yes or no to it or made a reward on it, or the AI acts on it; it is guessed
again if it ever moves. Its Learning
settings box has the learning numbers for researchers; "Exploring steps" is
how many learned steps it takes the AI to go from trying random moves to
mostly choosing (6,000, about ten 40-second goes). Exploring also follows
results: when the last ten goes score worse than the ten before, the AI goes
back to trying random moves "Exploring rebound" of the time (25%) and stays
there while the goes keep getting worse, so a bad habit is not locked in; the
log says when that happens. A random move is not a one-step twitch: the AI holds
it for a run of 1 to "Exploring run" steps (8, about half a second), so it
finds out what holding a button does, such as a long jump; runs start less
often, so the share of random steps is still what the other settings say.
And half the moves it tries are close to what it was about to do: the same
buttons with one more held, or with one of two let go (walking right becomes
walking right and jumping). The other half are any move at all, as before. A
jump over a gap is "what I was doing, plus one button", and a random pick from
every move almost never keeps the run-up.

To find a value yourself, like a cheat finder, use the Research window's
"Search values" tab. Type the number you see on the screen (12, a score of
300, or hex like 0x0C or $0C) and press New search, or leave the box empty to
start from every byte. A number bigger than one byte holds is looked for in
every way games store numbers (two to four bytes in either order, packed
decimal digits, one digit per byte), and each place found is one row that
reads as one number: a score kept one digit per byte over six bytes shows as
`ram[2013..2018]` with "6 digits, highest first" in the "Held as" column, and
the scans follow the whole number, so it still "went up" when it rolls from
800 to 1,000. Type the number as the game shows it, zeros and all (000600),
to say how many digits it has; otherwise the row shows the shortest reading
and counts the longer ones. Play a little, then press the scan that fits: "Is
exactly" (with the new number), "Went up", "Went down", "Changed" or "Didn't
change"; each compares with the scan before. A byte is shown in decimal and
hex, a longer number as it reads, and "Now" keeps up with the game. When a
few values are left, pick one, give it a name and points, and press "Reward
going up" or "Reward going down": the value is named for the AI in that
layout, the reward appears in the Rewards panel under Progression, and the
AI's own guesses on the other bytes of the value are set aside, since a byte
that is part of a value you named is not a value of its own. The app only
reads the game's memory; it never changes it.

After a long run on an older build, the AI may have dropped the real score or
lives for reasons a newer build no longer has. Press "Start from scratch" in
the Learning panel once so it forgets that game and can find the real values
again. It asks first, because it also deletes the brain the AI has trained for
that game. The brain itself needs no saving: it is written after every go and
picked up again when the same game connects, and the log says so ("Picked up
the saved brain for this game: 109 goes and 49,050 steps learned so far").

## What the AI sees

The AI's first eyes are the values it believes in (it also looks at the
picture; see the end of this section):
each go, it reads its best guesses (a position, the lives, the score, a
checkpoint, a few switches) and learns which button helps from how they
change. Its brain has room for 32 of them at a time, and they are handed
out kind by kind, the most trusted first: where things are, how it is
doing, then the switches, so a position the AI finds late still gets a
seat before the twentieth flag. If an enemy's position is in memory and
the AI has found it, the AI can learn to avoid the enemy; if it has not,
the enemy is invisible to it. A value that wanders both ways in small
steps is taken for the position of something that moves (an enemy, a
platform, a ball) and listed as "Something moving" until the AI finds a
button that moves it; a thing that is on screen only now and then counts
too, once it has moved through enough different values. A value that climbs
by the same amount every step is a clock, not a position, and gets no seat, even when the game throws it back to zero now and then. For each such thing the AI also sees how far it is
from its own position (the one the stick moves, or one you confirmed),
exactly when it is close and roughly when it is far, so a thing about to
touch it and one across the screen look different; those distances get
their own seats, so a moving thing is seen even when plainer positions
take all the position seats, and moving things are counted apart from
plain positions among the guesses the AI acts on. Copies of your own
position that the same buttons move count once, so the seats go to
different moving things. None of these labels is
final: a value gets its first label at the AI's first look, often after a
handful of changes, and at every review the AI rethinks any guess it made
itself whose behaviour now says otherwise, so an enemy slot that looked like
"a speed" on five values becomes "Something moving" once it has walked. It
rethinks a guess only once the value has changed twice as often as when it
last judged it, so a value on the edge of a rule does not flip back and
forth; those counts start again from zero each time a game connects, as
the statistics do. Guesses you confirmed, named or rejected are never rethought. The longer look at counters (a flag that turns out to count laps, say) keeps to that too since T-1102: on a guess you confirmed it notes what it saw and leaves the kind as it is. The "What the AI is doing" list shows what it has
found, and the Research window's memory table lets you name a value for
it.

When the last ten goes' deaths mostly came with one sight (the AI's own
position in one of its wide buckets, say, and nothing moving near: a pit
or a fall trap), the AI looks closer there from then on, reading that
value in steps of 8 inside that bucket instead of one 128-wide lump, so
the trap and the ground before it become different situations and it can
learn the button for the spot. The log says where it now looks closer,
and those closer looks are saved with the brain, so a restart keeps them.

Every few minutes the log also prints a census of memory values, the
sixteen that change most, the sixteen smoothest and the sixteen rare ones
with the widest range, with the numbers behind the AI's word for each, so a
log can show why a value is or is not taken for something moving, or for a
clock. Each button experiment logs what the buttons moved, and the line
after every go names the position the distances are measured from. A
button that stops or replaces the whole game when held (a pause button, a
menu) is noted as such and linked to nothing.

It looks at the picture too. After Start it holds each button in turn from
the same spot and watches what moves: the thing that answers is itself
("Found itself on the screen" in the log). From the screens on which it saw
itself move it also learns what it looks like, the few colours it is drawn in
that nothing else on the screen shares, and from then on it picks itself out
of every screen by those colours alone ("It knows what it looks like"), so it
does not lose itself when it jumps, stands still or the screen scrolls. A
game saved before the AI could do this is looked at once more at the next
Start. Every other step of a go it then looks at the screen, follows the
other things on it, and sets what it touched against the lives it lost and
the points it gained, to learn which kinds of thing hurt and which are worth
picking up. A thing that stands on the ground cannot be told from the ground
on a still screen, so the AI first notices it when it moves; it then fills
the part that moved out to the whole thing by its colours, checks that this
patch really stood somewhere else a look ago (a hill an enemy walks in front
of did not), and remembers what that kind looks like. From then on it sees
every thing of that kind the moment it is on the screen, walking or standing
still, so an enemy it walks into is there to be blamed. (A thing that never
moves and stands on the ground, spikes for one, is still not seen, and
neither is an enemy drawn in the colours of the ground under it beyond the
edge that moves.) It keeps each touch with the way it was made: from above,
from the side or from below. A kind hurts once it has cost a life after at
least half the touches made in any one of those ways, so an enemy that can be
landed on is still known to hurt from the side, however often it is landed
on. A life is put down to what was touched in the 45 looks before it (about
6 seconds; it was 4). When no touch was seen in that time, it is put down
to the thing that was seen closest to the AI, within 32 pixels: a look comes
only every few frames, and what a game shows of a hit does not always show
the two touching. For every life lost the log says what it was put down to
("A life was lost. Put down to thing-4, touched from the side 26 looks
before."), and the line for a kind says after how many touches of each way
a life went. At every look the brain is told what is around it, read off the
picture next to where it sees itself: how much floor there is to its right
and to its left before a drop, how far the way is clear at its own height on
each side, and whether it stands on something, has something below it or has
nothing under it at all; then how far the nearest moving thing and the
nearest thing that hurts are. So it can see a gap coming instead of having
to remember where in the level the gaps are. (It cannot yet tell a bush or a
far hill from a wall, and a game with a strip along the bottom of the screen
hides its gaps from this reading.) Twelve of the brain's 32 seats are kept
for what it reads off the picture. Between two looks it also measures how far
the camera moved, which is what tells a thing that walks from one the screen
merely slides past. It measures that by the scenery alone: the AI itself,
which the camera holds still on the screen, has no say, and neither have the
rows it has found to be painted on the glass (a strip of lives and score
stands still while everything else slides, so after two camera moves it is
left out); and one small thing changing on a still screen is not taken for
the camera moving. A solid status bar over a road, a starfield or any other
screen with little on it used to hide the slide altogether: the bar's edge
outvoted the few marks that moved, the AI took the camera to be standing
still, and nothing paid it for driving on. Now, where the whole screen says
"no move" though much changed, it looks for the part of the screen that moved
inside strips that stood still (along the top, the bottom or a side) and
reads the slide from that part. The log says so the first time ("A strip of
the screen stands still while the rest slides"). It does this only on a game
it has come to read that way, and not for a thing or two moving in step. A
slanting slide with only a pixel or two of it across the bar is still read as
its part along the bar, and several things moving by themselves over a screen
with little on it can still hide the slide. Where the scenery cannot tell how far the screen slid
(bare ground with one enemy walking on it, a blank stretch, a pattern that
repeats), it goes by the game's own count of where its camera is. Nobody
tells it where that is kept: it finds by itself which number in the game's
memory moves as the screen slides, says so in the log ("The AI found where
the game keeps count of its camera"), and takes that number's word only
where the picture fits it as well as it fits the picture's own answer. From the camera's travel (on a screen that never scrolls,
from where it stands) it counts the new ground of each go, which the reward "Getting
somewhere new" pays (see Reading the rewards). When a go is put back to a saved
moment to look for a way past, the AI's eyes pick up from the screen of that
moment, so the slide of the screen in the step after is counted like any other
(it used to be lost, a step of ground short every time a go went back). It hears of every life lost, also those lost
between two looks. A life lost after it went out of sight coming down, with
nothing under it but the backdrop, is a fall, and is not blamed on whatever
it touched or stood on before; coming down through the floor is not a fall
(many games throw a player that was hit off the bottom of the screen), and
then the thing it touched keeps the blame. Every ten goes the log says how
the looking is going ("On the screen so far"), with the lives lost after a
touch and after a fall.

## Arranging the panels

Every panel can be dragged by its title bar to another edge of the window,
dropped onto another panel to make tabs, pulled out as its own window, or
resized by the bars between panels; a panel made smaller than what it holds
scrolls, so the bars and the window itself go as small as you like. The
**Panels** button on the toolbar hides
or shows each one and has **Reset layout** to put everything back. The
arrangement is remembered between runs.

## Windows build

Every push to `main` runs the **Package** workflow, which builds `RetroAILab.exe` with PyInstaller, launches it as a smoke test and uploads the folder as the `RetroAILab-windows` artifact (Actions tab → latest Package run → Artifacts). Pull requests are built and launch-tested but not saved. After each saved build, `packaging/tidy_builds.py` keeps the three newest builds of `main` and deletes the older ones (T-1192), then deletes the finished workflow runs of other commits, keeping those of open pull requests (T-1203). To build locally: `pip install pyinstaller && pyinstaller packaging/retro_ai_lab.spec --noconfirm`.

The build carries a "starting" window (PyInstaller's splash screen, drawn with the build Python's Tcl/Tk before the app's own Python is loaded). Its picture is `packaging/splash.png`; `python packaging/make_splash.py` draws it again. The smoke test is run with `--starting-window`, which fails the build if the built app's log does not say the window was showing and was closed. On a Python without tkinter (some Linux installs) and on macOS the app is built without it.

## Planned stack

Python 3.11+, PySide6 (Qt) desktop UI, NumPy for screen and memory analysis, PyTorch and Gymnasium for learning, SQLite and JSON for storage. Target platform is Windows; the code is kept cross-platform so it can be developed and tested on Linux CI.

## Legal

Retro AI Lab ships no ROMs and never modifies ROM files. Use games you legally own.

## Credits

Retro AI Lab is built on other people's work. Everything taken from another source is listed here; keep this list current when something new is added.

**Shipped inside the app**

| What | Where it came from | Licence |
|---|---|---|
| LuaSocket DLLs (`emulator/bizhawk/luasocket/x64/socket-windows-5-4.dll`, `-5-1.dll`) | Prebuilt binaries from the [Archipelago](https://github.com/ArchipelagoMW/Archipelago) multiworld project (`data/lua/x64/`), unmodified copies of [LuaSocket](https://github.com/lunarmodules/luasocket) by Diego Nehab | MIT (both); full text in `emulator/bizhawk/luasocket/LICENSE` |
| `emulator/bizhawk/socket.lua` loader | Written for Retro AI Lab, modelled on Archipelago's `data/lua/socket.lua` (how the DLL is found and `bind`/`connect` are added) | MIT (Archipelago); our file is part of this project |
| Tcl/Tk libraries and scripts (in the built app only, for the "starting" window) | Copied by PyInstaller from the Python the app is built with ([tcl.tk](https://www.tcl.tk)) | Tcl/Tk licence (BSD-style) |
| `packaging/splash.png`, the "starting" window's picture | Drawn for Retro AI Lab by `packaging/make_splash.py`; its lettering is set in [Inter](https://rsms.me/inter/) by Rasmus Andersson | Picture: part of this project. Inter: SIL Open Font Licence 1.1 |
| BizHawk bridge design (Lua script as a TCP server, newline-delimited JSON) | Approach borrowed from Archipelago's `connector_bizhawk_generic.lua`; no code copied | n/a |

**Libraries used (installed with the app)**

| Library | Used for | Licence |
|---|---|---|
| [PySide6 / Qt](https://www.qt.io/qt-for-python) | Desktop UI | LGPL v3 |
| [NumPy](https://numpy.org) | Screen and memory analysis | BSD 3-Clause |
| [PyInstaller](https://pyinstaller.org) | Windows build | GPL v2 with bootloader exception (output is not covered) |

**Development tools (not shipped)**

pytest, pytest-qt, pytest-cov, Hypothesis, Ruff, mypy, and [lupa](https://github.com/scoder/lupa) (runs the Lua bridge scripts in tests). All MIT, Apache 2.0 or MPL 2.0.

**Emulators the app talks to (not shipped)**

[BizHawk](https://tasvideos.org/BizHawk) (MIT) and [mGBA](https://mgba.io) (MPL 2.0). The Lua API reference at tasvideos.org/BizHawk/LuaFunctions was the source for the EmuHawk calls in the bridge script.
