# Practise on an emulator inside the app

27 December 2026. For Boss, who asked what could be copied from other projects to help the app further.

## Why

The AI now learns from every step it plays, and needs hundreds of thousands to many millions of them. On Boss's PC one game makes about 60 steps a second, because every step goes to BizHawk and back with a picture: 341 frames a second with a picture at every fourth, 1,004 without.

Where a step of practice goes (4 frames, milliseconds; the emulator inside the program was timed on the cloud machine with a Genesis game):

| | BizHawk on the PC | inside the program |
|---|---|---|
| Emulator, with the picture | 11.7 | 1.6 to 2.5 |
| Network: choosing a move and studying | about 2.2 | 2.2 |
| The rest of the app | about 3 | about 3 |
| Steps a second | about 60 | about 130 to 150 |

So about twice as fast to begin with, and the emulator no longer sets the limit. After that the app's own 3 milliseconds and the network are next.

## Goal

- The app can play a game on an emulator core it runs itself, with everything the AI needs: pictures, memory, buttons, saves, any speed.
- Nothing new to install in Python, and nothing shipped with the app that is not ours to ship.
- What was learned there is the same kind of thing as on BizHawk: same memory, same moves, same network.

## Not goals

- Replacing BizHawk. It stays, for watching, for a person's own play, and for consoles without a core.
- Shipping cores or games. Core licences differ, and some forbid selling.

## Approaches

1. **Talk to libretro cores directly (chosen).** These are the emulators RetroArch uses: one file for each console, all with the same few functions. A trial in 60 lines of Python ran one here without anything new: 1,586 frames a second with pictures, and the same frames played twice from one save gave the same memory.
2. stable-retro as it is. Its page names Windows only through a Linux layer, it wants a file for each game, and it is one more thing to install.
3. A faster link to BizHawk. The limit is inside EmuHawk when pictures are wanted: 341 frames a second is what it makes, not what the link carries.

## The parts

1. `emulator/libretro/core.py`: one core and one game, through the libretro functions. Knows nothing of the app.
2. `emulator/libretro/adapter.py`: that core as an `EmulatorAdapter`. Memory regions are named as BizHawk's are, so what was found about a game holds on both.
3. The core runs in a process of its own, so that a core that crashes ends the connection and not the app.
4. The console page: choose a game file. The app looks for cores where RetroArch keeps them, and says which one is missing if there is none.

## Left open

- Where a person without RetroArch gets a core: decided by Boss on 27 December, "Yes, fetch it when I click". The app offers a button that downloads the one file from libretro's own site.
- Whether a network trained on one emulator plays as well on the other. The pictures should be all but the same; to be measured.

## When to stop

If part 2 does not make practice at least one and a half times as fast as BizHawk on Boss's PC, parts 3 and 4 are not built, and Boss is told so.

**Measured, 27 December:** Smash T.V. 88 and 89 steps a second against 20 and 20 with BizHawk; Balloon Fight 48 against 38, where the faster run also did a round of the app's own questions that the other did not reach. Parts 3 and 4 are built.
