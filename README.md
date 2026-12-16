# Voice-controlled binary LED display (Raspberry Pi Pico 2 W)

Say a number from 0 to 15 and four LEDs show it in binary. A seventeenth word of your choice flashes all LEDs for 5 seconds. Everything runs on the Pico in MicroPython, with no internet connection.

![Wiring diagram](wiring.svg)

## Hardware

Raspberry Pi Pico 2 W, KY-037 (HW-484) microphone, 4 LEDs, 4 x 330 ohm resistors, breadboard and jumper wires. LEDs are on GP10-GP13 and the microphone's `AO` pin is on GP26.

## How it works

1. The microphone is sampled at 8 kHz and words are cut out by loudness.
2. Each word is turned into MFCC features.
3. A small kernel ridge classifier, trained on the Pico from your own recordings, picks the number or the word.
4. If it is not sure enough, the LEDs do not change.

## Files

| File | Purpose |
|---|---|
| `pico/main.py` | the program: LEDs, microphone, commands |
| `pico/recognizer.py` | speech detection, features and classifier |
| `BUILD_GUIDE.md` | wiring, installation and troubleshooting |

## Quick start

Copy both files in `pico/` to a Pico running MicroPython, open the serial shell, type `train` and say each number when asked. Type `word` to record the flash word. Recordings are not included: the program has to learn your voice.

## Limits

- It works mainly for the person who recorded.
- Recognition is far from perfect. With the KY-037, expect to repeat some words. A MAX9814 microphone module is likely to do better (not tested here).
- It holds at most 260 recordings, and rebuilding the model with about 245 takes around 2 minutes.

Built with the help of Claude (Anthropic) as a coding assistant.
