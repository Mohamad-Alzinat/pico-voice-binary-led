# Voice-controlled binary LED display (4 or 8 LEDs): build guide

Raspberry Pi Pico 2 W, 4 or 8 LEDs, KY-037 (HW-484) microphone, MicroPython. Say a number in Turkish and the LEDs show it in binary: 0-15 with 4 LEDs, 0-255 with 8 LEDs. Everything runs on the Pico, with no internet.

![Wiring diagram](wiring.svg)

## 1. How it works

```
microphone -> word matching  -> 5 likely words -> NumLM language model -> digits -> check -> LEDs
              (recognizer.py)   "otuz 70%,        (numlm.py, numlm.bin)    "35"     100011
                                 on 20% ..."
```

1. **Word matching** (`recognizer.py`): cuts the sound into words, turns each word into MFCC features and compares it with every one of your recordings using dynamic time warping (DTW), which allows a word to be said faster or slower than when it was recorded. For every word it gives the 3 closest Turkish number words, with probabilities.
2. **Language model NumLM** (`numlm.py`): a small transformer in the Llama / TinyStories style, 28,864 parameters, stored as 8-bit numbers (33 KB). It
   - picks the most sensible word sequence from the guesses (beam search). If the first guesses are "iki yüz yüz beş", which is not a number, it chooses the guesses that do form one ("iki yüz elli beş");
   - writes the digits of the number: `iki yüz elli beş → 255`. For typed input (`t ...`) it also writes the English: `two hundred fifty five`.
3. The number is shown on 4 or 8 LEDs.

You speak **one word at a time with a short pause**, while the small LED on the Pico is on: "iki ... yüz ... elli ... beş". After 1.5 seconds of silence the number is complete.

The word matching has to learn your voice: you record each word 10 times. The language model is already trained (see `llm/`) and needs no recordings.

| Set-up | Words to record | Numbers |
|---|---|---|
| 4 LEDs | sıfır, bir, iki, üç, dört, beş, altı, yedi, sekiz, dokuz, on | 0-15 |
| 8 LEDs | the 11 above + yirmi, otuz, kırk, elli, altmış, yetmiş, seksen, doksan, yüz | 0-255 |

In 4-LED mode the program listens only for the 11 words it needs and at most 2 words per number.

## 2. Parts

| Part | Qty | Note |
|---|---|---|
| Raspberry Pi Pico 2 W with header pins | 1 | |
| KY-037 / HW-484 module | 1 | see the warning in section 8 |
| 5 mm LED (red, yellow or green) | 4 or 8 | blue and white are dim at 3.3 V |
| 330 Ω resistor | 4 or 8 | colours: orange, orange, brown, gold |
| 830-point breadboard | 1 | |
| Male-to-male jumpers | 5 or 9 | LEDs and ground |
| Male-to-female jumpers | 3 | microphone |
| Micro-USB **data** cable | 1 | a charge-only cable will not work |

## 3. Wiring, step by step

**Unplug the USB cable while wiring.**

### 3.0 Finding holes on your board
- Hold the board upright with the `0` of the right-hand block at the top. The USB socket points to that end.
- **Row numbers in this guide are the numbers printed on the right-hand block.** Ignore the left block's numbers: they count the other way.
- **Use the letters at the top end:** J I H G F, middle channel, E D C B A.
- The five holes of one row in one block are connected. The channel separates the two blocks.
- The Pico occupies rows 1 to 20.

### 3.1 Place the Pico
Push the Pico across the middle gap with the USB socket at row 1. Its pins go in **column H and column C**, rows 1 to 20.

### 3.2 LEDs and resistors

The program works with **4 LEDs (0-15)** or **8 LEDs (0-255)**. Type `leds 4` or `leds 8` once; the Pico remembers it after power-off.

- **4 LEDs:** build only LED1-LED4 below. They show 8, 4, 2, 1.
- **8 LEDs:** build all eight. LED1-LED4 then show 128, 64, 32, 16 and LED5-LED8 show 8, 4, 2, 1.

Switching is safe both ways. With `leds 4`, pins GP6-GP9 are switched off (input), so nothing is driven even if LED5-LED8 are still plugged in. With `leds 8` and only 4 LEDs fitted, the unused pins drive nothing and draw no current; only the display is incomplete. Speed is the same in both set-ups.

LED1 is the top LED and the highest value. For the 4-LED set-up, build LED1-LED4 only.

| LED | Value | GPIO (pin) | Male-male jumper | Resistor 330 Ω | LED long leg (+) | LED short leg (-) |
|---|---|---|---|---|---|---|
| LED1 | 128 | GP10 (14) | J14 → J35 | F35 → E35 | A35 | right blue rail |
| LED2 | 64 | GP11 (15) | J15 → J39 | F39 → E39 | A39 | right blue rail |
| LED3 | 32 | GP12 (16) | J16 → J43 | F43 → E43 | A43 | right blue rail |
| LED4 | 16 | GP13 (17) | J17 → J47 | F47 → E47 | A47 | right blue rail |
| LED5 | 8 | GP6 (9) | J9 → J50 | F50 → E50 | A50 | right blue rail |
| LED6 | 4 | GP7 (10) | J10 → J53 | F53 → E53 | A53 | right blue rail |
| LED7 | 2 | GP8 (11) | J11 → J56 | F56 → E56 | A56 | right blue rail |
| LED8 | 1 | GP9 (12) | J12 → J59 | F59 → E59 | A59 | right blue rail |

Then one jumper from **J18 (GND, pin 18) to the right blue (-) rail below the break** (beside row 32 or lower).

- The current path for each LED is `GPIO → jumper → 330 Ω → LED long leg → LED short leg → GND rail`.
- The **long leg** of an LED is plus. Every LED needs its own resistor. About 4 mA per LED, 32 mA with all 8 on: safe for the Pico.
- The power rails are broken near row 29. All LEDs are below the break.
- LED1-LED4 are wired the same in both set-ups: only their values change (8, 4, 2, 1 with 4 LEDs; 128, 64, 32, 16 with 8 LEDs).

### 3.3 Microphone

| HW-484 pin | Breadboard hole | Pico signal (pin) |
|---|---|---|
| + (VCC) | A5 | 3V3 OUT (36) |
| G (GND) | A8 | AGND (33) |
| AO (analog out) | A10 | GP26 / ADC0 (31) |
| DO | leave empty | |

**Power the sensor from 3V3 only.** At 5 V its output can damage the Pico input.

## 4. Install

Copy these five files to the Pico (Thonny: open the file, **File → Save as → Raspberry Pi Pico**; or `mpremote cp`):

| File | What it is |
|---|---|
| `pico/main.py` | the program |
| `pico/recognizer.py` | speech model |
| `pico/decide.py` | decision: grammar check and confidence |
| `pico/numlm.py` | language model code |
| `pico/numlm.bin` | language model weights (33 KB) |

`main.py` starts by itself every time the Pico gets power. Start-up takes about 2 seconds.

With `mpremote` (`pip install mpremote`), from the project folder:

```
mpremote cp pico/main.py :main.py + cp pico/recognizer.py :recognizer.py + cp pico/decide.py :decide.py + cp pico/numlm.py :numlm.py + cp pico/numlm.bin :numlm.bin
mpremote repl
```

In the shell, press Ctrl+D to restart the program; Ctrl+] leaves the shell.

## 5. Test in this order

Type the commands in the serial shell and press Enter.

| Step | Do | Expected |
|---|---|---|
| 1 | Power up | the LEDs light one after another |
| 1b | `leds 4` or `leds 8` | choose your set-up (saved) |
| 2 | `test` | LEDs count from 0 to 255 |
| 3 | `d 9` (4 LEDs) or `d 200` (8 LEDs) | 1001 or 11001000 |
| 4 | `t on beş` or `t iki yüz elli beş` | the language model alone, no microphone: all LEDs on |
| 5 | `mic` | speaking makes the swing clearly bigger |
| 6 | `train` | record each needed word 10 times (4 LEDs: 11 words, 8 LEDs: 20; only words not yet recorded) |
| 7 | speak "iki ... yüz ... elli ... beş" | 11111111 |

## 6. Commands

| Command | Use |
|---|---|
| `leds 4` / `leds 8` | choose the set-up; saved on the Pico |
| `t on iki` | type words for the language model (12) |
| `d 77` | show a number directly |
| `r yüz` | add one recording of a word (or its number 0-19) |
| `del yüz` then `r yüz` | redo a bad word |
| `word` | record your flash word: saying it flashes all LEDs for 5 seconds |
| `list` | count the recordings (at most 300) |
| `del all` | start again, for a new speaker |

## 7. Troubleshooting

| Problem | Check |
|---|---|
| One LED never lights | LED direction, row numbers, the rail break |
| Number shown backwards | LED1 must be on GP10; with 8 LEDs, LED8 (1) on GP9 |
| Numbers above 15 are ignored | you are in 4-LED mode: type `leds 8` |
| Words run together | pause a little between words; speak while the small LED is on |
| A number ends too early | the pause between two words was longer than 1.5 s |
| Often the wrong word | add recordings of that word with `r`; record and speak at the same distance from the microphone |
| A typed command does nothing | wait for the `> command` echo; it is read within a fraction of a second |
| `memory for recordings is full - NOT saved` | 300 recordings at most: delete some with `del` |
| `not sure enough` / `not a valid Turkish number` | the display is kept on purpose; say the number again, clearly |

## 8. Accuracy and the microphone

Measured on the PC with one speaker's 204 real recordings: each recording is left out and matched against all the others, then numbers are built from those results (`llm/evaluate.py`, full table in `results/evaluation.md`). Out of 300 numbers, correct / wrong / not shown:

| Set-up | Word matching alone | With NumLM (as on the Pico) |
|---|---|---|
| 4 LEDs (0-15) | 239 / 53 / 8 | 238 / 32 / 30 |
| 8 LEDs (0-255) | 172 / 52 / 76 | 166 / 31 / 103 |

Live use is usually a little worse than this. The weak point is the microphone: the KY-037 is made to detect claps and its `AO` signal is not amplified, so quiet words are often lost. The language model corrects some mistakes, because it knows which word sequences form a number, but it cannot recover sound the microphone did not capture.

**Recommendation:** a **MAX9814** microphone amplifier module (`VCC → 3V3`, `GND → AGND`, `OUT → GP26`, no code change; record the words again). Not tested in this project.

## 9. Requirements check

| ID | Covered by |
|---|---|
| FR-01, FR-02 | 8 kHz sampling on GP26, MFCC features, DTW word matching |
| FR-03 | word matching (20 words) + NumLM language model (0-255) |
| FR-04 to FR-06 | `show()` in `main.py`, 4 or 8 LEDs (`leds 4` / `leds 8`) |
| FR-07 | display updates on each accepted number |
| FR-08 | unknown sounds and numbers the language model cannot read leave the display unchanged; this lowers false results but cannot remove them all |
