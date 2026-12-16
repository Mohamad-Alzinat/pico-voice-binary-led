# Voice-controlled binary LED display: build guide

Raspberry Pi Pico 2 W, 4 LEDs, KY-037 microphone, MicroPython. Everything runs on the Pico, with no internet.

![Wiring diagram](wiring.svg)

## 1. How it recognises speech

The Pico cannot understand any speech out of the box. **You teach it your voice**: you say each number 0-15 five times, and it stores a "fingerprint" of each recording. Later it compares what it hears with those fingerprints (MFCC features, classified by a small model the Pico trains from your recordings).

- Works in English, Turkish, Arabic or any language, because it compares sounds.
- Works well mainly for the person who recorded. Another person should train it again.
- Say the number as one word group, without a long pause ("on iki", not "on ... iki").

## 2. Parts

| Part | Qty | Note |
|---|---|---|
| Raspberry Pi Pico 2 W with header pins | 1 | |
| KY-037 module | 1 | see the warning in section 8 |
| 5 mm LED (red, yellow or green) | 4 | blue and white are dim at 3.3 V |
| 330 Ω resistor | 4 | colours: orange, orange, brown, gold |
| 830-point breadboard | 1 | |
| Male-to-male jumpers | 5 | LEDs and ground |
| Male-to-female jumpers | 3 | microphone |
| Micro-USB **data** cable | 1 | a charge-only cable will not work |

Female-to-female jumpers are **not needed** with this layout, so you can drop them from your shopping list.

## 3. Wiring, step by step

**Unplug the USB cable while wiring.**

### 3.0 Finding holes on your board
- Hold the board upright as in your photo, with the `0` of the right-hand block at the top. The USB socket points to that end.
- **Row numbers in this guide are the numbers printed on the right-hand block.** Row 1 is one row below `0`. Ignore the left block's numbers: they count the other way.
- **Use the letters at the top end:** J I H G F, middle channel, E D C B A. The letters at the bottom end are different.
- The five holes of one row in one block are connected. The channel separates the two blocks.
- The Pico occupies rows 1 to 20.

### 3.1 Place the Pico
Push the Pico across the middle gap with the USB socket at row 1. Its pins go in **column H and column C**, rows 1 to 20. Press evenly until it sits flat.

### 3.2 LEDs and resistors

| LED | Binary value | GPIO (pin) | Male-male jumper | Resistor 330 Ω | LED long leg (+) | LED short leg (-) |
|---|---|---|---|---|---|---|
| LED1 | 8 | GP10 (14) | J14 → J35 | F35 → E35 | A35 | right blue rail |
| LED2 | 4 | GP11 (15) | J15 → J39 | F39 → E39 | A39 | right blue rail |
| LED3 | 2 | GP12 (16) | J16 → J43 | F43 → E43 | A43 | right blue rail |
| LED4 | 1 | GP13 (17) | J17 → J47 | F47 → E47 | A47 | right blue rail |

Then one jumper from **J18 (GND, pin 18) to the right blue (-) rail**.

The current path for each LED is: `GPIO → jumper → 330 Ω → LED long leg → LED short leg → GND rail`.

- A resistor has no direction. An LED does: the **long leg** is plus. The flat edge on the LED body marks the minus side.
- Every LED needs its own resistor. Current is about 4 mA per LED, which is safe for the Pico.
- Your power rails are broken half way down, near row 29. The LEDs are below the break, so the ground jumper from J18 must also go to the blue line **below the break** (beside row 32 or lower).

### 3.3 Microphone

Push the female end onto the KY-037 pin and the male end into the breadboard.

| KY-037 pin | Breadboard hole | Pico signal (pin) |
|---|---|---|
| + (VCC) | A5 | 3V3 OUT (36) |
| G (GND) | A8 | AGND (33) |
| AO (analog out) | A10 | GP26 / ADC0 (31) |
| DO | leave empty | |

**Power the sensor from 3V3 only.** At 5 V its output can damage the Pico input.

`DO` only says "loud or quiet", so it cannot be used for speech. The blue screw on the module adjusts `DO` only; turning it changes nothing here.

## 4. Install MicroPython and the program

1. Install **Thonny** from thonny.org.
2. Hold the **BOOTSEL** button on the Pico, plug in the USB cable, release the button. A drive named `RP2350` appears.
3. In Thonny: bottom-right corner → **Install MicroPython** → family **RP2**, variant **Raspberry Pi Pico 2 W** → Install.
   (Or download the Pico 2 W `.uf2` file from micropython.org and copy it onto the drive.)
4. Choose the interpreter **MicroPython (Raspberry Pi Pico)** in the bottom-right corner.
5. Open [pico/recognizer.py](pico/recognizer.py), then **File → Save as → Raspberry Pi Pico**, name `recognizer.py`.
6. Do the same with [pico/main.py](pico/main.py), name `main.py`.
7. Press the green **Run** button (or reconnect the USB cable).

`main.py` starts by itself every time the Pico gets power.

## 5. Test in this order

Type the commands in Thonny's **Shell** and press Enter.

| Step | Do | Expected |
|---|---|---|
| 1 | Power up | LED1, LED2, LED3, LED4 light one after another |
| 2 | `test` | LEDs count from 0000 to 1111 |
| 3 | `d 12` | 1100: LED1 and LED2 on |
| 4 | `mic` | quiet: small swing; speaking: swing clearly bigger, middle value steady |
| 5 | `train` | say each number when asked (5 rounds, about 5 to 8 minutes; if you stop, type `train` again to continue) |
| 6 | just speak | the LEDs show the number |

Recordings stay in the Pico's flash after power-off.

**Training tips:** quiet room, mouth 2-5 cm from the microphone, same distance and loudness every time, speak just after the prompt.

## 6. Daily use

The small on-board LED is on while the Pico is listening. Say a number and wait about a second (estimate, not yet measured on the board). Unknown sounds leave the display unchanged.

| Command | Use |
|---|---|
| `r 7` | add one more recording of 7 (helps a number that fails often) |
| `del 7` then `r 7` (five times) | redo a bad number |
| `word` | record your own word; saying it flashes all LEDs for 5 seconds |
| `del all` | start again, for a new speaker |
| `list` | count recordings and show how sure it must be |
| `limit 30` | how sure it must be (normal 15): raise it if wrong numbers are accepted, lower it if yours are ignored; `limit 0` = normal |

## 7. Troubleshooting

| Problem | Check |
|---|---|
| No `RP2350` drive | data cable; hold BOOTSEL while plugging in |
| `no module named recognizer` | save `recognizer.py` on the Pico itself, not only on the PC |
| One LED never lights | LED direction, the row numbers, the rail break |
| LEDs show the number backwards | LED1 (value 8) must be on GP10 |
| `mic` middle value near 0 or 4095 | AO and power wires |
| `mic` swing does not change when you speak | microphone too weak: see section 8 |
| Often wrong number | train again closer to the microphone; add recordings with `r` |
| Reacts to background noise | quieter room, or raise `limit` |

## 8. Warning about the KY-037 (read before buying)

The KY-037 is made to detect claps and noise. On most boards `AO` is the raw microphone with **no amplification**, so speech may be too faint to recognise.

In this project the `AO` signal rested very close to zero, and recognition stayed unreliable even with 15 recordings of each number.

**Recommendation:** buy a **MAX9814** (or MAX4466) microphone amplifier module instead of, or as well as, the KY-037. The code stays the same: `VCC → 3V3`, `GND → AGND`, `OUT → GP26`. (INMP441 I2S microphones need different code.)

## 9. Requirements check

| ID | Covered by |
|---|---|
| FR-01, FR-02 | 8 kHz sampling on GP26, MFCC processing |
| FR-03 | classifier for 0-15 (after training) |
| FR-04, FR-05, FR-06 | `show()` in `main.py` |
| FR-07 | display updates on each accepted number |
| FR-08 | "sureness" and similarity limits. It lowers false accepts but cannot remove them all |
