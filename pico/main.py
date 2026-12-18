# Voice-controlled binary LED display - Raspberry Pi Pico 2 W (MicroPython)
#
#   microphone -> recognizer.py: each spoken word is compared with your recordings
#                 (MFCC features + dynamic time warping) -> 5 likely words per sound
#              -> numlm.py: NumLM, a small transformer language model, chooses the word
#                 sequence that forms a Turkish number and writes its digits
#              -> decide.py: the digits must match the words (Turkish number grammar) and
#                 NumLM must be sure enough; otherwise the display is left unchanged
#              -> 4 LEDs (0-15) or 8 LEDs (0-255) show the number in binary
#
# Files on the Pico: main.py, recognizer.py, decide.py, numlm.py, numlm.bin
import gc
import math
import select
import sys
import time
from array import array

import micropython
from machine import ADC, Pin

import recognizer as rec
import numlm
import decide

# ------------------------------------------------------------------ wiring
# Two set-ups, chosen with the command "leds 4" or "leds 8" (saved on the Pico):
#   4 LEDs: GP10..GP13 show 8, 4, 2, 1          -> numbers 0-15
#   8 LEDs: GP10..GP13 show 128, 64, 32, 16,
#           GP6..GP9   show 8, 4, 2, 1          -> numbers 0-255
PINS_4 = (10, 11, 12, 13)
PINS_8 = (10, 11, 12, 13, 6, 7, 8, 9)
SETTING_FILE = 'leds.txt'
MIC_PIN = 26                  # KY-037 "AO" -> GP26 (physical pin 31)
MIN_RECORD = 100              # quieter recordings (ADC steps) are not saved
MIN_LISTEN = 100              # quieter sounds are ignored while listening (same limit)
SAMPLES = 10                  # recordings of each word made by "train"
PHRASE_GAP = 1.5              # seconds of silence that end a number
SHOW_ENGLISH = False          # spoken numbers: also let the model write English (slower)

leds = []
top = 255                     # largest number the LEDs can show


def use_leds(count):
    """Switch between the 4-LED and 8-LED set-up."""
    global leds, top
    pins = PINS_8 if count == 8 else PINS_4
    for p in PINS_8:
        if p not in pins:
            Pin(p, Pin.IN)    # unused pins are switched off completely (no output)
    leds = [Pin(p, Pin.OUT, value=0) for p in pins]
    top = (1 << len(leds)) - 1


def needed_words():
    """Word classes the current set-up needs: 4 LEDs -> 11 words (0-15), 8 LEDs -> 20."""
    return [rec.WORDS.index(w) for w in decide.words_for(top)]


def allowed_words():
    """Classes the microphone may hear: the needed words and the flash word."""
    return set(needed_words()) | {rec.FLASH}


def max_words():
    return 2 if top <= 15 else decide.MAX_WORDS   # "on beş" / "iki yüz elli beş"


def saved_led_count():
    try:
        with open(SETTING_FILE) as f:
            return 4 if f.read().strip() == '4' else 8
    except OSError:
        return 8


use_leds(saved_led_count())
mic = ADC(Pin(MIC_PIN))
try:
    status = Pin('LED', Pin.OUT)      # on-board LED: on = listening, speak now
except (TypeError, ValueError):
    status = None


def show(number):
    bits = len(leds)
    for i, led in enumerate(leds):
        led.value((number >> (bits - 1 - i)) & 1)


def binary(number):
    return ('{:0%db}' % len(leds)).format(number)


def flash(seconds=5):
    """Blink all LEDs together, then show again what was there before."""
    before = [led.value() for led in leds]
    for i in range(seconds * 4):      # on and off every quarter second
        for led in leds:
            led.value(1 - i % 2)
        time.sleep_ms(250)
    for led, value in zip(leds, before):
        led.value(value)


def label(c):
    return 'YOUR FLASH WORD' if c == rec.FLASH else rec.WORDS[c]


def listening(on):
    if status:
        status.value(1 if on else 0)


# ---------------------------------------------------------------- sampling
block = array('H', bytes(2 * rec.BLOCK))
period_us = 1000000 // rec.RATE
next_sample = time.ticks_us()


@micropython.native
def read_block():
    global next_sample
    read = mic.read_u16
    ticks = time.ticks_us
    diff = time.ticks_diff
    add = time.ticks_add
    t = next_sample
    if diff(ticks(), t) > 2000:       # we were busy: start a fresh schedule
        t = ticks()
    for i in range(rec.BLOCK):
        while diff(t, ticks()) > 0:
            pass
        block[i] = read()
        t = add(t, period_us)
    next_sample = t


# -------------------------------------------------------------- the program
segmenter = rec.Segmenter()
features = rec.Features()
recognizer = rec.Recognizer()
gc.collect()
print('Loading the language model...')
lm = numlm.NumLM()
gc.collect()

keyboard = select.poll()
keyboard.register(sys.stdin, select.POLLIN)


def typed_line():
    if keyboard.poll(0):
        return sys.stdin.readline().strip()
    return None


def settle():
    """Forget old audio and let the noise level adapt (about half a second)."""
    segmenter.reset()
    for _ in range(30):
        read_block()
        segmenter.feed(block)
    segmenter.reset()


def capture(timeout_s=None, prompt=None, quick=False):
    """Wait for one word. Returns its features, or None (timeout / command)."""
    global pending
    if quick:
        segmenter.reset()         # the next word of a number: listen at once
    else:
        settle()
    listening(True)
    if prompt:
        print(prompt)
    start = time.ticks_ms()
    count = 0
    while True:
        read_block()
        if segmenter.feed(block):
            break
        count += 1
        if count % 8 == 0:
            line = typed_line()               # a typed command always wins, even during noise
            if line:
                pending = line
                listening(False)
                return None
            if (timeout_s is not None and not segmenter.active
                    and time.ticks_diff(time.ticks_ms(), start) > timeout_s * 1000):
                listening(False)
                return None
    listening(False)
    print('  heard %.2f s, loudness %d ADC steps' % (segmenter.length / rec.RATE, segmenter.peak // 16))
    gc.collect()
    return features.extract(segmenter.audio, segmenter.length)


# ------------------------------------------------------------- understanding
def understand(slots, english=SHOW_ENGLISH):
    """NumLM chooses the words and writes the digits; decide.py checks the result."""
    t = time.ticks_ms()
    try:
        n, r = decide.understand(lm, [[(rec.WORDS[c], p) for c, p in options] for options in slots],
                                 top, english=english)
    except (ValueError, MemoryError) as e:
        print('  language model error: %s - display unchanged' % e)
        return None
    ms = time.ticks_diff(time.ticks_ms(), t)
    print('  language model (%d ms): %s  ->  %s%s  (sure %d%%)' % (
        ms, ' '.join(r['words']) or '?', r['digits'] or '?',
        ('  ->  ' + ' '.join(r['english'])) if r['english'] else '', int(100 * r['conf'])))
    if n is None:
        print('  %s - display unchanged' % r['reason'])
    return n


def listen():
    """Hear one number (1 to 4 words with short pauses). Returns a number, 'flash' or None."""
    slots = []
    f = capture()
    while f is not None:
        if segmenter.peak // 16 < MIN_LISTEN:
            print('  too quiet - ignored')
        else:
            options, nearest, sure = recognizer.options(f, best=decide.OPTIONS, allowed=allowed_words())
            if not options or nearest < rec.NEAR:
                print('  not a word I know - ignored')
            elif not slots and options[0][0] == rec.FLASH and sure >= rec.FLASH_SURE:
                return 'flash'
            else:
                options = [(c, p) for c, p in options if c != rec.FLASH]
                if options:
                    slots.append(options)
                    print('  word %d: %s' % (len(slots), ', '.join(
                        ['%s %d%%' % (rec.WORDS[c], int(100 * math.exp(p))) for c, p in options[:3]])))
        if len(slots) >= max_words():
            break
        f = capture(timeout_s=PHRASE_GAP, quick=True)
    if not slots or pending:
        return None
    return understand(slots)


# ------------------------------------------------------------------- training
def record(c):
    print('Next: ' + label(c))
    f = capture(timeout_s=6, prompt='        >>> SAY %s NOW <<<' % label(c).upper())
    if f is None:
        print('  nothing heard, not saved')
        return False
    if segmenter.peak // 16 < MIN_RECORD:
        print('  too weak, not saved - say it again, closer to the microphone')
        time.sleep_ms(600)
        return False
    if not recognizer.add(c, f):
        print('  memory for recordings is full - NOT saved (delete some with: del <word>)')
        return 'full'
    print('  saved')
    time.sleep_ms(400)
    return True


def count(c):
    return sum([1 for t in recognizer.templates if t[0] == c])


def train(classes, rounds):
    """Record until every word has `rounds` recordings (safe to run again)."""
    print('Training: %d recordings of each word. Say it once when asked.' % rounds)
    for s in range(5, 0, -1):
        print('Starting in', s)
        time.sleep(1)
    for r in range(rounds):
        print('Round %d of %d' % (r + 1, rounds))
        for c in classes:
            if count(c) > r:
                continue
            for _ in range(6):
                result = record(c)
                if result == 'full':
                    recognizer.calibrate()
                    return
                if result:
                    break
    recognizer.calibrate()
    missing = [label(c) for c in classes if count(c) < rounds]
    if missing:
        print('Still missing recordings for', missing, '- type train again')
    else:
        print('Training finished.')


def word_class(text):
    """'yüz', '19' or 'flash' -> class number, or None."""
    if text == 'flash':
        return rec.FLASH
    if text.isdigit() and int(text) <= rec.FLASH:
        return int(text)
    return rec.WORDS.index(text) if text in rec.WORDS else None


def list_templates():
    for c in range(rec.CLASSES):
        print('  %2d %-16s %d recording(s)' % (c, label(c), count(c)))
    print('  total %d of %d' % (len(recognizer.templates), rec.MAX_REC))


def led_test():
    for n in range(top + 1):
        show(n)
        time.sleep_ms(30 if top > 15 else 300)
    walk_leds()


def walk_leds():
    for i in range(len(leds), -1, -1):        # one LED at a time, from the top
        show((1 << i) >> 1)
        time.sleep_ms(150)


def mic_test():
    print('Microphone test for 10 s. Stay quiet, then speak.')
    end = time.ticks_add(time.ticks_ms(), 10000)
    while time.ticks_diff(end, time.ticks_ms()) > 0:
        low, high = 65535, 0
        for _ in range(12):
            read_block()
            low = min(low, min(block))
            high = max(high, max(block))
        swing = (high - low) // 16
        print('  middle %4d  swing %4d  %s' % ((high + low) // 32, swing, '#' * min(swing // 20, 50)))


HELP = """
Speak a number (0-15 with 4 LEDs, 0-255 with 8) in Turkish, one word at a time with a short
pause ("iki ... yuz ... elli ... bes"). Speak while the small LED is on.

Commands (type and press Enter):
  t iki yüz elli beş  give the language model words by keyboard (no microphone)
  d 200        show a number without the microphone
  leds 4       use 4 LEDs (0-15)    leds 8 = use 8 LEDs (0-255)
  test         count up on the LEDs
  mic          check the microphone signal
  train        record each word this LED set-up needs 10 times (4 LEDs: 11 words, 8: 20)
  r yüz        add one more recording of a word (name or number 0-19)
  word         record your flash word 5 times
  list         show what has been recorded
  del yüz      delete the recordings of a word   (del all = everything)
  help         show this list
"""


def command(line):
    words = line.lower().split()
    if not words:
        return
    name, rest = words[0], words[1:]
    if name == 't' and rest:
        unknown = [w for w in rest if w not in lm.id or w not in rec.WORDS]
        if unknown:
            print('unknown words:', unknown[:5], '- use:', ' '.join(rec.WORDS))
            return
        if len(rest) > decide.MAX_WORDS:
            print('at most %d words (e.g. iki yüz elli beş)' % decide.MAX_WORDS)
            return
        n = understand([[(rec.WORDS.index(w), 0.0)] for w in rest], english=True)
        if n is not None:
            show(n)
            print('  NUMBER %d  ->  %s' % (n, binary(n)))
    elif name == 'leds' and rest in (['4'], ['8']):
        use_leds(int(rest[0]))
        with open(SETTING_FILE, 'w') as f:
            f.write(rest[0])
        print('Using %d LEDs: numbers 0-%d (saved)' % (len(leds), top))
        walk_leds()
    elif name == 'd' and rest and rest[0].isdigit() and int(rest[0]) <= top:
        show(int(rest[0]))
        print(rest[0], '->', binary(int(rest[0])))
    elif name == 'd' and rest and rest[0].isdigit():
        print('%d LEDs show 0-%d. For bigger numbers type: leds 8' % (len(leds), top))
    elif name == 'test':
        led_test()
    elif name == 'mic':
        mic_test()
    elif name == 'train':
        train(needed_words(), SAMPLES)
    elif name == 'r' and rest and word_class(rest[0]) is not None:
        record(word_class(rest[0]))
        recognizer.calibrate()
    elif name == 'word':
        train((rec.FLASH,), 5)
    elif name == 'list':
        list_templates()
    elif name == 'del' and rest and (rest[0] == 'all' or word_class(rest[0]) is not None):
        recognizer.remove(None if rest[0] == 'all' else word_class(rest[0]))
        recognizer.calibrate()
        print('deleted')
    else:
        print(HELP)


pending = None


def main():
    global pending
    walk_leds()                                   # start-up check: one LED at a time
    print(HELP)
    print('Using %d LEDs: numbers 0-%d. Change with: leds 4 / leds 8' % (len(leds), top))
    missing = [rec.WORDS[c] for c in needed_words() if not count(c)]
    if missing:
        print('Not recorded yet:', ' '.join(missing), '- type: train')
    while True:
        try:
            result = listen()
            if result is None:
                if pending:
                    line, pending = pending, None
                    print('> ' + line)
                    command(line)
            elif result == 'flash':
                print('  FLASH WORD  ->  all LEDs flash for 5 seconds')
                flash()
            else:
                show(result)
                print('  NUMBER %d  ->  %s' % (result, binary(result)))
        except Exception as e:          # keep running: report the problem and listen again
            pending = None
            print('error: %r - continuing' % e)
            gc.collect()


main()
