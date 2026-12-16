# Voice-controlled binary LED display - Raspberry Pi Pico 2 W (MicroPython)
# Save this file on the Pico as main.py, next to recognizer.py.
import gc
import select
import sys
import time
from array import array

import micropython
from machine import ADC, Pin

import recognizer as rec

# ------------------------------------------------------------------ wiring
LED_PINS = (10, 11, 12, 13)   # LED1 (value 8), LED2 (4), LED3 (2), LED4 (1)
MIC_PIN = 26                  # KY-037 "AO" -> GP26 (physical pin 31)
MIN_RECORD = 100              # quieter recordings (ADC steps) are not saved
SAMPLES = 5                   # recordings of each number made by "train"

leds = [Pin(p, Pin.OUT, value=0) for p in LED_PINS]
mic = ADC(Pin(MIC_PIN))
try:
    status = Pin('LED', Pin.OUT)      # on-board LED: on = listening
except (TypeError, ValueError):
    status = None


def show(number):
    for i, led in enumerate(leds):
        led.value((number >> (3 - i)) & 1)


def flash(seconds=5):
    """Blink all four LEDs together, then show again what was there before."""
    before = [led.value() for led in leds]
    for i in range(seconds * 4):      # on and off every quarter second
        for led in leds:
            led.value(1 - i % 2)
        time.sleep_ms(250)
    for led, value in zip(leds, before):
        led.value(value)


def label(number):
    return 'THE WORD' if number == rec.WORD else str(number)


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


def capture(timeout_s=None, prompt=None):
    """Wait for one word. Returns its features, or None (timeout / command)."""
    global pending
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
        if not segmenter.active and count % 8 == 0:
            if timeout_s is None:
                line = typed_line()
                if line:
                    pending = line
                    listening(False)
                    return None
            elif time.ticks_diff(time.ticks_ms(), start) > timeout_s * 1000:
                listening(False)
                return None
    listening(False)
    print('  heard %.2f s, loudness %d ADC steps' % (segmenter.length / rec.RATE, segmenter.peak // 16))
    if segmenter.peak // 16 < 60:
        print('  WARNING: signal is very weak. Speak closer to the microphone.')
    gc.collect()
    return features.extract(segmenter.audio, segmenter.length)


def record(number):
    print('Next: ' + label(number))
    f = capture(timeout_s=6, prompt='        >>> SAY %s NOW <<<' % label(number))
    if f is None:
        print('  nothing heard, not saved')
        return False
    if segmenter.peak // 16 < MIN_RECORD:
        print('  too weak, not saved - say it again, closer to the microphone')
        time.sleep_ms(600)
        return False
    recognizer.add(number, f)
    print('  saved')
    time.sleep_ms(400)
    return True


def count(number):
    return sum([1 for t in recognizer.templates if t[0] == number])


def train(numbers, rounds):
    """Record until every number has `rounds` recordings (safe to run again)."""
    print('Training: %d recordings of each number. Say it once when asked.' % rounds)
    for s in range(5, 0, -1):
        print('Starting in', s)
        time.sleep(1)
    for r in range(rounds):
        print('Round %d of %d' % (r + 1, rounds))
        for n in numbers:
            if count(n) > r:
                continue
            show(min(n, 15))
            for _ in range(6):
                if record(n):
                    break
    recognizer.calibrate()
    show(0)
    missing = [n for n in numbers if count(n) < rounds]
    if missing:
        print('Still missing recordings for', missing, '- type train again')
    else:
        print('Training finished. Sureness needed =', recognizer.limit)


def list_templates():
    for n in range(16):
        print('  %2d (%s): %d recording(s)' % (n, '{:04b}'.format(n), count(n)))
    print('  the word: %d recording(s)' % count(rec.WORD))
    print('Sureness needed =', recognizer.limit)


def led_test():
    for n in range(16):
        print(n, '{:04b}'.format(n))
        show(n)
        time.sleep_ms(400)
    show(0)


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
Commands (type and press Enter):
  test        count 0..15 on the LEDs
  d 12        show a number without the microphone
  mic         check the microphone signal
  train       record every number 0..15, 5 times each
  r 7         add one more recording of number 7
  word        record the word that flashes the LEDs, 5 times
  del 16      delete the recordings of that word
  list        show what has been recorded
  del 7       delete the recordings of number 7
  del all     delete every recording
  limit 30    how sure it must be, 1-100 (limit 0 = normal)
  help        show this list
Otherwise just speak: the program is always listening.
"""


def command(line):
    words = line.lower().split()
    if not words:
        return
    name = words[0]
    try:
        value = int(words[1]) if len(words) > 1 and words[1] != 'all' else None
        if name == 'test':
            led_test()
        elif name == 'd' and value is not None and 0 <= value <= 15:
            show(value)
            print(value, '->', '{:04b}'.format(value))
        elif name == 'mic':
            mic_test()
        elif name == 'train':
            train(range(16), SAMPLES)
        elif name == 'r' and value is not None and 0 <= value <= 15:
            record(value)
            recognizer.calibrate()
        elif name == 'word':
            train((rec.WORD,), 5)
        elif name == 'list':
            list_templates()
        elif name == 'del' and len(words) > 1 and (words[1] == 'all' or 0 <= value <= rec.WORD):
            recognizer.remove(value)
            recognizer.calibrate()
            print('deleted')
        elif name == 'limit' and value is not None:
            recognizer.manual_limit = value or None
            print('Sureness needed =', recognizer.limit)
        else:
            print(HELP)
    except ValueError:
        print(HELP)


pending = None


def main():
    global pending
    for i in (8, 4, 2, 1, 0):          # start-up check: one LED at a time
        show(i)
        time.sleep_ms(200)
    print(HELP)
    if not recognizer.templates:
        print('No recordings yet. Type: train')
    while True:
        f = capture()
        if f is None:
            if pending:
                line, pending = pending, None
                command(line)
            continue
        if not recognizer.templates:
            print('  No recordings yet. Type: train')
            continue
        number, closest, score, second = recognizer.match(f)
        if closest is None:
            print('  too short to be a number - display unchanged')
        elif number is None:
            print('  not recognised (closest %d, sure %d, needs %d) - display unchanged'
                  % (closest, score, recognizer.limit))
        elif number == rec.WORD:
            print('  THE WORD  ->  all LEDs flash for 5 seconds   (sure %d)' % score)
            flash()
        else:
            show(number)
            print('  NUMBER %d  ->  %s   (sure %d)' % (number, '{:04b}'.format(number), score))


main()
