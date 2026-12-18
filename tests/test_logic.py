"""Unit tests for the Pico code, run on a PC with MicroPython-only parts stubbed.

    python tests/test_logic.py          (or: python -m pytest tests)
"""
import builtins
import io
import os
import shutil
import sys
import tempfile
import types
from contextlib import redirect_stdout

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
PICO = os.path.join(ROOT, 'pico')

# --- stubs for MicroPython and the Pico hardware ---------------------------------
stub = types.ModuleType('micropython')
stub.viper = stub.native = lambda f: f
sys.modules['micropython'] = stub
builtins.ptr8 = builtins.ptr16 = builtins.ptr32 = lambda x: x
pins = {}


class Pin:
    OUT, IN = 1, 0

    def __init__(self, p, mode=None, value=None):
        if p == 'LED':
            raise ValueError
        self.p = p
        pins[p] = ('out', value or 0) if mode == 1 else ('in', None)

    def value(self, v=None):
        if v is None:
            return pins[self.p][1]
        pins[self.p] = ('out', v)


class ADC:
    def __init__(self, p):
        pass

    def read_u16(self):
        return 32768


machine = types.ModuleType('machine')
machine.Pin, machine.ADC = Pin, ADC
sys.modules['machine'] = machine
sys.path.insert(0, PICO)
sys.dont_write_bytecode = True

import decide                 # noqa: E402
import numlm                  # noqa: E402
import recognizer as rec      # noqa: E402

LM = numlm.NumLM(os.path.join(PICO, 'numlm.bin'))


def typed(text, top=255):
    return decide.understand(LM, [[(w, 0.0)] for w in text.split()], top)


# --- decision logic ----------------------------------------------------------------
def test_every_number_typed():
    wrong = [n for n in range(256) if typed(' '.join(decide.turkish(n)))[0] != n]
    assert not wrong, wrong


def test_invalid_phrases_rejected():
    for text in ('iki yüz yüz beş', 'on iki üç', 'yüz yüz', 'bir yüz', 'on on', 'sıfır bir',
                 'beş on', 'iki iki', 'yirmi on', 'dokuz yüz yüz'):
        n, r = typed(text)
        assert n is None, (text, n)
        assert 'valid' in r['reason'], (text, r['reason'])


def test_long_input_no_crash():
    for k in (5, 8, 30):
        n, r = typed(' '.join(['bir'] * k))
        assert n is None and 'more than' in r['reason']
    try:
        LM.hypotheses([[('bir', 0.0)]] * 17)
        assert False, 'expected ValueError'
    except ValueError:
        pass
    assert LM.translate(['bir'] * 30) == ([], '')


def test_four_led_mode():
    assert decide.words_for(15) == list(decide.TR_ONES) + ['on']
    assert len(decide.words_for(255)) == 20
    n, r = typed('on altı', top=15)
    assert n is None and '0-15' in r['reason']
    assert typed('on beş', top=15)[0] == 15


def test_confidence_rejects_unsure_choice():
    # two equally likely readings: NumLM cannot be sure, so nothing is shown
    slots = [[('iki', -0.69), ('üç', -0.69)], [('yüz', 0.0)]]       # 200 or 300 (> 255)
    assert decide.understand(LM, slots, 255)[0] == 200              # 300 cannot be shown
    slots = [[('iki', -0.69), ('üç', -0.69)]]                        # 2 or 3
    n, r = decide.understand(LM, slots, 255, min_conf=0.9)
    assert n is None and 'sure' in r['reason']


def test_rank_is_a_distribution():
    ranked, sure = rec.rank({0: 900, 1: 1000, 2: 1500}, 1300, best=3)
    assert [c for c, _ in ranked] == [0, 1, 2]
    total = sum(2.718281828 ** p for _, p in ranked)
    assert 0.99 < total < 1.01 and 0 <= sure <= 100


# --- recordings memory -------------------------------------------------------------
def test_memory_full_is_reported():
    folder = tempfile.mkdtemp()
    old = rec.MAX_REC
    try:
        rec.MAX_REC = 2
        path = os.path.join(folder, 'templates.bin')
        r = rec.Recognizer(path)
        word = bytearray([128] * (rec.NCEP * 20))
        assert r.add(1, word) and r.add(2, word)
        assert r.add(3, word) is False                  # full: must say so
        assert len(r.templates) == 2
        assert os.path.getsize(path) == 2 * (2 + len(word))   # nothing extra written
    finally:
        rec.MAX_REC = old
        shutil.rmtree(folder)


# --- main.py itself, on a simulated Pico ----------------------------------------------
def load_main(led_count):
    folder = tempfile.mkdtemp()
    for f in ('main.py', 'recognizer.py', 'decide.py', 'numlm.py', 'numlm.bin'):
        shutil.copy(os.path.join(PICO, f), folder)
    with open(os.path.join(folder, 'leds.txt'), 'w') as f:
        f.write(str(led_count))
    import select
    import time

    class Poll:
        def register(self, *a):
            pass

        def poll(self, t):
            return []
    select.poll, select.POLLIN = Poll, 1
    time.sleep_ms = lambda ms: None
    time.ticks_ms = lambda: int(time.time() * 1000)
    time.ticks_us = lambda: int(time.time() * 1e6)
    time.ticks_diff = lambda a, b: a - b
    time.ticks_add = lambda a, b: a + b
    here = os.getcwd()
    os.chdir(folder)
    env = {'__name__': 'main_test'}
    src = open('main.py', encoding='utf-8').read()
    with redirect_stdout(io.StringIO()):
        exec(src[:src.rindex('main()')], env)
    return env, folder, here


def test_main_four_led_training_list_and_commands():
    env, folder, here = load_main(4)
    try:
        assert [rec.WORDS[c] for c in env['needed_words']()] == decide.words_for(15)
        out = io.StringIO()
        with redirect_stdout(out):
            env['command']('t ' + ' '.join(['bir'] * 40))     # very long typed input
            env['command']('t iki yüz yüz beş')
            env['command']('t on iki')
        text = out.getvalue()
        assert 'at most 4 words' in text
        assert 'NUMBER 12' in text and 'NUMBER 205' not in text
        assert ''.join(str(pins[p][1]) for p in env['PINS_4']) == '1100'
    finally:
        os.chdir(here)
        shutil.rmtree(folder)


def test_main_record_when_full():
    env, folder, here = load_main(8)
    try:
        assert len(env['needed_words']()) == 20
        env['recognizer'].add = lambda c, f: False                # memory full
        env['capture'] = lambda **k: bytearray(rec.NCEP * 20)
        env['segmenter'].peak = 16 * 1000
        out = io.StringIO()
        with redirect_stdout(out):
            result = env['record'](3)
        assert result == 'full' and 'NOT saved' in out.getvalue() and '  saved' not in out.getvalue()
    finally:
        os.chdir(here)
        shutil.rmtree(folder)


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            try:
                fn()
                print('PASS', name)
            except Exception as e:                    # report and continue
                failed += 1
                print('FAIL', name, repr(e))
    print('%d failed' % failed)
    sys.exit(1 if failed else 0)
