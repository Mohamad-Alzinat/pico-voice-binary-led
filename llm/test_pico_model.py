"""Runs the Pico's own NumLM code (pico/numlm.py) on the PC and checks it.

1. Translation of every number 0-255 with the 8-bit model.
2. Noisy-microphone test: each heard word is replaced by a wrong word with some
   probability, the way a weak microphone confuses words. Compares picking the
   acoustically best word with letting the language model choose.
"""
import builtins
import math
import os
import random
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
stub = types.ModuleType('micropython')
stub.viper = stub.native = lambda f: f
sys.modules['micropython'] = stub
builtins.ptr8 = builtins.ptr16 = builtins.ptr32 = lambda x: x
sys.path.insert(0, os.path.join(HERE, '..', 'pico'))
sys.dont_write_bytecode = True

import numlm                                   # noqa: E402
from numwords import TR_WORDS, english, turkish   # noqa: E402

model = numlm.NumLM(os.path.join(HERE, '..', 'pico', 'numlm.bin'))

t = time.time()
wrong = [n for n in range(256) if model.translate(turkish(n), english=True) != (english(n), str(n))]
print('8-bit model, 0-255: %d/256 right %s (%.1f s on PC)' % (256 - len(wrong), wrong[:5], time.time() - t))

rng = random.Random(7)


def heard(n, error):
    """Acoustic options for each word: the right word is first only if not confused."""
    slots, plain = [], []
    for w in turkish(n):
        others = rng.sample([x for x in TR_WORDS if x != w], 2)
        if rng.random() < error:
            ranked = [others[0], w, others[1]]       # microphone put a wrong word first
        else:
            ranked = [w, others[0], others[1]]
        probs = [0.5, 0.3, 0.2]
        slots.append([(word, math.log(p)) for word, p in zip(ranked, probs)])
        plain.append(ranked[0])
    return slots, plain


for error in (0.1, 0.2, 0.3):
    alone = lm = 0
    trials = 300
    for _ in range(trials):
        n = rng.randrange(256)
        slots, plain = heard(n, error)
        alone += plain == turkish(n)
        words, _, _ = model.choose(slots)
        lm += model.translate(words)[1] == str(n)
    print('each word confused %d%% of the time: microphone alone %d/%d right, with the language model %d/%d'
          % (error * 100, alone, trials, lm, trials))
