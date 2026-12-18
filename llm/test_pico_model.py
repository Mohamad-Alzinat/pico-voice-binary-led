"""Runs the Pico's own NumLM code (pico/numlm.py) on the PC: the exported 8-bit model
must translate every number 0-255 to the right digits and English words.
Run it after export.py. The noisy-input and real-recording tests are in evaluate.py."""
import builtins
import os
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
sys.exit(1 if wrong else 0)
