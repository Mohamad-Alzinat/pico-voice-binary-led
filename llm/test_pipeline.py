"""PC test of the whole Pico pipeline on real recordings (speech matching + NumLM).

Copy templates.bin from the Pico (mpremote cp :templates.bin .), then:

    python test_pipeline.py templates.bin

Every recording is left out in turn and matched against all the others with the
same dynamic time warping as recognizer.py (numpy version, same integer results).
Numbers are then built from those left-out results and passed through the
language model exactly as main.py does, for both LED set-ups.
"""
import builtins
import math
import os
import random
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
stub = types.ModuleType('micropython')
stub.viper = stub.native = lambda f: f
sys.modules['micropython'] = stub
builtins.ptr8 = builtins.ptr16 = builtins.ptr32 = lambda x: x
sys.path.insert(0, os.path.join(HERE, '..', 'pico'))
sys.dont_write_bytecode = True

import recognizer as rec      # noqa: E402
import numlm                  # noqa: E402
from numwords import turkish  # noqa: E402

FLASH = rec.FLASH


def read_recordings(path):
    data = open(path, 'rb').read()
    out, i = [], 0
    while i + 2 <= len(data):
        c, n = data[i], data[i + 1]
        i += 2
        f = np.frombuffer(data[i:i + n * rec.NCEP], np.uint8).astype(np.int32).reshape(n, rec.NCEP)
        i += n * rec.NCEP
        half = (f[0:n // 2 * 2:2] + f[1:n // 2 * 2:2]) >> 1     # same as recognizer._halve
        out.append((c, half))
    return out


def dtw(a, b):
    d = np.abs(a[:, None, :] - b[None, :, :]).sum(-1)
    n, m = d.shape
    big = 0x3fffffff
    prev = np.full(m + 1, big, np.int64)
    prev[0] = 0
    for x in range(n):
        cur = np.empty(m + 1, np.int64)
        cur[0] = big
        for y in range(1, m + 1):
            cur[y] = d[x, y - 1] + min(prev[y], cur[y - 1], prev[y - 1])
        prev = cur
    return (int(prev[m]) << 4) // (n + m)


recs = read_recordings(sys.argv[1])
C = np.array([c for c, _ in recs])
N = len(recs)
print('recordings:', N, '- comparing every pair, this takes a minute...')
D = np.zeros((N, N), np.int64)
for a in range(N):
    for b in range(a):
        D[a, b] = D[b, a] = dtw(recs[a][1], recs[b][1])
typical = int(np.median(D[np.triu_indices(N, 1)]))
np.fill_diagonal(D, 1 << 40)


def options(a, allowed, best=3):
    """Like Recognizer.options, with recording a left out."""
    nearest = {}
    for b in range(N):
        c = int(C[b])
        if b != a and (allowed is None or c in allowed):
            nearest[c] = min(nearest.get(c, 1 << 40), int(D[a, b]))
    order = sorted(nearest, key=nearest.get)
    z = [-rec.TEMPERATURE * (nearest[c] - nearest[order[0]]) / typical for c in order]
    total = math.log(sum(math.exp(v) for v in z))
    return [(c, v - total) for c, v in zip(order[:best], z)]


lm = numlm.NumLM(os.path.join(HERE, '..', 'pico', 'numlm.bin'))
by_class = {}
for a in range(N):
    by_class.setdefault(int(C[a]), []).append(a)

for label, top, allowed in (('4 LEDs', 15, set(range(11)) | {FLASH}), ('8 LEDs', 255, None)):
    words = [a for a in range(N) if C[a] != FLASH and (allowed is None or C[a] in allowed)]
    right = sum(options(a, allowed)[0][0] == C[a] for a in words)
    possible = [n for n in range(top + 1) if all(rec.WORDS.index(w) in by_class for w in turkish(n))]
    rng = random.Random(3)
    alone = withlm = 0
    trials = 200
    for _ in range(trials):
        n = rng.choice(possible)
        slots = []
        for w in turkish(n):
            a = rng.choice(by_class[rec.WORDS.index(w)])
            slots.append([(rec.WORDS[c], p) for c, p in options(a, allowed) if c != FLASH])
        alone += [s[0][0] for s in slots] == turkish(n)
        chosen, _, state = lm.choose(slots)
        withlm += lm.translate(chosen, state=state)[1] == str(n)
    print('%s (0-%d): single words %d/%d right | whole numbers: microphone alone %d%%, '
          'with the language model %d%% (%d tests)'
          % (label, top, right, len(words), 100 * alone // trials, 100 * withlm // trials, trials))
