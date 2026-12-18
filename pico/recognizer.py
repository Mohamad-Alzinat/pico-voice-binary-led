# Offline spoken-word recogniser for the Raspberry Pi Pico 2 W (MicroPython).
# Method: voice detection -> MFCC features -> compared with your recordings by
# dynamic time warping (DTW), which allows a word to be said faster or slower.
# It recognises single Turkish number words; numlm.py (the language model) joins them.
# Copy this file to the Pico together with main.py.
import gc
import math
import os
from array import array
import micropython

RATE = 8000            # samples per second
BLOCK = 128            # samples per block (16 ms)
MAX_BLOCKS = 94        # longest word: about 1.5 s
PREROLL = 6            # blocks kept from before the word started
END_SILENCE = 22       # quiet blocks that end a word (about 350 ms)
KEEP_TAIL = 5          # quiet blocks kept after the word
MIN_VOICED = 8         # shorter sounds (clicks, taps) are ignored
START_FACTOR = 3.0     # word starts when level > noise * START_FACTOR
MIN_LEVEL = 120        # smallest start level (read_u16 units, 16 = 1 ADC step)

NFFT = 256
HOP = 128
NMEL = 16
NCEP = 12
NEAR = 0.9             # a sound much further from every recording than usual is ignored
# the 20 words the microphone learns; class number = position in this list
WORDS = ('sıfır', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz',
         'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan', 'yüz')
FLASH = 20             # your own extra word: all LEDs flash
CLASSES = 21
MAX_REC = 300          # most recordings
DATA_BYTES = 80000     # memory for the recordings (about 270 bytes each)
QUERY = 47 * NCEP      # room for the word being recognised (half of MAX_BLOCKS steps)
TEMPERATURE = 20.0     # turns distances into probabilities for the language model
FLASH_SURE = 3         # the flash word must beat the second word by this much (0-100)


# ---------------------------------------------------------------- fast loops
@micropython.viper
def _sum(buf, n: int) -> int:
    p = ptr16(buf)
    total = 0
    for i in range(n):
        total += p[i]
    return total


@micropython.viper
def _deviation(buf, n: int, mean: int) -> int:
    p = ptr16(buf)
    total = 0
    for i in range(n):
        d = p[i] - mean
        if d < 0:
            d = 0 - d
        total += d
    return total


@micropython.viper
def _fft(re, im, cos_t, sin_t):
    # 256-point integer FFT, divides by 2 at every stage so it cannot overflow
    r = ptr32(re)
    m = ptr32(im)
    c = ptr32(cos_t)
    s = ptr32(sin_t)
    j = 0
    for i in range(1, 256):
        bit = 128
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            t = r[i]
            r[i] = r[j]
            r[j] = t
    half = 1
    step = 128
    while half < 256:
        for k in range(half):
            wr = c[k * step]
            wi = s[k * step]
            a = k
            while a < 256:
                b = a + half
                tr = (r[b] * wr - m[b] * wi) >> 14
                ti = (r[b] * wi + m[b] * wr) >> 14
                ur = r[a]
                ui = m[a]
                r[a] = (ur + tr) >> 1
                m[a] = (ui + ti) >> 1
                r[b] = (ur - tr) >> 1
                m[b] = (ui - ti) >> 1
                a += half + half
        half <<= 1
        step >>= 1


# ---------------------------------------------------------- word detection
class Segmenter:
    """Feed blocks of ADC samples; returns True when a whole word is captured."""

    def __init__(self):
        self.audio = array('i', bytes(4 * BLOCK * MAX_BLOCKS))
        self.ring = [array('H', bytes(2 * BLOCK)) for _ in range(PREROLL)]
        self.noise = 200.0
        self.dc = 32768
        self.reset()

    def reset(self):
        self.active = False
        self.blocks = 0
        self.voiced = 0
        self.quiet = 0
        self.last_voiced = 0
        self.ring_pos = 0
        self.ring_len = 0
        self.length = 0       # samples in the finished word
        self.peak = 0         # loudest swing from the middle level
        self.level = 0

    def _append(self, block):
        audio = self.audio
        pos = self.blocks * BLOCK
        dc = self.dc
        for i in range(BLOCK):
            v = block[i] - dc
            audio[pos + i] = v
            if v > self.peak:
                self.peak = v
            elif -v > self.peak:
                self.peak = -v
        self.blocks += 1

    def feed(self, block):
        mean = _sum(block, BLOCK) // BLOCK
        level = _deviation(block, BLOCK, mean) // BLOCK
        self.level = level
        start = max(self.noise * START_FACTOR, MIN_LEVEL)

        if not self.active:
            if level <= start:
                # quiet: follow the background noise and the middle voltage
                self.noise += (level - self.noise) * 0.05
                self.dc = mean
                self.ring[self.ring_pos][:] = block
                self.ring_pos = (self.ring_pos + 1) % PREROLL
                self.ring_len = min(self.ring_len + 1, PREROLL)
                return False
            self.active = True
            self.blocks = 0
            self.peak = 0
            first = (self.ring_pos - self.ring_len) % PREROLL
            for k in range(self.ring_len):
                self._append(self.ring[(first + k) % PREROLL])

        self._append(block)
        if level > max(start * 0.6, MIN_LEVEL * 0.6):
            self.voiced += 1
            self.quiet = 0
            self.last_voiced = self.blocks
        else:
            self.quiet += 1

        if self.quiet < END_SILENCE and self.blocks < MAX_BLOCKS:
            return False

        if self.blocks >= MAX_BLOCKS and self.quiet == 0:
            # never went quiet: the room got louder, so learn the new noise level
            self.noise = max(self.noise, level * 0.5)
        voiced = self.voiced
        length = min(self.blocks, self.last_voiced + KEEP_TAIL) * BLOCK
        peak = self.peak
        self.reset()
        if voiced < MIN_VOICED:
            return False
        self.length = length
        self.peak = peak
        return True


# ------------------------------------------------------------------ features
class Features:
    def __init__(self):
        n = NFFT
        self.window = array('i', [int(16384 * (0.54 - 0.46 * math.cos(2 * math.pi * i / (n - 1)))) for i in range(n)])
        self.cos_t = array('i', [int(round(16384 * math.cos(2 * math.pi * i / n))) for i in range(n // 2)])
        self.sin_t = array('i', [int(round(-16384 * math.sin(2 * math.pi * i / n))) for i in range(n // 2)])
        self.re = array('i', bytes(4 * n))
        self.im = array('i', bytes(4 * n))

        def mel(f):
            return 2595 * math.log10(1 + f / 700)

        lo, hi = mel(150), mel(3800)
        edges = []
        for i in range(NMEL + 2):
            f = 700 * (10 ** ((lo + (hi - lo) * i / (NMEL + 1)) / 2595) - 1)
            edges.append(f * NFFT / RATE)
        self.filters = []
        for k in range(NMEL):
            a, b, c = edges[k], edges[k + 1], edges[k + 2]
            weights = []
            for i in range(int(a) + 1, int(c) + 1):
                w = (i - a) / (b - a) if i <= b else (c - i) / (c - b)
                weights.append((i, int(64 * w)))
            self.filters.append(weights)

        scale = math.sqrt(2 / NMEL)
        self.dct = [array('f', [scale * math.cos(math.pi * q * (k + 0.5) / NMEL) for k in range(NMEL)])
                    for q in range(1, NCEP + 1)]
        # work space is reserved once, so a long word cannot run out of memory
        self.logs = array('f', bytes(4 * NMEL))
        self.ceps = array('f', bytes(4 * NCEP * MAX_BLOCKS))

    def extract(self, audio, length):
        """Return a bytearray of frames*12 values for the captured word."""
        frames = (length - NFFT) // HOP + 1
        if frames < 4:
            return None
        peak = 1
        previous = 0
        for i in range(length):
            v = audio[i] - ((previous * 31) >> 5)    # pre-emphasis
            previous = audio[i]
            if abs(v) > peak:
                peak = abs(v)
        gain = (16000 << 8) // peak                  # volume normalisation

        gc.collect()
        out = bytearray(frames * NCEP)
        re, im, window = self.re, self.im, self.window
        logs, ceps, dct = self.logs, self.ceps, self.dct
        for f in range(frames):
            if f & 7 == 0:
                gc.collect()
            base = f * HOP
            for i in range(NFFT):
                j = base + i
                v = audio[j] - ((audio[j - 1] * 31) >> 5 if j else 0)
                re[i] = (((v * gain) >> 8) * window[i]) >> 14
                im[i] = 0
            _fft(re, im, self.cos_t, self.sin_t)
            for k in range(NMEL):
                energy = 0
                for i, w in self.filters[k]:
                    a = re[i] >> 1
                    b = im[i] >> 1
                    energy += ((a * a + b * b) >> 2) * w
                logs[k] = math.log(energy + 50)
            for q in range(NCEP):
                row = dct[q]
                total = 0.0
                for k in range(NMEL):
                    total += row[k] * logs[k]
                ceps[f * NCEP + q] = total

        for q in range(NCEP):
            mean = 0.0
            for f in range(frames):
                mean += ceps[f * NCEP + q]
            mean /= frames
            for f in range(frames):
                v = int((ceps[f * NCEP + q] - mean) * 24) + 128
                out[f * NCEP + q] = 0 if v < 0 else 255 if v > 255 else v
        return out


# ------------------------------------------------------------------ the model
@micropython.viper
def _halve(src, frames: int, dst, at: int) -> int:
    # averages every 2 frames (12 values each): half the time steps, 4x less work later
    s = ptr8(src)
    d = ptr8(dst)
    pairs = frames >> 1
    for i in range(pairs):
        a = i * 24
        for k in range(12):
            d[at + i * 12 + k] = (s[a + k] + s[a + 12 + k]) >> 1
    return pairs


@micropython.viper
def _dtw(data, a: int, na: int, b: int, nb: int, row) -> int:
    # dynamic time warping: how different two words are, allowing one to be
    # said faster or slower than the other. Distance per frame: sum of |differences|.
    p = ptr8(data)
    r = ptr32(row)
    big = 0x3fffffff
    r[0] = 0
    for y in range(1, nb + 1):
        r[y] = big
    for x in range(na):
        diag = r[0]
        r[0] = big
        pa = a + x * 12
        for y in range(1, nb + 1):
            pb = b + (y - 1) * 12
            d = 0
            for k in range(12):
                t = p[pa + k] - p[pb + k]
                if t < 0:
                    t = 0 - t
                d += t
            up = r[y]
            m = diag
            if up < m:
                m = up
            if r[y - 1] < m:
                m = r[y - 1]
            diag = up
            r[y] = d + m
    return (r[nb] << 4) // (na + nb)


def rank(nearest, typical, best=3):
    """nearest: {word class: DTW distance to its closest recording}.
    Turns distances into log-probabilities (softmax of -TEMPERATURE * distance / typical).
    Returns ([(class, log-probability), ...] best first, sureness 0-100).
    Shared by the Pico and the PC evaluation (llm/evaluate.py)."""
    order = sorted(nearest, key=lambda c: nearest[c])
    d0 = nearest[order[0]]
    z = [-TEMPERATURE * (nearest[c] - d0) / typical for c in order]
    total = math.log(sum([math.exp(v) for v in z]))
    ranked = [(c, v - total) for c, v in zip(order[:best], z)]
    gap = (nearest[order[1]] - d0) if len(order) > 1 else typical
    sure = max(0, min(100, gap * 100 // typical))
    return ranked, sure


class Recognizer:
    """Compares a new word with every recording of yours (dynamic time warping).
    The recordings are kept in memory at half time resolution."""

    def __init__(self, path='templates.bin'):
        self.path = path
        self.templates = []          # (word number, start in self.data, time steps)
        self.data = bytearray(DATA_BYTES + QUERY)   # the end holds the word being recognised
        self.used = 0
        self.row = array('i', bytes(4 * (QUERY // NCEP + 1)))
        self.typical = 0             # typical distance between two recordings
        self.reading = memoryview(bytearray(MAX_BLOCKS * NCEP))
        self.load()

    def calibrate(self):
        """Measure the typical distance between two recordings (used to judge new sounds)."""
        t = self.templates
        if len(t) < 2:
            self.typical = 0
            return
        found = []
        step = max(1, len(t) * (len(t) - 1) // 2 // 300) | 1
        pair = 0
        for i in range(len(t)):
            for j in range(i):
                if pair % step == 0:
                    found.append(_dtw(self.data, t[i][1], t[i][2], t[j][1], t[j][2], self.row))
                pair += 1
        found.sort()
        self.typical = max(1, found[len(found) // 2])
        gc.collect()

    def options(self, features, best=3, allowed=None):
        """The most likely words for one sound (only classes in allowed, if given).
        Returns ([(class, log-probability), ...], closeness to the nearest recording, sureness 0-100)."""
        if not self.typical:
            self.calibrate()
        if not self.typical or features is None:
            return [], 0.0, 0
        q = DATA_BYTES
        nq = _halve(features, min(len(features) // NCEP, 2 * (QUERY // NCEP)), self.data, q)
        if nq < 2:
            return [], 0.0, 0
        nearest = {}
        for c, at, n in self.templates:
            if allowed is None or c in allowed:
                d = _dtw(self.data, q, nq, at, n, self.row)
                if d < nearest.get(c, 0x3fffffff):
                    nearest[c] = d
        if not nearest:
            return [], 0.0, 0
        ranked, sure = rank(nearest, self.typical, best)
        return ranked, self.typical / max(min(nearest.values()), 1), sure

    def _keep(self, number, features):
        frames = len(features) // NCEP
        if len(self.templates) >= MAX_REC or self.used + (frames // 2) * NCEP > DATA_BYTES:
            return False
        n = _halve(features, frames, self.data, self.used)
        self.templates.append((number, self.used, n))
        self.used += n * NCEP
        self.typical = 0
        return True

    def add(self, number, features):
        """Keep a new recording (in memory and in the file). Returns False if memory is full."""
        if not self._keep(number, features):
            return False
        with open(self.path, 'ab') as f:
            f.write(bytes((number, len(features) // NCEP)))
            f.write(features)
        return True

    def remove(self, number=None):
        """Delete the recordings of one number, or all of them."""
        if number is not None:
            with open(self.path, 'rb') as old, open(self.path + '.new', 'wb') as new:
                while True:
                    head = old.read(2)
                    if len(head) < 2:
                        break
                    data = old.read(head[1] * NCEP)
                    if head[0] != number:
                        new.write(head)
                        new.write(data)
            os.rename(self.path + '.new', self.path)
        else:
            open(self.path, 'wb').close()
        self._read()

    def _read(self):
        self.templates = []
        self.used = 0
        self.typical = 0
        try:
            with open(self.path, 'rb') as f:
                while True:
                    head = f.read(2)
                    if len(head) < 2:
                        break
                    data = self.reading[:head[1] * NCEP]
                    if f.readinto(data) < len(data):
                        break
                    if not self._keep(head[0], data):
                        print('recordings memory full: some recordings were not loaded')
                        break
        except OSError:
            pass

    def load(self):
        try:
            os.remove(self.path + '.model')       # left over from the older method
        except OSError:
            pass
        self._read()
        self.calibrate()
