# Offline spoken-number recogniser for the Raspberry Pi Pico 2 W (MicroPython).
# Method: voice detection -> MFCC features -> small model trained on your recordings.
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
PARTS = 10             # every word is squeezed or stretched to this many time steps
LENGTHS = 8            # how many times the word length is repeated in its vector
WIDTH = 2              # how quickly similarity falls off between two words
RIDGE = 0.1            # keeps the model from trusting single recordings too much
SURE = 15              # the best number must beat the second by this much (0-100)
NEAR = 0.1             # a sound this unlike every recording is ignored
SIZE = PARTS * NCEP + LENGTHS
WORD = 16              # the extra word that flashes the LEDs (0-15 are numbers)
CLASSES = 17
MAX_REC = 260          # most recordings the Pico has memory for
WORD_SURE = 3          # the word has fewer recordings, so it needs less sureness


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


@micropython.viper
def _distance(a_buf, b_buf, n: int) -> int:
    a = ptr16(a_buf)
    b = ptr16(b_buf)
    total = 0
    for i in range(n):
        d = a[i] - b[i]
        total += d * d
    return total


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
@micropython.native
def _dot(a, b, n):
    total = 0.0
    for k in range(n):
        total += a[k] * b[k]
    return total


def _vector(features, v=None):
    """Turn a word of any length into SIZE numbers (scaled by 8)."""
    frames = len(features) // NCEP
    if v is None:
        v = array('H', bytes(2 * SIZE))     # 2 bytes each, shifted up by 4096
    for p in range(PARTS):
        lo = p * frames // PARTS
        hi = max(lo + 1, ((p + 1) * frames + PARTS - 1) // PARTS)
        for q in range(NCEP):
            total = 0
            for f in range(lo, hi):
                total += features[f * NCEP + q] - 128
            v[p * NCEP + q] = total * 8 // (hi - lo) + 4096
    for k in range(PARTS * NCEP, SIZE):
        v[k] = frames * 16 + 4096
    return v


class Recognizer:
    """Kernel ridge classifier, trained on the Pico from your own recordings."""

    def __init__(self, path='templates.bin'):
        self.path = path
        self.cache = path + '.model'      # the trained model is saved here
        self.templates = []      # list of (number, short vector); full recordings stay in the file
        self.manual_limit = None
        self.model = None
        # all the space is reserved once, in small pieces, so memory cannot run out later
        self.low = [None] * MAX_REC
        for i in range(MAX_REC - 1, -1, -1):     # biggest first, so no gaps are wasted
            self.low[i] = array('f', bytes(4 * (i + 1)))
            gc.collect()                         # lets the next row reuse the spare space
        self.store = [None] * MAX_REC
        for i in range(MAX_REC):
            self.store[i] = array('H', bytes(2 * SIZE))
            gc.collect()
        self.reading = memoryview(bytearray(MAX_BLOCKS * NCEP))
        self.load()

    @property
    def limit(self):
        return self.manual_limit or SURE

    def calibrate(self):
        """Train the model again from all the recordings."""
        self.model = None
        gc.collect()
        count = len(self.templates)
        if not count:
            return
        vectors = [v for _, v in self.templates]
        check = array('i', [count, CLASSES])
        for i, (number, v) in enumerate(self.templates):
            check[1] = (check[1] * 31 + number * 65599 + sum(v)) & 0xffffff
        if self._restore(check, vectors):
            return
        print('Training the model, this can take a minute...')
        low = self.low                  # half of a symmetric table (Cholesky method)
        # typical distance between two words, estimated from about 800 pairs
        step = max(1, count * (count - 1) // 1600) | 1
        every = array('f', bytes(4 * (count * (count - 1) // 2 // step)))
        pair = 0
        for i in range(count):
            for j in range(i):
                if pair % step == 0 and pair // step < len(every):
                    every[pair // step] = _distance(vectors[i], vectors[j], SIZE) / 64
                pair += 1
        middle = sorted(every)[len(every) // 2] if len(every) else 1.0
        gamma = WIDTH / max(middle, 1.0)
        del every
        gc.collect()
        # solve (similarity + RIDGE) * weights = wanted answers
        for i in range(count):
            row = low[i]
            for j in range(i + 1):
                value = math.exp(-gamma * _distance(vectors[i], vectors[j], SIZE) / 64)
                if i == j:
                    row[i] = math.sqrt(value + RIDGE - _dot(row, row, i))
                else:
                    row[j] = (value - _dot(row, low[j], j)) / low[j][j]
        gc.collect()
        weights = [array('f', bytes(4 * CLASSES)) for _ in range(count)]
        col = array('f', bytes(4 * count))
        for c in range(CLASSES):
            for i in range(count):
                wanted = 1.0 if self.templates[i][0] == c else 0.0
                col[i] = (wanted - _dot(low[i], col, i)) / low[i][i]
            for i in range(count - 1, -1, -1):
                total = col[i]
                for k in range(i + 1, count):
                    total -= low[k][i] * col[k]
                col[i] = total / low[i][i]
                weights[i][c] = col[i]
            gc.collect()
        self.model = (vectors, weights, gamma)
        if self.cache:
            with open(self.cache, 'wb') as f:
                f.write(check)
                f.write(array('f', [gamma]))
                for w in weights:
                    f.write(w)
        gc.collect()

    def _restore(self, check, vectors):
        """Load the saved model if it was trained on exactly these recordings."""
        try:
            with open(self.cache, 'rb') as f:
                if f.read(8) != bytes(check):
                    return False
                gamma = array('f', f.read(4))[0]
                weights = [array('f', f.read(4 * CLASSES)) for _ in vectors]
        except (OSError, TypeError, ValueError):
            return False
        if len(weights[-1]) != CLASSES:
            return False
        self.model = (vectors, weights, gamma)
        return True

    def match(self, features):
        """Return (number or None, best number, sureness, 0)."""
        if self.model is None:
            self.calibrate()
        if self.model is None or features is None:
            return None, None, 0, 0
        vectors, weights, gamma = self.model
        x = _vector(features)
        scores = [0.0] * CLASSES
        nearest = 0.0
        for v, w in zip(vectors, weights):
            k = math.exp(-gamma * _distance(x, v, SIZE) / 64)
            nearest = max(nearest, k)
            for c in range(CLASSES):
                scores[c] += k * w[c]
        known = set([n for n, _ in self.templates])
        ranked = sorted(known, key=lambda c: -scores[c])
        number = ranked[0]
        second = scores[ranked[1]] if len(ranked) > 1 else 0.0
        sure = max(0, min(100, int((scores[number] - second) * 100)))
        needed = WORD_SURE if number == WORD else self.limit
        accepted = sure >= needed and nearest >= NEAR
        return (number if accepted else None), number, sure, 0

    def _keep(self, number, features):
        self.templates.append((number, _vector(features, self.store[len(self.templates)])))
        self.model = None

    def add(self, number, features):
        if len(self.templates) >= MAX_REC:
            print('  memory for recordings is full - not saved')
            return
        self._keep(number, features)
        with open(self.path, 'ab') as f:
            f.write(bytes((number, len(features) // NCEP)))
            f.write(features)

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
        self.model = None
        try:
            with open(self.path, 'rb') as f:
                while len(self.templates) < MAX_REC:
                    head = f.read(2)
                    if len(head) < 2:
                        break
                    data = self.reading[:head[1] * NCEP]
                    if f.readinto(data) < len(data):
                        break
                    self._keep(head[0], data)
        except OSError:
            pass

    def load(self):
        self._read()
        self.calibrate()
