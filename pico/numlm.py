# NumLM: a tiny Llama-style language model running on the Raspberry Pi Pico 2 W.
# It reads the Turkish number words the microphone heard, chooses the most
# sensible sentence among the likely ones, writes the digits and (if asked)
# translates the number to English. Weights are 8-bit (numlm.bin), maths as in llama2.c / runq.c.
import math
import struct
from array import array

import micropython


@micropython.viper
def _matvec(w, x, out, rows: int, cols: int):
    # out[r] = sum(w[r][j] * x[j]); w is int8 stored as byte + 128, x is int32
    pw = ptr8(w)
    px = ptr32(x)
    po = ptr32(out)
    sx = 0
    for j in range(cols):
        sx += px[j]
    k = 0
    for r in range(rows):
        acc = 0
        for j in range(cols):
            acc += pw[k] * px[j]
            k += 1
        po[r] = acc - 128 * sx


@micropython.viper
def _copy(dst, src, n: int):
    # copies n 32-bit values (works for float arrays, bit for bit)
    d = ptr32(dst)
    s = ptr32(src)
    for i in range(n):
        d[i] = s[i]


class Matrix:
    def __init__(self, f, rows, cols):
        self.rows, self.cols = rows, cols
        self.w = bytearray(f.read(rows * cols))
        self.scale = array('f', f.read(4 * rows))


class NumLM:
    def __init__(self, path='numlm.bin'):
        with open(path, 'rb') as f:
            if f.read(4) != b'NLM1':
                raise ValueError('not a NumLM file')
            v, d, layers, heads, hidden, seq = struct.unpack('<6H', f.read(12))
            self.vocab = []
            for _ in range(v):
                size = f.read(1)[0]
                self.vocab.append(f.read(size).decode('utf-8'))
            self.embed = Matrix(f, v, d)
            self.layers = []
            for _ in range(layers):
                layer = {'an': array('f', f.read(4 * d))}
                for name in ('wq', 'wk', 'wv', 'wo'):
                    layer[name] = Matrix(f, d, d)
                layer['fn'] = array('f', f.read(4 * d))
                layer['w1'] = Matrix(f, hidden, d)
                layer['w3'] = Matrix(f, hidden, d)
                layer['w2'] = Matrix(f, d, hidden)
                self.layers.append(layer)
            self.norm = array('f', f.read(4 * d))
        self.id = {w: i for i, w in enumerate(self.vocab)}
        self.d, self.heads, self.hidden, self.seq = d, heads, hidden, seq
        self.hd = d // heads
        half = self.hd // 2
        self.cos = array('f', bytes(4 * seq * half))
        self.sin = array('f', bytes(4 * seq * half))
        for p in range(seq):
            for i in range(half):
                a = p / (10000 ** (2 * i / self.hd))
                self.cos[p * half + i] = math.cos(a)
                self.sin[p * half + i] = math.sin(a)
        big = max(d, hidden, v)
        self.xq = array('i', bytes(4 * big))
        self.acc = array('i', bytes(4 * big))
        self.keys = [array('f', bytes(4 * seq * d)) for _ in range(layers)]
        self.values = [array('f', bytes(4 * seq * d)) for _ in range(layers)]
        self.pos = 0

    # ------------------------------------------------------------- building blocks
    @micropython.native
    def _linear(self, m, x):
        top = max(max(x), -min(x))
        s = top / 127 if top else 1.0
        inv = 1 / s
        xq = self.xq
        for j in range(m.cols):
            xq[j] = round(x[j] * inv)
        _matvec(m.w, xq, self.acc, m.rows, m.cols)
        acc, scale = self.acc, m.scale
        return [acc[r] * scale[r] * s for r in range(m.rows)]

    @micropython.native
    def _rms(self, x, w):
        total = 0.0
        for v in x:
            total += v * v
        k = 1 / math.sqrt(total / len(x) + 1e-5)
        return [x[i] * k * w[i] for i in range(len(x))]

    @micropython.native
    def _rope(self, v, pos):
        half = self.hd // 2
        base = pos * half
        for h in range(self.heads):
            o = h * self.hd
            for i in range(half):
                c, s = self.cos[base + i], self.sin[base + i]
                a, b = v[o + 2 * i], v[o + 2 * i + 1]
                v[o + 2 * i] = a * c - b * s
                v[o + 2 * i + 1] = a * s + b * c

    def reset(self):
        self.pos = 0

    @micropython.native
    def step(self, token):
        """Feed one token; returns the scores (logits) for the next token."""
        pos = self.pos
        d, hd = self.d, self.hd
        e = self.embed
        x = [(e.w[token * d + j] - 128) * e.scale[token] for j in range(d)]
        for n, L in enumerate(self.layers):
            h = self._rms(x, L['an'])
            q = self._linear(L['wq'], h)
            k = self._linear(L['wk'], h)
            v = self._linear(L['wv'], h)
            self._rope(q, pos)
            self._rope(k, pos)
            keys, values = self.keys[n], self.values[n]
            for j in range(d):
                keys[pos * d + j] = k[j]
                values[pos * d + j] = v[j]
            att = [0.0] * d
            root = 1 / math.sqrt(hd)
            for hh in range(self.heads):
                o = hh * hd
                scores = []
                for t in range(pos + 1):
                    base = t * d + o
                    total = 0.0
                    for i in range(hd):
                        total += q[o + i] * keys[base + i]
                    scores.append(total * root)
                top = max(scores)
                weights = [math.exp(s - top) for s in scores]
                total = sum(weights)
                for t in range(pos + 1):
                    w = weights[t] / total
                    base = t * d + o
                    for i in range(hd):
                        att[o + i] += w * values[base + i]
            out = self._linear(L['wo'], att)
            x = [x[j] + out[j] for j in range(d)]
            h = self._rms(x, L['fn'])
            a = self._linear(L['w1'], h)
            b = self._linear(L['w3'], h)
            g = [a[i] / (1 + math.exp(-a[i])) * b[i] for i in range(self.hidden)]
            out = self._linear(L['w2'], g)
            x = [x[j] + out[j] for j in range(d)]
        x = self._rms(x, self.norm)
        self.pos = pos + 1
        return self._linear(e, x)

    # ------------------------------------------------------------- using the model
    def _save(self):
        n = self.pos * self.d
        keep = []
        for arr in self.keys + self.values:
            part = array('f', bytes(4 * n))
            _copy(part, arr, n)
            keep.append(part)
        return self.pos, keep

    def _load(self, state):
        pos, keep = state
        for arr, part in zip(self.keys + self.values, keep):
            _copy(arr, part, len(part))
        self.pos = pos

    @staticmethod
    def _log_softmax(logits):
        top = max(logits)
        total = math.log(sum([math.exp(v - top) for v in logits])) + top
        return [v - total for v in logits]

    def hypotheses(self, slots, weight=1.0, beam=4, valid=None):
        """slots: for each heard word, a list of (word, acoustic log-prob).
        Beam search with the language model. Each beam keeps the model's memory
        (keys and values), so every new word costs one step only.
        valid: optional set of allowed word sequences (joined by spaces); only those
        are extended, so no beam is spent on impossible sequences.
        Returns the kept hypotheses, best first: [(words, score, state), ...] (may be empty).
        The score adds how likely the model finds the number complete after the last word."""
        if len(slots) + 4 > self.seq:          # <s> T words = digits must fit in the context
            raise ValueError('too many words for the model')
        self.reset()
        self.step(self.id['<s>'])
        lp = self._log_softmax(self.step(self.id['T']))
        beams = [([], 0.0, self._save(), lp)]
        for options in slots:
            grown = []
            for k, (words, score, state, lp) in enumerate(beams):
                for w, acoustic in options:
                    if valid is None or ' '.join(words + [w]) in valid:
                        grown.append((score + acoustic + weight * lp[self.id[w]], k, w))
            grown.sort(key=lambda g: -g[0])
            new = []
            for score, k, w in grown[:beam]:
                words, _, state, _ = beams[k]
                self._load(state)
                lp = self._log_softmax(self.step(self.id[w]))
                new.append((words + [w], score, self._save(), lp))
            beams = new
        end = self.id['=']                                        # is the number complete?
        done = [(b[0], b[1] + weight * b[3][end], b[2]) for b in beams]
        done.sort(key=lambda h: -h[1])
        return done

    def choose(self, slots, weight=1.0, beam=4):
        """The best hypothesis only: (words, score, state)."""
        return self.hypotheses(slots, weight, beam)[0]      # unconstrained: never empty

    def _next(self, logits):
        best = 0
        for i in range(len(logits)):
            if logits[i] > logits[best]:
                best = i
        return best

    def translate(self, words, state=None, english=False):
        """Turkish words -> (English words, digit string), greedy decoding.
        The model writes the digits first; the English only if english=True.
        state: the memory left by choose() for these words, so they are not read again."""
        if state is None:
            if len(words) + 4 > self.seq:
                return [], ''
            self.reset()
            for w in ['<s>', 'T'] + list(words):
                self.step(self.id[w])
        else:
            self._load(state)
        logits = self.step(self.id['='])
        digits, out = '', []
        while self.pos < self.seq:
            word = self.vocab[self._next(logits)]
            if word.isdigit() and len(digits) < 4 and not out:
                digits += word
            elif word == 'E' and english and not out:
                out.append(word)
            elif out and word not in ('</s>', 'E', '=') and not word.isdigit():
                out.append(word)
            else:
                break
            logits = self.step(self.id[word])
        return out[1:], digits
