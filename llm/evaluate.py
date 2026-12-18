"""Evaluation of the deployed decision logic (pico/decide.py + pico/numlm.py + recognizer.rank).

Four methods get exactly the same inputs:
  acoustic   the top word of every sound; shown only if it forms a valid Turkish number
  grammar    classic constrained decoding: every valid number of the right length is scored
             by the acoustic log-probabilities alone; same kind of confidence threshold
  numlm_v1   the earlier NumLM decision (best beam, score threshold -6, no grammar check)
  numlm      the deployed decision: decide.understand() with decide.MIN_CONF

Inputs:
  sim       simulated confusions (the generator of the earlier test: the right word is
            ranked second with probability e, guesses have probabilities 0.5/0.3/0.2)
  real      your recordings, each left out in turn and matched against all the others with
            the same DTW and the same scoring as the Pico (recognizer.rank)

Thresholds are chosen on calibration inputs (other random seeds) by maximising
correct - 2 x wrong (a wrong number on the LEDs is worse than no change), then frozen.

    python evaluate.py                          # uses ../results/real_distances.npz if present
    python evaluate.py --recordings templates.bin   # recompute distances from your recordings
Writes ../results/evaluation.json and ../results/evaluation.md.
"""
import argparse
import builtins
import json
import math
import os
import random
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
stub = types.ModuleType('micropython')
stub.viper = stub.native = lambda f: f
sys.modules['micropython'] = stub
builtins.ptr8 = builtins.ptr16 = builtins.ptr32 = lambda x: x
sys.path.insert(0, os.path.join(ROOT, 'pico'))
sys.dont_write_bytecode = True

import decide                 # noqa: E402
import numlm                  # noqa: E402
import recognizer as rec      # noqa: E402

WORDS = list(rec.WORDS)
FLOOR = -12.0                 # log-probability given to a word the microphone did not suggest
lm = numlm.NumLM(os.path.join(ROOT, 'pico', 'numlm.bin'))


# ------------------------------------------------------------------ the methods
def m_acoustic(slots, top):
    words = [s[0][0] for s in slots]
    for n in range(top + 1):
        if decide.turkish(n) == words:
            return n, 1.0
    return None, 0.0


def m_grammar(slots, top):
    scored = []
    for n in range(top + 1):
        words = decide.turkish(n)
        if len(words) == len(slots):
            scored.append((sum(dict(s).get(w, FLOOR) for s, w in zip(slots, words)), n))
    scored.sort(reverse=True)
    best = scored[0][0]
    total = sum(math.exp(s - best) for s, _ in scored)
    return scored[0][1], 1.0 / total


def m_numlm_v1(slots, top):
    slots = [s[:3] for s in slots]                   # the earlier version used 3 guesses
    words, score, state = lm.choose(slots)
    digits = lm.translate(words, state=state)[1]
    guess = int(digits) if digits.isdigit() else None
    if score / len(words) < -6.0 or guess is None or guess > top:
        return guess, -1.0                       # rejected (guess kept to count lost answers)
    return guess, 1.0


def m_numlm(slots, top, min_conf=decide.MIN_CONF):
    """decide.understand as deployed; a number refused for low confidence is still
    returned with its confidence, so count() can see whether the refusal cost a right answer."""
    n, r = decide.understand(lm, slots, top, min_conf=min_conf)
    if n is None and r['digits'].isdigit() and r['conf'] < min_conf:
        return int(r['digits']), -1.0
    return n, r['conf']


# ------------------------------------------------------------------ the inputs
def sim_items(error, count, rng):
    items = []
    for _ in range(count):
        n = rng.randrange(256)
        slots = []
        for w in decide.turkish(n):
            others = rng.sample([x for x in WORDS if x != w], 2)
            ranked = [others[0], w, others[1]] if rng.random() < error else [w, others[0], others[1]]
            slots.append([(x, math.log(p)) for x, p in zip(ranked, (0.5, 0.3, 0.2))])
        items.append((n, slots))
    return items


def read_recordings(path):
    data = open(path, 'rb').read()
    out, i = [], 0
    while i + 2 <= len(data):
        c, n = data[i], data[i + 1]
        i += 2
        f = np.frombuffer(data[i:i + n * rec.NCEP], np.uint8).astype(np.int32).reshape(n, rec.NCEP)
        i += n * rec.NCEP
        out.append((c, (f[0:n // 2 * 2:2] + f[1:n // 2 * 2:2]) >> 1))   # as recognizer._halve
    return out


def dtw(a, b):
    """Same integer result as recognizer._dtw (checked on the recordings)."""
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


def real_items(D, labels, top, count, seed):
    """Numbers built from left-out recordings; options as on the Pico (recognizer.rank)."""
    allowed = set(WORDS.index(w) for w in decide.words_for(top)) | {rec.FLASH}
    by = {}
    for i, c in enumerate(labels):
        by.setdefault(int(c), []).append(i)
    typical = int(np.median(D[np.triu_indices(len(labels), 1)]))
    rng = random.Random(seed)
    items = []
    for _ in range(count):
        n = rng.randrange(top + 1)
        slots = []
        for w in decide.turkish(n):
            a = rng.choice(by[WORDS.index(w)])
            nearest = {}
            for b, c in enumerate(labels):
                c = int(c)
                if b != a and c in allowed and D[a, b] < nearest.get(c, 1 << 40):
                    nearest[c] = int(D[a, b])
            ranked, _ = rec.rank(nearest, typical, decide.OPTIONS)
            slots.append([(WORDS[c], p) for c, p in ranked if c != rec.FLASH])
        items.append((n, slots))
    return items


# ------------------------------------------------------------------ scoring
def outcomes(method, items, top):
    return [(n,) + method(slots, top) for n, slots in items]


def count(out, t=0.0):
    right = wrong = rejected = lost = 0
    for n, guess, conf in out:
        if guess is None or conf < t:
            rejected += 1
            lost += guess == n                   # rejected although the guess was right
        elif guess == n:
            right += 1
        else:
            wrong += 1
    return {'correct': right, 'wrong': wrong, 'rejected': rejected, 'rejected_but_right': lost,
            'total': len(out)}


def calibrate(out):
    """Threshold with the best correct - 2 x wrong."""
    best = (None, 0.0)
    for t in [i / 100 for i in range(0, 100, 2)]:
        c = count(out, t)
        u = c['correct'] - 2 * c['wrong']
        if best[0] is None or u > best[0]:
            best = (u, t)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recordings', help='templates.bin copied from the Pico')
    ap.add_argument('--count', type=int, default=300)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    cache = os.path.join(ROOT, 'results', 'real_distances.npz')
    if args.recordings:
        recs = read_recordings(args.recordings)
        print('computing DTW distances for %d recordings...' % len(recs))
        D = np.zeros((len(recs), len(recs)), np.int64)
        for a in range(len(recs)):
            for b in range(a):
                D[a, b] = D[b, a] = dtw(recs[a][1], recs[b][1])
        labels = np.array([c for c, _ in recs])
        np.savez_compressed(cache, distances=D, labels=labels)
    elif os.path.exists(cache):
        z = np.load(cache)
        D, labels = z['distances'], z['labels']
    else:
        D = labels = None
    started = time.time()

    sets = {}
    # test inputs: the same random sequence as the earlier test (one generator, seed 7,
    # errors 10%, 20%, 30% in turn), so the "248/300" inputs are reproduced exactly
    calib_rng, test_rng = random.Random(1000), random.Random(7)
    for e in (0.1, 0.2, 0.3):
        sets['sim%d' % int(e * 100)] = (255, sim_items(e, args.count, calib_rng),
                                        sim_items(e, args.count, test_rng))
    if D is not None:
        for top in (15, 255):
            sets['real0-%d' % top] = (top, real_items(D, labels, top, args.count, 11),
                                      real_items(D, labels, top, args.count, 3))

    # thresholds from the calibration inputs only (all calibration sets pooled)
    pooled_numlm, pooled_grammar = [], []
    for name, (top, calib, _) in sets.items():
        pooled_numlm += outcomes(lambda s, t: m_numlm(s, t, 0.0), calib, top)
        pooled_grammar += outcomes(m_grammar, calib, top)
    t_numlm, t_grammar = calibrate(pooled_numlm), calibrate(pooled_grammar)
    print('calibrated thresholds: numlm %.2f (deployed decide.MIN_CONF %.2f), grammar %.2f'
          % (t_numlm, decide.MIN_CONF, t_grammar))

    results = {'thresholds': {'numlm_calibrated': t_numlm, 'numlm_deployed': decide.MIN_CONF,
                              'grammar': t_grammar},
               'settings': {'options': decide.OPTIONS, 'beam': decide.BEAM, 'lm_weight': decide.LM_WEIGHT,
                            'count_per_set': args.count},
               'sets': {}}
    results['threshold_curve'] = {}
    for name, (top, _, test) in sets.items():
        forced = outcomes(lambda s, t: m_numlm(s, t, 0.0), test, top)
        results['threshold_curve'][name] = {str(t): count(forced, t) for t in (0.0, 0.3, 0.35, 0.4, 0.44, 0.5, 0.6)}
        row = {
            'acoustic': count(outcomes(m_acoustic, test, top)),
            'grammar': count(outcomes(m_grammar, test, top), t_grammar),
            'numlm_v1': count(outcomes(m_numlm_v1, test, top)),
            'numlm': count(outcomes(m_numlm, test, top)),                    # deployed, as is
            'numlm_forced': count(forced),
            'grammar_forced': count(outcomes(m_grammar, test, top)),
        }
        results['sets'][name] = row
        print(name, {k: '%d/%d/%d(%d)' % (v['correct'], v['wrong'], v['rejected'], v['rejected_but_right'])
                     for k, v in row.items()})
    results['seconds'] = round(time.time() - started, 1)

    with open(os.path.join(ROOT, 'results', 'evaluation.json'), 'w') as f:
        json.dump(results, f, indent=1)
    names = [('acoustic', 'Acoustic only'), ('grammar', 'Grammar decoder'),
             ('numlm_v1', 'NumLM, earlier decision'), ('numlm', 'NumLM, deployed decision')]
    lines = ['# Evaluation results', '',
             'Generated by `llm/evaluate.py`. Each cell: correct / wrong / rejected out of %d;'
             ' in brackets, rejected answers that would have been right.' % args.count, '',
             '| Test set | ' + ' | '.join(n for _, n in names) + ' |',
             '|---|' + '---|' * len(names)]
    for name, row in results['sets'].items():
        lines.append('| %s | ' % name + ' | '.join('%d / %d / %d (%d)' % (
            row[k]['correct'], row[k]['wrong'], row[k]['rejected'], row[k]['rejected_but_right'])
            for k, _ in names) + ' |')
    lines += ['', 'Without any rejection (every input gets an answer), correct out of %d:' % args.count, '',
              '| Test set | Grammar decoder | NumLM |', '|---|---|---|']
    for name, row in results['sets'].items():
        lines.append('| %s | %d | %d |' % (name, row['grammar_forced']['correct'], row['numlm_forced']['correct']))
    lines += ['', 'NumLM confidence threshold (decide.MIN_CONF) against correct / wrong / rejected:', '',
              '| Test set | ' + ' | '.join(results['threshold_curve'][name]) + ' |',
              '|---|' + '---|' * len(results['threshold_curve'][name])]
    for name, curve in results['threshold_curve'].items():
        lines.append('| %s | ' % name + ' | '.join('%d / %d / %d' % (c['correct'], c['wrong'], c['rejected'])
                                                   for c in curve.values()) + ' |')
    lines += ['', 'Thresholds (chosen on separate calibration inputs, objective correct - 2 x wrong): '
              'NumLM %.2f (deployed %.2f), grammar %.2f.' % (t_numlm, decide.MIN_CONF, t_grammar)]
    with open(os.path.join(ROOT, 'results', 'evaluation.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved results/evaluation.json and results/evaluation.md (%.0f s)' % results['seconds'])


if __name__ == '__main__':
    main()
