# Decision logic: from the word guesses of one spoken number to a number or a rejection.
# Used by main.py on the Pico and by the PC tests (llm/evaluate.py, tests/), so the
# tests check exactly the logic that runs on the device. No hardware access here.
import math

TR_ONES = ('sıfır', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz')
TR_TENS = ('', 'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan')
TR_HUNDRED = 'yüz'

MAX_WORDS = 4          # "iki yüz elli beş" is the longest number up to 255
OPTIONS = 5            # word guesses per sound passed to NumLM (5 tested better than 3)
LM_WEIGHT = 1.0        # weight of NumLM's log-probability against the acoustic one
BEAM = 4               # hypotheses NumLM keeps while reading the words
MIN_CONF = 0.44        # smallest share of the beam's probability for the chosen number;
                       # chosen on a calibration set, see llm/evaluate.py


def turkish(n):
    """Canonical Turkish words for 0-999: 205 -> ['iki', 'yüz', 'beş']."""
    if n == 0:
        return [TR_ONES[0]]
    words = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        if hundreds > 1:
            words.append(TR_ONES[hundreds])
        words.append(TR_HUNDRED)
    tens, ones = divmod(rest, 10)
    if tens:
        words.append(TR_TENS[tens])
    if ones:
        words.append(TR_ONES[ones])
    return words


def words_for(top):
    """Words needed for numbers 0..top (4 LEDs: 11 words, 8 LEDs: all 20)."""
    need = []
    for n in range(top + 1):
        for w in turkish(n):
            if w not in need:
                need.append(w)
    return need


_valid = {}


def valid_sequences(top):
    """All numbers 0..top as word strings. Every start of a valid number is itself a
    number ("iki yüz elli" = 250), so this set also tells which beginnings may grow."""
    if top not in _valid:
        _valid.clear()                      # keep only the current LED set-up in memory
        _valid[top] = set([' '.join(turkish(n)) for n in range(top + 1)])
    return _valid[top]


def understand(lm, slots, top, english=False, min_conf=MIN_CONF):
    """slots: for each heard sound, a list of (word, acoustic log-probability).

    NumLM ranks the word sequences (beam search) and writes the digits of the best
    one. The search only extends sequences that can still form a number 0..top, so
    an invalid sequence such as "iki yüz yüz beş" is never chosen, and the digits
    NumLM writes must agree with the chosen words. The number is accepted only if it
    holds at least min_conf of the probability of all hypotheses NumLM kept.

    Returns (number or None, result dict with words, digits, conf, reason, english)."""
    result = {'words': [], 'digits': '', 'conf': 0.0, 'reason': '', 'english': []}
    if not slots:
        result['reason'] = 'nothing heard'
        return None, result
    if len(slots) > MAX_WORDS:
        result['reason'] = 'more than %d words' % MAX_WORDS
        return None, result
    hyps = lm.hypotheses(slots, weight=LM_WEIGHT, beam=BEAM, valid=valid_sequences(top))
    if not hyps:
        result['reason'] = 'not a valid Turkish number (0-%d)' % top
        return None, result
    best = hyps[0][1]
    total = sum([math.exp(h[1] - best) for h in hyps])
    for words, score, state in hyps:
        english_words, digits = lm.translate(words, state=state, english=english)
        if not digits.isdigit() or int(digits) > 999 or turkish(int(digits)) != list(words):
            continue                       # NumLM's reading disagrees with the grammar
        result['words'], result['digits'], result['english'] = words, digits, english_words
        result['conf'] = math.exp(score - best) / total
        n = int(digits)
        if result['conf'] < min_conf:
            result['reason'] = 'not sure enough (%d%%)' % int(100 * result['conf'])
            return None, result
        return n, result
    result['words'] = hyps[0][0]
    result['reason'] = 'not a valid Turkish number'
    return None, result
