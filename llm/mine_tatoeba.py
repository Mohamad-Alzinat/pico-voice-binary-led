"""Find real number phrases in the Tatoeba English-Turkish corpus (OPUS).

A Turkish phrase is kept only when the English translation of the same
sentence contains the same number (as digits or words), so the pair is
checked by a human translation, not by our own rules.

Output:
  data/tatoeba_numbers.tsv         every match (turkish, english, value, sentence); large, not in git
  data/tatoeba_number_phrases.tsv  each different phrase once with its count; used by train.py
"""
import collections
import os
import re

from numwords import EN_ONES, EN_TENS, EN_HUNDRED, TR_WORDS, english, parse_en, parse_tr, tr_lower

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
TR_SET = set(TR_WORDS)
EN_SET = set(EN_ONES + EN_TENS[2:] + [EN_HUNDRED, 'a'])


def runs(tokens, vocab):
    run = []
    for t in tokens + ['.']:
        if t in vocab:
            run.append(t)
        else:
            if run:
                yield run
            run = []


def tr_values(sentence):
    tokens = re.findall(r"[a-zçğıöşü]+|\d+", tr_lower(sentence))
    found = []
    for run in runs(tokens, TR_SET):
        # the longest well-formed number inside the run
        for size in range(len(run), 0, -1):
            done = False
            for start in range(len(run) - size + 1):
                value = parse_tr(run[start:start + size])
                if value is not None:
                    found.append((run[start:start + size], value))
                    done = True
                    break
            if done:
                break
    return found


def en_values(sentence):
    text = sentence.lower().replace('-', ' ')
    values = {int(d) for d in re.findall(r'\b\d{1,3}\b', text)}
    tokens = re.findall(r'[a-z]+', text)
    for run in runs(tokens, EN_SET):
        run = ['one' if w == 'a' else w for w in run]
        for size in range(len(run), 0, -1):
            for start in range(len(run) - size + 1):
                value = parse_en(run[start:start + size])
                if value is not None:
                    values.add(value)
    return values


def main():
    en_path = os.path.join(DATA, 'Tatoeba.en-tr.en')
    tr_path = os.path.join(DATA, 'Tatoeba.en-tr.tr')
    kept, seen = [], set()
    pairs = 0
    with open(en_path, encoding='utf-8') as fe, open(tr_path, encoding='utf-8') as ft:
        for en, tr in zip(fe, ft):
            pairs += 1
            candidates = tr_values(tr)
            if not candidates:
                continue
            numbers_en = en_values(en)
            for words, value in candidates:
                if value in numbers_en:
                    key = (' '.join(words), tr.strip())
                    if key not in seen:
                        seen.add(key)
                        kept.append((' '.join(words), ' '.join(english(value)), value, tr.strip()))
    with open(os.path.join(DATA, 'tatoeba_numbers.tsv'), 'w', encoding='utf-8') as f:
        for row in kept:
            f.write('%s\t%s\t%d\t%s\n' % row)
    phrases = collections.Counter((w, e, v) for w, e, v, _ in kept)
    example = {}
    for w, e, v, sentence in kept:
        example.setdefault((w, e, v), sentence)
    with open(os.path.join(DATA, 'tatoeba_number_phrases.tsv'), 'w', encoding='utf-8') as f:
        f.write('turkish\tenglish\tvalue\tcount\texample\n')
        for key, count in sorted(phrases.items(), key=lambda kv: (kv[0][2], kv[0][0])):
            f.write('%s\t%s\t%d\t%d\t%s\n' % (key + (count, example[key])))
    counts = collections.Counter(v for _, _, v, _ in kept)
    print('sentence pairs read:', pairs)
    print('number phrases confirmed by the English side:', len(kept))
    print('different values:', len(counts), '| multi-word phrases:',
          sum(1 for w, _, _, _ in kept if ' ' in w))
    print('most common:', counts.most_common(12))


if __name__ == '__main__':
    main()
