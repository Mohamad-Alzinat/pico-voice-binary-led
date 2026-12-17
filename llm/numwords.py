"""Number words in Turkish and English, 0-999.

Used only to build training data and to check results. The program on the
Pico does not use these rules: the language model learned them.
"""

TR_ONES = ['sıfır', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz']
TR_TENS = ['', 'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan']
TR_HUNDRED = 'yüz'

EN_ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
           'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
           'seventeen', 'eighteen', 'nineteen']
EN_TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']
EN_HUNDRED = 'hundred'

# the 20 Turkish words the microphone has to learn
TR_WORDS = TR_ONES + TR_TENS[1:] + [TR_HUNDRED]


def turkish(n):
    """255 -> ['iki', 'yüz', 'elli', 'beş']"""
    if n == 0:
        return ['sıfır']
    words = []
    h, rest = divmod(n, 100)
    if h:
        words += ([TR_ONES[h]] if h > 1 else []) + [TR_HUNDRED]   # 100 is 'yüz', not 'bir yüz'
    t, o = divmod(rest, 10)
    if t:
        words.append(TR_TENS[t])
    if o:
        words.append(TR_ONES[o])
    return words


def english(n):
    """255 -> ['two', 'hundred', 'fifty', 'five']"""
    if n == 0:
        return ['zero']
    words = []
    h, rest = divmod(n, 100)
    if h:
        words += [EN_ONES[h], EN_HUNDRED]
    if rest >= 20:
        t, o = divmod(rest, 10)
        words.append(EN_TENS[t])
        if o:
            words.append(EN_ONES[o])
    elif rest:
        words.append(EN_ONES[rest])
    return words


def digits(n):
    return list(str(n))


def parse_turkish(words):
    """Strict reverse of turkish(): returns the value, or None if not well formed."""
    for n in range(1000):
        if turkish(n) == list(words):
            return n
    return None


_TR_TABLE = {tuple(turkish(n)): n for n in range(1000)}
_EN_TABLE = {tuple(english(n)): n for n in range(1000)}


def parse_tr(words):
    return _TR_TABLE.get(tuple(words))


def parse_en(words):
    return _EN_TABLE.get(tuple(words))


def tr_lower(text):
    return text.replace('I', 'ı').replace('İ', 'i').lower()
