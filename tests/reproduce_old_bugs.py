"""Runs the reported inputs through an earlier copy of numlm.py (path given as argument)
with the earlier decision rule from main.py (score/words >= -6, digits <= top, no grammar check),
and through the current pico/ code. Output is saved to results/before_after.txt."""
import builtins, importlib.util, os, sys, types
stub = types.ModuleType('micropython'); stub.viper = stub.native = lambda f: f
sys.modules['micropython'] = stub
builtins.ptr8 = builtins.ptr16 = builtins.ptr32 = lambda x: x
sys.dont_write_bytecode = True
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


old = load(sys.argv[1], 'numlm_old').NumLM(os.path.join(ROOT, 'pico', 'numlm.bin'))
sys.path.insert(0, os.path.join(ROOT, 'pico'))
import decide, numlm
new = numlm.NumLM(os.path.join(ROOT, 'pico', 'numlm.bin'))


def old_understand(words, top=255):
    try:
        chosen, score, state = old.choose([[(w, 0.0)] for w in words])
        digits = old.translate(chosen, state=state)[1]
    except Exception as e:
        return 'crash: %r' % e
    if score / len(chosen) < -6.0 or not digits.isdigit() or int(digits) > top:
        return 'rejected'
    return 'shows %s' % digits


lines = []
for text in ('iki yüz yüz beş', 'on iki üç', 'yüz yüz', 'on on', ' '.join(['bir'] * 30), 'iki yüz elli beş'):
    n, r = decide.understand(new, [[(w, 0.0)] for w in text.split()], 255)
    label = text if len(text) < 30 else 'bir x 30'
    lines.append('%-18s before: %-34s after: %s' % (label, old_understand(text.split()),
                                                    'shows %d' % n if n is not None else 'rejected (%s)' % r['reason']))
open(os.path.join(ROOT, 'results', 'before_after.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
