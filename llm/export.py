"""Write the trained model as 8-bit numbers for the Pico: ../pico/numlm.bin

Each weight matrix is stored row by row as int8 (shifted by +128 into a byte)
with one float32 scale per row, like llama2.c's runq.c. Norm weights stay
float32.
"""
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def matrix(f, w):
    w = w.float()
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int16) + 128
    f.write(bytes(q.to(torch.uint8).flatten().tolist()))
    f.write(struct.pack('<%df' % len(scale), *scale.tolist()))
    return (w - (q - 128).float() * scale[:, None]).abs().max().item()


def vector(f, v):
    f.write(struct.pack('<%df' % v.numel(), *v.float().tolist()))


def main(src=os.path.join(HERE, 'numlm.pt'), dst=os.path.join(HERE, '..', 'pico', 'numlm.bin')):
    ck = torch.load(src)
    c, s, vocab = ck['config'], ck['state'], ck['vocab']
    worst = 0.0
    with open(dst, 'wb') as f:
        f.write(b'NLM1')
        f.write(struct.pack('<6H', c['vocab'], c['dim'], c['layers'], c['heads'], c['hidden'], c['seq']))
        for word in vocab:
            data = word.encode('utf-8')
            f.write(bytes((len(data),)) + data)
        worst = max(worst, matrix(f, s['embed.weight']))
        for i in range(c['layers']):
            p = 'blocks.%d.' % i
            vector(f, s[p + 'attn_norm.weight'])
            for name in ('wq', 'wk', 'wv', 'wo'):
                worst = max(worst, matrix(f, s[p + name + '.weight']))
            vector(f, s[p + 'ffn_norm.weight'])
            for name in ('w1', 'w3', 'w2'):
                worst = max(worst, matrix(f, s[p + name + '.weight']))
        vector(f, s['norm.weight'])
    print('wrote %s: %d bytes, %d parameters, largest rounding error %.5f'
          % (os.path.normpath(dst), os.path.getsize(dst), ck['params'], worst))


if __name__ == '__main__':
    main(*sys.argv[1:])
