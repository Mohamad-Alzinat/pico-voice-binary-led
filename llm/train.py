"""Train NumLM, a tiny Llama-style language model for spoken numbers.

Architecture as in llama2.c / TinyStories-260K: token embedding (shared with
the output layer), RMSNorm, multi-head attention with rotary position
embedding (RoPE), SwiGLU feed-forward, no biases.

Every training sequence reads like a small translation:
    <s> T iki yüz elli beş = 2 5 5 E two hundred fifty five </s>
so the model learns Turkish number grammar, writes the digits and
translates to English. Digits come first, so the Pico can stop early.

    python train.py                 # final model, all numbers 0-999
    python train.py --holdout 0.1   # keep 10% of numbers unseen, to test generalisation
"""
import argparse
import json
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from numwords import TR_WORDS, EN_ONES, EN_TENS, EN_HUNDRED, english, turkish

HERE = os.path.dirname(os.path.abspath(__file__))

SPECIAL = ['<pad>', '<s>', 'T', 'E', '=', '</s>']
VOCAB = SPECIAL + TR_WORDS + EN_ONES + EN_TENS[2:] + [EN_HUNDRED] + list('0123456789')
ID = {w: i for i, w in enumerate(VOCAB)}
DEVICE_MAX = 255          # the Pico shows 0-255 on 8 LEDs


def sequence(n, words=None):
    words = words or turkish(n)
    return ['<s>', 'T'] + words + ['='] + list(str(n)) + ['E'] + english(n) + ['</s>']


def load_tatoeba():
    """Real number phrases found in Tatoeba (made by mine_tatoeba.py) with their counts."""
    path = os.path.join(HERE, 'data', 'tatoeba_number_phrases.tsv')
    phrases = {}
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            tr, _, value, count, _ = line.rstrip('\n').split('\t')
            phrases[(tr, int(value))] = int(count)
    return phrases


def build(holdout, seed):
    rng = random.Random(seed)
    numbers = list(range(1000))
    rng.shuffle(numbers)
    test = set(numbers[:int(len(numbers) * holdout)])
    train = []
    for n in range(1000):
        if n in test:
            continue
        copies = 6 if n <= DEVICE_MAX else 2     # the device range is seen more often
        train += [sequence(n)] * copies
    # real usage from Tatoeba: each distinct phrase once, frequent phrases a few times more
    tatoeba = load_tatoeba()
    used = 0
    for (tr, value), count in tatoeba.items():
        if value in test:
            continue
        train += [sequence(value, tr.split())] * min(1 + int(math.log2(count)), 8)
        used += 1
    return train, sorted(test), used, len(tatoeba)


# --------------------------------------------------------------------- model
class Config:
    def __init__(self, dim=48, layers=2, heads=4, hidden=128, seq=20):
        self.dim, self.layers, self.heads, self.hidden, self.seq = dim, layers, heads, hidden, seq
        self.vocab = len(VOCAB)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


def rope_tables(head_dim, seq):
    freqs = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(seq).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # x: (batch, heads, time, head_dim); pairs (0,1), (2,3), ...
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.attn_norm = RMSNorm(c.dim)
        self.wq = nn.Linear(c.dim, c.dim, bias=False)
        self.wk = nn.Linear(c.dim, c.dim, bias=False)
        self.wv = nn.Linear(c.dim, c.dim, bias=False)
        self.wo = nn.Linear(c.dim, c.dim, bias=False)
        self.ffn_norm = RMSNorm(c.dim)
        self.w1 = nn.Linear(c.dim, c.hidden, bias=False)
        self.w3 = nn.Linear(c.dim, c.hidden, bias=False)
        self.w2 = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        h = self.attn_norm(x)
        q, k, v = (w(h).view(b, t, self.heads, -1).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        q, k = apply_rope(q, cos[:t], sin[:t]), apply_rope(k, cos[:t], sin[:t])
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(a.transpose(1, 2).reshape(b, t, d))
        h = self.ffn_norm(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class NumLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm = RMSNorm(c.dim)
        cos, sin = rope_tables(c.dim // c.heads, c.seq)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        for name, p in self.named_parameters():          # small start values, as in llama2.c
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * c.layers) if name.endswith(('wo.weight', 'w2.weight')) else 0.02
                nn.init.normal_(p, std=std)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        return self.norm(x) @ self.embed.weight.t()     # output layer shares the embedding


def tensors(seqs, seq_len):
    ids = torch.zeros(len(seqs), seq_len + 1, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor([ID[w] for w in s])
    return ids[:, :-1], ids[:, 1:]


@torch.no_grad()
def translate(model, words, max_new=12):
    """Greedy decoding: Turkish words -> (english words, digit string)."""
    ids = [ID[w] for w in ['<s>', 'T'] + list(words) + ['=']]
    while len(ids) < model.c.seq and max_new:
        nxt = int(model(torch.tensor([ids]))[0, -1].argmax())
        ids.append(nxt)
        max_new -= 1
        if VOCAB[nxt] == '</s>':
            break
    out = [VOCAB[i] for i in ids]
    try:
        eq, e = out.index('='), out.index('E')
        return out[e + 1:out.index('</s>')], ''.join(out[eq + 1:e])
    except ValueError:
        return None, ''


def evaluate(model, numbers):
    good = 0
    wrong = []
    for n in numbers:
        en, digits = translate(model, turkish(n))
        if digits == str(n) and en == english(n):
            good += 1
        else:
            wrong.append((n, ' '.join(en or []), digits))
    return good, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdout', type=float, default=0.0)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--hidden', type=int, default=96)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'numlm.pt'))
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    train, test, used, total = build(a.holdout, a.seed)
    c = Config(a.dim, a.layers, a.heads, a.hidden)
    model = NumLM(c)
    params = sum(p.numel() for p in model.parameters())
    print('vocabulary %d tokens, %d parameters, %d training sequences (%d Tatoeba phrases of %d), %d numbers held out'
          % (c.vocab, params, len(train), used, total, len(test)))
    x_all, y_all = tensors(train, c.seq)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    for step in range(a.steps + 1):
        lr = 3e-3 * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g['lr'] = lr
        pick = torch.randint(0, len(x_all), (128,))
        logits = model(x_all[pick])
        loss = F.cross_entropy(logits.reshape(-1, c.vocab), y_all[pick].reshape(-1), ignore_index=0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            print('step %5d  loss %.4f' % (step, loss.item()), flush=True)
    model.eval()
    good, wrong = evaluate(model, range(DEVICE_MAX + 1))
    print('device range 0-255: %d/256 exactly right' % good, wrong[:5])
    if test:
        good, wrong = evaluate(model, test)
        print('held-out numbers (never seen in training): %d/%d exactly right' % (good, len(test)), wrong[:8])
    torch.save({'state': model.state_dict(), 'config': vars(c), 'vocab': VOCAB,
                'params': params, 'holdout': test}, a.out)
    print('saved', a.out)


if __name__ == '__main__':
    main()
