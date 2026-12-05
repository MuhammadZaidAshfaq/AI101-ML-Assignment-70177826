import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = ["<pad>", "<unk>", "<start>", "<end>"]


class Vocab:
    def __init__(self, counter, max_size=None, min_freq=1):
        items = [(w, c) for w, c in counter.items() if c >= min_freq]
        items.sort(key=lambda x: (-x[1], x[0]))
        if max_size:
            items = items[: max_size - len(SPECIALS)]
        self.itos = SPECIALS + [w for w, _ in items]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, toks, add_bos_eos=True):
        ids = [self.stoi.get(t, UNK) for t in toks]
        return [BOS] + ids + [EOS] if add_bos_eos else ids

    def decode(self, ids):
        return [self.itos[i] for i in ids if i not in (PAD, BOS, EOS)]

    def oov_rate(self, docs):
        tot = oov = 0
        for d in docs:
            for t in d:
                tot += 1
                oov += t not in self.stoi
        return oov / max(tot, 1)


class Encoder(nn.Module):
    def __init__(self, vocab, emb, hid, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.rnn = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * hid, hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, src, lens):
        x = self.drop(self.emb(src))
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        h = torch.tanh(self.fc(torch.cat([h[0], h[1]], dim=1)))
        return out, h


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, hid):
        super().__init__()
        self.W = nn.Linear(enc_dim, hid, bias=False)
        self.U = nn.Linear(hid, hid)
        self.v = nn.Linear(hid, 1, bias=False)

    def forward(self, h, enc, mask):
        score = self.v(torch.tanh(self.W(enc) + self.U(h).unsqueeze(1))).squeeze(-1)
        score = score.masked_fill(~mask, -1e9)
        return F.softmax(score, dim=-1)


class Decoder(nn.Module):
    def __init__(self, vocab, emb, hid, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.att = BahdanauAttention(2 * hid, hid)
        self.rnn = nn.GRUCell(emb + 2 * hid, hid)
        self.out = nn.Linear(hid + 2 * hid + emb, vocab)
        self.drop = nn.Dropout(dropout)

    def step(self, tok, h, enc, mask):
        e = self.drop(self.emb(tok))
        a = self.att(h, enc, mask)
        ctx = torch.bmm(a.unsqueeze(1), enc).squeeze(1)
        h = self.rnn(torch.cat([e, ctx], dim=1), h)
        logits = self.out(torch.cat([h, ctx, e], dim=1))
        return logits, h, a


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb=256, hid=512, dropout=0.3):
        super().__init__()
        self.enc = Encoder(src_vocab, emb, hid, dropout)
        self.dec = Decoder(tgt_vocab, emb, hid, dropout)

    def forward(self, src, lens, tgt, tf_ratio=1.0):
        enc, h = self.enc(src, lens)
        mask = src != PAD
        tok = tgt[:, 0]
        outs = []
        for t in range(1, tgt.size(1)):
            logits, h, _ = self.dec.step(tok, h, enc, mask)
            outs.append(logits)
            tok = tgt[:, t] if random.random() < tf_ratio else logits.argmax(-1)
        return torch.stack(outs, dim=1)

    @torch.no_grad()
    def greedy(self, src, lens, max_len=40, return_att=False):
        self.eval()
        enc, h = self.enc(src, lens)
        mask = src != PAD
        tok = torch.full((src.size(0),), BOS, dtype=torch.long, device=src.device)
        res, atts = [], []
        for _ in range(max_len):
            logits, h, a = self.dec.step(tok, h, enc, mask)
            tok = logits.argmax(-1)
            res.append(tok)
            atts.append(a)
        res = torch.stack(res, dim=1).tolist()
        out = [r[: r.index(EOS)] if EOS in r else r for r in res]
        return (out, torch.stack(atts, dim=1)) if return_att else out

    @torch.no_grad()
    def beam(self, src, lens, k=4, max_len=40, alpha=0.7, no_repeat=0):
        self.eval()
        enc, h = self.enc(src, lens)
        mask = src != PAD
        beams, done = [(0.0, [BOS], h)], []
        for _ in range(max_len):
            cand = []
            for score, seq, hh in beams:
                if seq[-1] == EOS:
                    done.append((score, seq))
                    continue
                tok = torch.tensor([seq[-1]], device=src.device)
                logits, nh, _ = self.dec.step(tok, hh, enc, mask)
                lp = F.log_softmax(logits, dim=-1)[0]
                if no_repeat and len(seq) >= no_repeat:
                    seen = {tuple(seq[i : i + no_repeat]) for i in range(len(seq) - no_repeat + 1)}
                    prefix = tuple(seq[-(no_repeat - 1) :])
                    for g in seen:
                        if g[:-1] == prefix:
                            lp[g[-1]] = -1e9
                top = lp.topk(k)
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((score + v, seq + [i], nh))
            if not cand:
                break
            cand.sort(key=lambda x: x[0] / (len(x[1]) ** alpha), reverse=True)
            beams = cand[:k]
        done.extend((s, q) for s, q, _ in beams)
        best = max(done, key=lambda x: x[0] / (len(x[1]) ** alpha))[1][1:]
        return best[: best.index(EOS)] if EOS in best else best


def pad_batch(seqs, device=None):
    n = max(len(s) for s in seqs)
    t = torch.tensor([s + [PAD] * (n - len(s)) for s in seqs], dtype=torch.long)
    return t.to(device) if device else t


def make_batches(src, bs, shuffle=True):
    idx = list(range(len(src)))
    if shuffle:
        random.shuffle(idx)
    out = []
    for i in range(0, len(idx), bs * 50):
        c = sorted(idx[i : i + bs * 50], key=lambda j: len(src[j]))
        out += [c[j : j + bs] for j in range(0, len(c), bs)]
    if shuffle:
        random.shuffle(out)
    return out


def run_epoch(model, src, tgt, bs, device, opt=None, tf_ratio=1.0, clip=1.0):
    train = opt is not None
    model.train(train)
    total = n = 0
    for b in make_batches(src, bs, shuffle=train):
        s = pad_batch([src[i] for i in b], device)
        t = pad_batch([tgt[i] for i in b], device)
        lens = (s != PAD).sum(1)
        with torch.set_grad_enabled(train):
            out = model(s, lens, t, tf_ratio if train else 1.0)
            loss = F.cross_entropy(out.reshape(-1, out.size(-1)), t[:, 1:].reshape(-1), ignore_index=PAD)
        if train:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        total += loss.item() * len(b)
        n += len(b)
    return total / n


def fit(model, tr, va, device, epochs=20, bs=64, lr=1e-3, patience=3, ckpt="best.pt", tf_ratio=1.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"train": [], "val": []}
    best, bad, t0 = math.inf, 0, time.time()
    for ep in range(1, epochs + 1):
        trl = run_epoch(model, tr[0], tr[1], bs, device, opt, tf_ratio)
        val = run_epoch(model, va[0], va[1], bs, device)
        hist["train"].append(trl)
        hist["val"].append(val)
        print(f"epoch {ep:02d}  train {trl:.4f}  val {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, bad = val, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break
    model.load_state_dict(torch.load(ckpt, map_location=device))
    hist["minutes"] = (time.time() - t0) / 60
    hist["epochs_run"] = len(hist["train"])
    hist["best_val"] = best
    return hist


def loss_curve(hist, path="figures/loss.png", title="Training curve"):
    import matplotlib.pyplot as plt
    from pathlib import Path
    Path("figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ep = range(1, len(hist["train"]) + 1)
    ax.plot(ep, hist["train"], "k-o", ms=3, label="train")
    ax.plot(ep, hist["val"], "k--s", ms=3, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=7)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig
