"""Tiny-CPU offline smoke for the en-hi seq2seq model.

No download, no GPU, no real corpus. Builds a tiny SYNTHETIC parallel toy
task over a small vocab (a deterministic src -> tgt transform: reverse the
source sequence and map each source token to its paired target token), then
exercises the REAL model code from src/:

  1. train a tiny Encoder/BahdanauAttention/Decoder/Seq2Seq for a few hundred
     steps and assert the training loss decreases,
  2. greedy-decode a held-out example with the repo's greedy_translate,
  3. assert the attention weights and decoder hidden-state shapes.

Reordering (reverse) is used on purpose so attention has to actually align to
different source positions, not just copy position-for-position.

The real IIT Bombay en-hi headline (sacreBLEU in the mid-teens) needs a GPU and
the downloaded parallel corpus. This smoke only proves the code path runs on CPU.

Run:  python scripts/smoke.py   (or: make smoke)
"""
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

# make "src" importable when run as a plain script (python scripts/smoke.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import pad_collate
from src.model import Decoder, Encoder, Seq2Seq
from src.preprocess import EOS_ID, PAD_ID, SOS_ID, SPECIAL_TOKENS
from src.translate import greedy_translate


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_synthetic_task(n_src_symbols=8):
    """Tiny paired vocabs. src symbols s0..sN, tgt symbols t0..tN.

    Returns (src_vocab, tgt_vocab, pair_map) where pair_map[src_id] = tgt_id.
    """
    src_vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    tgt_vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    pair_map = {}
    for k in range(n_src_symbols):
        s = f"s{k}"
        t = f"t{k}"
        src_vocab[s] = len(src_vocab)
        tgt_vocab[t] = len(tgt_vocab)
        pair_map[src_vocab[s]] = tgt_vocab[t]
    return src_vocab, tgt_vocab, pair_map


def make_examples(src_vocab, pair_map, n=96, min_len=3, max_len=5):
    """Each example: src ids (+EOS), tgt = REVERSED mapped src (SOS + ... + EOS)."""
    symbol_ids = list(pair_map.keys())
    examples = []
    for _ in range(n):
        L = random.randint(min_len, max_len)
        src_syms = [random.choice(symbol_ids) for _ in range(L)]
        tgt_syms = [pair_map[s] for s in reversed(src_syms)]
        src_ids = src_syms + [EOS_ID]
        tgt_ids = [SOS_ID] + tgt_syms + [EOS_ID]
        examples.append((
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
        ))
    return examples


def main():
    set_seed(0)
    # CPU only: real training needs a GPU + the downloaded corpus; this is a smoke.
    device = torch.device("cpu")
    print(f"[smoke] device={device} torch={torch.__version__}")

    src_vocab, tgt_vocab, pair_map = build_synthetic_task(n_src_symbols=8)
    train_ex = make_examples(src_vocab, pair_map, n=96)
    print(f"[smoke] synthetic task: reverse+map | src_vocab={len(src_vocab)} "
          f"tgt_vocab={len(tgt_vocab)} train_examples={len(train_ex)}")

    hidden = 32
    enc = Encoder(len(src_vocab), embed_dim=32, hidden_dim=hidden, dropout=0.0, pad_id=PAD_ID)
    dec = Decoder(
        len(tgt_vocab), embed_dim=32,
        enc_dim=hidden * 2, dec_dim=hidden, attn_dim=hidden,
        dropout=0.0, pad_id=PAD_ID,
    )
    model = Seq2Seq(enc, dec).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[smoke] tiny model params={n_params}")

    optim = torch.optim.Adam(model.parameters(), lr=1e-2)
    crit = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    batch_size = 32
    steps = 200
    first_loss = None
    last_loss = None
    model.train()
    for step in range(steps):
        batch = random.sample(train_ex, batch_size)
        src, src_lens, tgt = pad_collate(batch)
        src, tgt = src.to(device), tgt.to(device)
        optim.zero_grad()
        logits = model(src, src_lens, tgt, teacher_forcing_ratio=0.5)
        B, T, V = logits.shape
        loss = crit(logits[:, 1:].reshape(-1, V), tgt[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        if step == 0:
            first_loss = loss.item()
        last_loss = loss.item()
        if step % 40 == 0 or step == steps - 1:
            print(f"[smoke] step {step:3d}  loss {loss.item():.4f}")

    print(f"[smoke] loss: first={first_loss:.4f} last={last_loss:.4f}")
    assert last_loss < first_loss, f"loss did not decrease ({first_loss} -> {last_loss})"

    # greedy-decode a held-out example (freshly sampled, not in train set)
    set_seed(123)
    held = make_examples(src_vocab, pair_map, n=1, min_len=4, max_len=4)[0]
    held_src = held[0].tolist()
    expected = [pair_map[s] for s in reversed(held_src[:-1])]  # drop EOS, reverse, map
    inv_src = {v: k for k, v in src_vocab.items()}
    inv_tgt = {v: k for k, v in tgt_vocab.items()}
    pred_tokens = greedy_translate(model, held_src, src_vocab, tgt_vocab, max_len=12, device="cpu")
    print(f"[smoke] held src      : {[inv_src[i] for i in held_src[:-1]]}")
    print(f"[smoke] expected tgt  : {[inv_tgt[i] for i in expected]}")
    print(f"[smoke] predicted tgt : {pred_tokens}")
    correct = pred_tokens == [inv_tgt[i] for i in expected]
    print(f"[smoke] held-out exact match: {correct}")

    # assert attention + hidden-state shapes from one real decoder.step
    model.eval()
    with torch.no_grad():
        src, src_lens, tgt = pad_collate(train_ex[:4])
        enc_outputs, dec_h = model.encoder(src, src_lens)
        dec_hidden = dec_h.unsqueeze(0)  # (num_layers=1, B, dec_dim)
        src_mask = model.make_src_mask(src)
        prev = tgt[:, 0]
        logits, new_hidden, attn_w = model.decoder.step(prev, dec_hidden, enc_outputs, src_mask)
    B, S = src.shape
    assert enc_outputs.shape == (B, S, hidden * 2), enc_outputs.shape
    assert dec_h.shape == (B, hidden), dec_h.shape
    assert attn_w.shape == (B, S), attn_w.shape
    assert new_hidden.shape == (1, B, hidden), new_hidden.shape
    assert logits.shape == (B, len(tgt_vocab)), logits.shape
    # attention rows are a valid distribution over source positions
    assert torch.allclose(attn_w.sum(dim=1), torch.ones(B), atol=1e-5)
    print(f"[smoke] shapes OK  enc_outputs={tuple(enc_outputs.shape)} "
          f"dec_h={tuple(dec_h.shape)} attn={tuple(attn_w.shape)} "
          f"hidden={tuple(new_hidden.shape)}")

    print("[smoke] PASS")


if __name__ == "__main__":
    main()
