"""Training script for the en-hi seq2seq model."""
import argparse
import os
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .dataset import load_dataset, pad_collate
from .model import Decoder, Encoder, Seq2Seq
from .preprocess import (
    PAD_ID,
    build_vocab,
    read_pairs,
    tokenize_en,
    tokenize_hi,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_vocabs(train_path, min_freq):
    pairs = read_pairs(train_path)
    src_tokens = [tokenize_en(s) for s, _ in pairs]
    tgt_tokens = [tokenize_hi(t) for _, t in pairs]
    src_vocab = build_vocab(src_tokens, min_freq=min_freq)
    tgt_vocab = build_vocab(tgt_tokens, min_freq=min_freq)
    return src_vocab, tgt_vocab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    src_vocab, tgt_vocab = build_vocabs(cfg["data"]["train_path"], cfg["data"]["min_freq"])
    print("src vocab", len(src_vocab), "tgt vocab", len(tgt_vocab))

    train_ds = load_dataset(
        cfg["data"]["train_path"], src_vocab, tgt_vocab,
        cfg["data"]["max_src_len"], cfg["data"]["max_tgt_len"]
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=pad_collate
    )

    enc = Encoder(
        len(src_vocab), cfg["model"]["embed_dim"], cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["enc_layers"], dropout=cfg["model"]["dropout"], pad_id=PAD_ID,
    )
    dec = Decoder(
        len(tgt_vocab), cfg["model"]["embed_dim"],
        enc_dim=cfg["model"]["hidden_dim"] * 2,
        dec_dim=cfg["model"]["hidden_dim"],
        attn_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["dec_layers"], dropout=cfg["model"]["dropout"], pad_id=PAD_ID,
    )
    model = Seq2Seq(enc, dec).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    crit = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    tf_ratio = cfg["train"]["teacher_forcing_ratio"]
    os.makedirs("checkpoints", exist_ok=True)
    with open("checkpoints/vocab.pkl", "wb") as f:
        pickle.dump({"src_vocab": src_vocab, "tgt_vocab": tgt_vocab}, f)

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total_loss = 0.0
        for src, src_lens, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optim.zero_grad()
            logits = model(src, src_lens, tgt, teacher_forcing_ratio=tf_ratio)
            # shift: predict tgt[1:] from logits[1:]
            B, T, V = logits.shape
            loss = crit(logits[:, 1:].reshape(-1, V), tgt[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip_grad"])
            optim.step()
            total_loss += loss.item()
        print(f"epoch {epoch} loss {total_loss / max(1, len(train_loader)):.4f}")
        torch.save(model.state_dict(), f"checkpoints/model_epoch{epoch}.pt")


if __name__ == "__main__":
    main()
