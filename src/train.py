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


if __name__ == "__main__":
    main()
