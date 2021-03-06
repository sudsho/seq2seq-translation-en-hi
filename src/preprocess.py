"""Tokenization and vocabulary building for en-hi translation."""
import re
from collections import Counter

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3


def tokenize_en(text):
    text = text.lower().strip()
    # split punctuation off and collapse spaces
    text = re.sub(r"([.,!?;:'\"()])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ")


def tokenize_hi(text):
    # very basic for now; will swap to indic_nlp tokenizer later
    text = text.strip()
    text = re.sub(r"([।,!?;:])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ")


def read_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            pairs.append((parts[0], parts[1]))
    return pairs


def build_vocab(token_lists, min_freq=2, max_size=None):
    counter = Counter()
    for toks in token_lists:
        counter.update(toks)
    items = [(t, c) for t, c in counter.items() if c >= min_freq]
    items.sort(key=lambda x: (-x[1], x[0]))
    if max_size is not None:
        items = items[: max(0, max_size - len(SPECIAL_TOKENS))]
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for tok, _ in items:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab
