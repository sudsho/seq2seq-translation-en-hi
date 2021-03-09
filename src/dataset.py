"""PyTorch Dataset for en-hi parallel pairs."""
import torch
from torch.utils.data import Dataset

from .preprocess import (
    EOS_ID,
    PAD_ID,
    SOS_ID,
    UNK_ID,
    read_pairs,
    tokenize_en,
    tokenize_hi,
)


def encode(tokens, vocab, add_sos=False, add_eos=True):
    ids = []
    if add_sos:
        ids.append(SOS_ID)
    for t in tokens:
        ids.append(vocab.get(t, UNK_ID))
    if add_eos:
        ids.append(EOS_ID)
    return ids


class ParallelDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_src_len=50, max_tgt_len=50):
        self.examples = []
        for src, tgt in pairs:
            src_toks = tokenize_en(src)[:max_src_len]
            tgt_toks = tokenize_hi(tgt)[:max_tgt_len]
            src_ids = encode(src_toks, src_vocab, add_sos=False, add_eos=True)
            tgt_ids = encode(tgt_toks, tgt_vocab, add_sos=True, add_eos=True)
            self.examples.append((src_ids, tgt_ids))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        src_ids, tgt_ids = self.examples[idx]
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def load_dataset(path, src_vocab, tgt_vocab, max_src_len=50, max_tgt_len=50):
    pairs = read_pairs(path)
    return ParallelDataset(pairs, src_vocab, tgt_vocab, max_src_len, max_tgt_len)
