"""PyTorch Dataset for en-hi parallel pairs."""
import random

import torch
from torch.utils.data import Dataset, Sampler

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
        # leave room for EOS / SOS markers in the truncation
        for src, tgt in pairs:
            src_toks = tokenize_en(src)[: max_src_len - 1]
            tgt_toks = tokenize_hi(tgt)[: max_tgt_len - 2]
            if not src_toks or not tgt_toks:
                continue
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


def pad_collate(batch):
    """Pad batch to longest src/tgt in the batch.

    Returns (src, src_lens, tgt) where src and tgt are LongTensors.
    """
    src_seqs = [b[0] for b in batch]
    tgt_seqs = [b[1] for b in batch]
    src_lens = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    max_src = int(src_lens.max().item())
    max_tgt = max(len(t) for t in tgt_seqs)

    src_pad = torch.full((len(batch), max_src), PAD_ID, dtype=torch.long)
    tgt_pad = torch.full((len(batch), max_tgt), PAD_ID, dtype=torch.long)
    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
        src_pad[i, : len(s)] = s
        tgt_pad[i, : len(t)] = t
    return src_pad, src_lens, tgt_pad


# bucketing sampler (wip): groups examples by src length so padding wastes less
class BucketSampler(Sampler):
    def __init__(self, lengths, batch_size, shuffle=True):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        # sort by length then chunk into batches; shuffle batches
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            random.shuffle(batches)
        for b in batches:
            for i in b:
                yield i
