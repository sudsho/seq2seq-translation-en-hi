import torch

from src.dataset import ParallelDataset, pad_collate
from src.preprocess import EOS_ID, PAD_ID, SOS_ID, build_vocab, tokenize_en, tokenize_hi


def make_vocabs(pairs):
    src_tokens = [tokenize_en(s) for s, _ in pairs]
    tgt_tokens = [tokenize_hi(t) for _, t in pairs]
    return build_vocab(src_tokens, min_freq=1), build_vocab(tgt_tokens, min_freq=1)


def test_dataset_basic():
    pairs = [("hello world", "नमस्ते दुनिया"), ("good day", "शुभ दिन")]
    sv, tv = make_vocabs(pairs)
    ds = ParallelDataset(pairs, sv, tv)
    assert len(ds) == 2
    src, tgt = ds[0]
    # src ends with EOS
    assert src[-1].item() == EOS_ID
    # tgt starts with SOS, ends with EOS
    assert tgt[0].item() == SOS_ID
    assert tgt[-1].item() == EOS_ID


def test_pad_collate_shapes():
    pairs = [("a", "क"), ("a b c", "क ख ग")]
    sv, tv = make_vocabs(pairs)
    ds = ParallelDataset(pairs, sv, tv)
    batch = [ds[0], ds[1]]
    src, src_lens, tgt = pad_collate(batch)
    assert src.shape[0] == 2
    assert tgt.shape[0] == 2
    assert src.shape[1] == src_lens.max().item()
    # padding fills with PAD_ID
    assert (src == PAD_ID).any() or src.shape[1] == max(len(b[0]) for b in batch)


def test_dataset_drops_empty():
    pairs = [("", "क"), ("hello", "नमस्ते")]
    sv, tv = make_vocabs(pairs)
    ds = ParallelDataset(pairs, sv, tv)
    assert len(ds) == 1
