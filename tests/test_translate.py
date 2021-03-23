import torch

from src.model import Decoder, Encoder, Seq2Seq
from src.preprocess import EOS_ID, SOS_ID, build_vocab, tokenize_en
from src.translate import (
    beam_translate,
    encode_src,
    greedy_translate,
    ids_to_tokens,
)


def make_tiny_model(src_v, tgt_v):
    enc = Encoder(vocab_size=len(src_v), embed_dim=8, hidden_dim=8, dropout=0.0)
    dec = Decoder(vocab_size=len(tgt_v), embed_dim=8, enc_dim=16, dec_dim=8, attn_dim=8, dropout=0.0)
    return Seq2Seq(enc, dec)


def test_ids_to_tokens_strips_specials():
    inv = {1: "<sos>", 2: "<eos>", 4: "hello", 5: "world"}
    out = ids_to_tokens([1, 4, 5, 2, 4], inv)
    assert out == ["hello", "world"]


def test_encode_src_basic():
    vocab = build_vocab([tokenize_en("hello world")], min_freq=1)
    ids = encode_src("hello", vocab)
    assert ids[-1] == EOS_ID


def test_greedy_translate_runs():
    src_v = build_vocab([["a", "b", "c"]], min_freq=1)
    tgt_v = build_vocab([["x", "y"]], min_freq=1)
    model = make_tiny_model(src_v, tgt_v)
    out = greedy_translate(model, [src_v["a"], src_v["b"], EOS_ID], src_v, tgt_v, max_len=10)
    assert isinstance(out, list)


def test_beam_translate_runs():
    src_v = build_vocab([["a", "b", "c"]], min_freq=1)
    tgt_v = build_vocab([["x", "y"]], min_freq=1)
    model = make_tiny_model(src_v, tgt_v)
    out = beam_translate(
        model, [src_v["a"], src_v["b"], EOS_ID], src_v, tgt_v, beam_size=2, max_len=10
    )
    assert isinstance(out, list)
