"""Wrapper around sacrebleu for corpus-level BLEU."""
import argparse
import pickle

import torch
import yaml
from sacrebleu import corpus_bleu

from .model import Decoder, Encoder, Seq2Seq
from .preprocess import PAD_ID, read_pairs, tokenize_en
from .translate import beam_translate, encode_src, greedy_translate


def compute_bleu(refs, hyps):
    """refs: list[str], hyps: list[str]. Returns sacrebleu BLEU object."""
    return corpus_bleu(hyps, [refs])


def load_model(ckpt_path, vocab_path, cfg, device="cpu"):
    with open(vocab_path, "rb") as f:
        v = pickle.load(f)
    src_vocab, tgt_vocab = v["src_vocab"], v["tgt_vocab"]
    enc = Encoder(
        len(src_vocab), cfg["model"]["embed_dim"], cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["enc_layers"], dropout=0.0, pad_id=PAD_ID,
    )
    dec = Decoder(
        len(tgt_vocab), cfg["model"]["embed_dim"],
        enc_dim=cfg["model"]["hidden_dim"] * 2,
        dec_dim=cfg["model"]["hidden_dim"],
        attn_dim=cfg["model"]["hidden_dim"],
        num_layers=cfg["model"]["dec_layers"], dropout=0.0, pad_id=PAD_ID,
    )
    model = Seq2Seq(enc, dec).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model, src_vocab, tgt_vocab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ckpt", default="checkpoints/model_epoch14.pt")
    parser.add_argument("--vocab", default="checkpoints/vocab.pkl")
    parser.add_argument("--beam", action="store_true", help="use beam search instead of greedy")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, src_vocab, tgt_vocab = load_model(args.ckpt, args.vocab, cfg, device=device)
    pairs = read_pairs(cfg["data"]["test_path"])
    refs, hyps = [], []
    for src, tgt in pairs:
        ids = encode_src(src, src_vocab)
        if args.beam:
            toks = beam_translate(
                model, ids, src_vocab, tgt_vocab,
                beam_size=cfg["eval"]["beam_size"],
                max_len=cfg["eval"]["max_decode_len"], device=device,
            )
        else:
            toks = greedy_translate(model, ids, src_vocab, tgt_vocab,
                                    max_len=cfg["eval"]["max_decode_len"], device=device)
        hyps.append(" ".join(toks))
        refs.append(tgt)
    score = compute_bleu(refs, hyps)
    print(score)


if __name__ == "__main__":
    main()
