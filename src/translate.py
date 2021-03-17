"""Inference: greedy and beam search decoding."""
import torch

from .preprocess import EOS_ID, PAD_ID, SOS_ID, UNK_ID, tokenize_en


def ids_to_tokens(ids, inv_vocab):
    out = []
    for i in ids:
        if i == EOS_ID:
            break
        if i in (SOS_ID, PAD_ID):
            continue
        out.append(inv_vocab.get(i, "<unk>"))
    return out


@torch.no_grad()
def greedy_translate(model, src_ids, src_vocab, tgt_vocab, max_len=60, device="cpu"):
    model.eval()
    inv_tgt = {v: k for k, v in tgt_vocab.items()}
    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    src_lens = torch.tensor([len(src_ids)], dtype=torch.long)
    enc_outputs, dec_h = model.encoder(src, src_lens)
    dec_hidden = dec_h.unsqueeze(0)
    src_mask = model.make_src_mask(src)

    prev = torch.tensor([SOS_ID], dtype=torch.long, device=device)
    out_ids = []
    for _ in range(max_len):
        logits, dec_hidden, _ = model.decoder.step(prev, dec_hidden, enc_outputs, src_mask)
        nxt = logits.argmax(-1)
        out_ids.append(nxt.item())
        if nxt.item() == EOS_ID:
            break
        prev = nxt
    return ids_to_tokens(out_ids, inv_tgt)


def encode_src(text, src_vocab):
    toks = tokenize_en(text)
    ids = [src_vocab.get(t, UNK_ID) for t in toks] + [EOS_ID]
    return ids


# beam search (wip)
@torch.no_grad()
def beam_translate(model, src_ids, src_vocab, tgt_vocab, beam_size=4, max_len=60, device="cpu"):
    model.eval()
    inv_tgt = {v: k for k, v in tgt_vocab.items()}
    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    src_lens = torch.tensor([len(src_ids)], dtype=torch.long)
    enc_outputs, dec_h = model.encoder(src, src_lens)
    src_mask = model.make_src_mask(src)

    # each beam is (tokens, score, hidden)
    initial = ([SOS_ID], 0.0, dec_h.unsqueeze(0))
    beams = [initial]
    finished = []
    # TODO: extend, prune, return best
