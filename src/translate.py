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
        # i may be a tensor scalar; coerce to int for dict lookup
        i = int(i)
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

    for _ in range(max_len):
        new_beams = []
        for tokens, score, hidden in beams:
            if tokens[-1] == EOS_ID:
                finished.append((tokens, score))
                continue
            prev = torch.tensor([tokens[-1]], dtype=torch.long, device=device)
            logits, new_hidden, _ = model.decoder.step(prev, hidden, enc_outputs, src_mask)
            log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
            topk = torch.topk(log_probs, beam_size)
            for k in range(beam_size):
                tok = int(topk.indices[k].item())
                lp = float(topk.values[k].item())
                new_beams.append((tokens + [tok], score + lp, new_hidden))
        if not new_beams:
            break
        new_beams.sort(key=lambda b: b[1], reverse=True)
        beams = new_beams[:beam_size]
        if all(b[0][-1] == EOS_ID for b in beams):
            for b in beams:
                finished.append((b[0], b[1]))
            break

    pool = finished if finished else [(b[0], b[1]) for b in beams]
    pool.sort(key=lambda b: b[1] / max(1, len(b[0])), reverse=True)
    best_tokens = pool[0][0]
    return ids_to_tokens(best_tokens, inv_tgt)
