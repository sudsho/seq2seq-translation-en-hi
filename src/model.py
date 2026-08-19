"""Bahdanau attention seq2seq."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=1, dropout=0.0, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        # combine forward + backward into a single decoder-init hidden vector
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lens):
        emb = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.gru(packed)
        # keep the full padded width so enc_outputs lines up with the src mask
        # (pad_packed_sequence otherwise trims to the longest actual length in the batch)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            outputs, batch_first=True, total_length=src.size(1)
        )
        # hidden: (num_layers*2, B, H) -> take last layer fwd and bwd
        h_fwd = hidden[-2]
        h_bwd = hidden[-1]
        dec_h0 = torch.tanh(self.proj(torch.cat([h_fwd, h_bwd], dim=1)))
        return outputs, dec_h0


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden, enc_outputs, src_mask):
        # dec_hidden: (B, dec_dim)  enc_outputs: (B, S, enc_dim)  src_mask: (B, S) bool
        proj_enc = self.W_enc(enc_outputs)              # (B, S, attn_dim)
        proj_dec = self.W_dec(dec_hidden).unsqueeze(1)  # (B, 1, attn_dim)
        scores = self.v(torch.tanh(proj_enc + proj_dec)).squeeze(-1)  # (B, S)
        scores = scores.masked_fill(~src_mask, float("-inf"))
        weights = F.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, enc_dim, dec_dim, attn_dim,
                 num_layers=1, dropout=0.0, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = BahdanauAttention(enc_dim, dec_dim, attn_dim)
        self.gru = nn.GRU(
            embed_dim + enc_dim,
            dec_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.out = nn.Linear(dec_dim + enc_dim + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def step(self, prev_token, prev_hidden, enc_outputs, src_mask):
        emb = self.dropout(self.embedding(prev_token)).unsqueeze(1)  # (B, 1, E)
        top_h = prev_hidden[-1]  # (B, dec_dim)
        context, attn_w = self.attention(top_h, enc_outputs, src_mask)
        rnn_in = torch.cat([emb, context.unsqueeze(1)], dim=2)
        out, hidden = self.gru(rnn_in, prev_hidden)
        cat = torch.cat([out.squeeze(1), context, emb.squeeze(1)], dim=1)
        logits = self.out(cat)
        return logits, hidden, attn_w


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, pad_id=0, sos_id=1, eos_id=2):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_id = pad_id
        self.sos_id = sos_id
        self.eos_id = eos_id

    def make_src_mask(self, src):
        return src != self.pad_id

    def forward(self, src, src_lens, tgt, teacher_forcing_ratio=0.5):
        import random
        B, T = tgt.shape
        enc_outputs, dec_h = self.encoder(src, src_lens)
        # decoder hidden expects (num_layers, B, dec_dim)
        dec_hidden = dec_h.unsqueeze(0)
        src_mask = self.make_src_mask(src)
        vocab_size = self.decoder.out.out_features

        outputs = torch.zeros(B, T, vocab_size, device=src.device)
        prev_token = tgt[:, 0]  # SOS
        for t in range(1, T):
            logits, dec_hidden, _ = self.decoder.step(
                prev_token, dec_hidden, enc_outputs, src_mask
            )
            outputs[:, t] = logits
            use_tf = random.random() < teacher_forcing_ratio
            prev_token = tgt[:, t] if use_tf else logits.argmax(-1)
        return outputs
