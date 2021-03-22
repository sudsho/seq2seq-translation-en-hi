import torch

from src.model import BahdanauAttention, Decoder, Encoder, Seq2Seq


def test_encoder_forward():
    enc = Encoder(vocab_size=20, embed_dim=8, hidden_dim=16, num_layers=1, dropout=0.0)
    src = torch.tensor([[5, 6, 7, 0], [8, 9, 0, 0]], dtype=torch.long)
    src_lens = torch.tensor([3, 2], dtype=torch.long)
    out, h = enc(src, src_lens)
    assert out.shape[0] == 2
    assert out.shape[2] == 16 * 2  # bidirectional
    assert h.shape == (2, 16)


def test_attention_forward():
    attn = BahdanauAttention(enc_dim=32, dec_dim=16, attn_dim=16)
    enc_out = torch.randn(2, 5, 32)
    dec_h = torch.randn(2, 16)
    mask = torch.tensor([[True, True, True, False, False],
                         [True, True, False, False, False]])
    ctx, w = attn(dec_h, enc_out, mask)
    assert ctx.shape == (2, 32)
    # padded positions get zero attention
    assert torch.allclose(w.sum(dim=1), torch.ones(2), atol=1e-5)
    assert (w[0, 3:] == 0).all()
    assert (w[1, 2:] == 0).all()


def test_seq2seq_forward_shapes():
    enc = Encoder(vocab_size=15, embed_dim=8, hidden_dim=16, dropout=0.0)
    dec = Decoder(vocab_size=12, embed_dim=8, enc_dim=32, dec_dim=16, attn_dim=16, dropout=0.0)
    model = Seq2Seq(enc, dec)
    src = torch.tensor([[3, 4, 5, 0], [6, 7, 0, 0]], dtype=torch.long)
    src_lens = torch.tensor([3, 2], dtype=torch.long)
    tgt = torch.tensor([[1, 4, 5, 2], [1, 6, 2, 0]], dtype=torch.long)
    out = model(src, src_lens, tgt, teacher_forcing_ratio=1.0)
    assert out.shape == (2, 4, 12)
