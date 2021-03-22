from src.preprocess import (
    EOS_ID,
    PAD_ID,
    SOS_ID,
    SPECIAL_TOKENS,
    UNK_ID,
    build_vocab,
    tokenize_en,
    tokenize_hi,
)


def test_tokenize_en_basic():
    assert tokenize_en("Hello world") == ["hello", "world"]


def test_tokenize_en_punct():
    assert tokenize_en("Hello, world!") == ["hello", ",", "world", "!"]


def test_tokenize_en_empty():
    assert tokenize_en("") == []
    assert tokenize_en("   ") == []


def test_tokenize_hi_basic():
    out = tokenize_hi("नमस्ते दुनिया")
    assert "नमस्ते" in out
    assert "दुनिया" in out


def test_build_vocab_specials():
    vocab = build_vocab([["a", "b", "a"]], min_freq=1)
    assert vocab[SPECIAL_TOKENS[0]] == PAD_ID
    assert vocab[SPECIAL_TOKENS[1]] == SOS_ID
    assert vocab[SPECIAL_TOKENS[2]] == EOS_ID
    assert vocab[SPECIAL_TOKENS[3]] == UNK_ID
    assert "a" in vocab
    assert "b" in vocab


def test_build_vocab_min_freq():
    vocab = build_vocab([["a", "a", "b"]], min_freq=2)
    assert "a" in vocab
    assert "b" not in vocab
