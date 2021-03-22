"""Tokenization and vocabulary building for en-hi translation."""
import re
from collections import Counter

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3


def tokenize_en(text):
    text = text.lower().strip()
    if not text:
        return []
    # split punctuation off and collapse spaces
    text = re.sub(r"([.,!?;:'\"()])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return [t for t in text.split(" ") if t]


try:
    from indicnlp.tokenize import indic_tokenize  # type: ignore
    _HAS_INDIC = True
except Exception:  # pragma: no cover - optional dep
    _HAS_INDIC = False


def tokenize_hi(text):
    text = text.strip()
    if _HAS_INDIC:
        return list(indic_tokenize.trivial_tokenize(text, lang="hi"))
    # fallback: punctuation-aware whitespace split
    text = re.sub(r"([।,!?;:])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ")


def read_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            pairs.append((parts[0], parts[1]))
    return pairs


def build_vocab(token_lists, min_freq=2, max_size=None):
    counter = Counter()
    for toks in token_lists:
        counter.update(toks)
    items = [(t, c) for t, c in counter.items() if c >= min_freq]
    items.sort(key=lambda x: (-x[1], x[0]))
    if max_size is not None:
        items = items[: max(0, max_size - len(SPECIAL_TOKENS))]
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for tok, _ in items:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def train_sentencepiece(text_path, model_prefix, vocab_size=8000):
    """Optional: train a sentencepiece BPE model on raw text.

    Useful when target side has many rare morphological forms.
    """
    import sentencepiece as spm
    spm.SentencePieceTrainer.train(
        input=text_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type="bpe",
        pad_id=PAD_ID,
        bos_id=SOS_ID,
        eos_id=EOS_ID,
        unk_id=UNK_ID,
    )
