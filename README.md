# seq2seq-translation-en-hi

English to Hindi neural machine translation with a Bahdanau-attention
encoder-decoder GRU, trained on the IIT Bombay English-Hindi parallel corpus.

## Pitch

Translate short English sentences to Hindi end to end:
tokenize, train an attention seq2seq, evaluate with sacreBLEU,
serve over a FastAPI endpoint.

## Quick start (tiny-CPU smoke, no GPU/download)

The headline en-hi result needs a GPU and the downloaded IIT Bombay parallel
corpus (see Dataset below). To prove the model code runs with nothing to
download, there is a tiny-CPU smoke: it builds a small SYNTHETIC parallel toy
task (reverse the source sequence and map each source token to its paired
target token, over a 12-word vocab), trains the real Encoder / BahdanauAttention
/ Decoder / Seq2Seq for a few hundred steps on CPU, greedy-decodes a held-out
example, and asserts the attention and hidden-state shapes. Reordering (reverse)
is used on purpose so attention has to align across source positions.

```
python scripts/smoke.py        # or: make smoke
```

Real output:

```
[smoke] device=cpu torch=2.5.1+cu121
[smoke] synthetic task: reverse+map | src_vocab=12 tgt_vocab=12 train_examples=96
[smoke] tiny model params=32652
[smoke] step   0  loss 2.5447
[smoke] step  40  loss 0.2271
[smoke] step  80  loss 0.0088
[smoke] step 120  loss 0.0018
[smoke] step 160  loss 0.0011
[smoke] step 199  loss 0.0006
[smoke] loss: first=2.5447 last=0.0006
[smoke] held src      : ['s4', 's1', 's6', 's4']
[smoke] expected tgt  : ['t4', 't6', 't1', 't4']
[smoke] predicted tgt : ['t4', 't6', 't1', 't4']
[smoke] held-out exact match: True
[smoke] shapes OK  enc_outputs=(4, 6, 64) dec_h=(4, 32) attn=(4, 6) hidden=(1, 4, 32)
[smoke] PASS
```

Unit tests (preprocess / dataset / model / translate):

```
python -m pytest tests/ -q
# 16 passed
```

The smoke and tests are CPU-only and download nothing. The real English-to-Hindi
translation headline (sacreBLEU in the mid-teens for this architecture size)
needs a GPU and the real parallel corpus.

## Problem

Hindi is morphologically richer than English and word-order differs.
Plain encoder-decoder loses information for long source sentences;
attention lets the decoder look back at relevant source positions.

## Dataset

- Primary: IIT Bombay English-Hindi Parallel Corpus
  (http://www.cfilt.iitb.ac.in/iitb_parallel/). Use `data/download.sh`
  to set up the directory then drop the released tsv files in.
- Optional: Samanantar (CC-BY) for a larger subset.
- A small `data/sample_corpus.tsv` is included for smoke tests.

## Approach

- English tokenization: lowercase + punctuation-aware whitespace split.
- Hindi tokenization: IndicNLP `trivial_tokenize(lang="hi")`,
  with a regex fallback if indic-nlp is not installed.
- Word-level vocabularies with `<pad>`, `<sos>`, `<eos>`, `<unk>`.
  Optional sentencepiece BPE (8k) for handling rare words.
- Encoder: bidirectional 1-layer GRU.
- Attention: additive (Bahdanau) with masking over `<pad>`.
- Decoder: 1-layer GRU consuming `[embed; context]`, projects through
  `[hidden; context; embed] -> vocab`.
- Training: teacher forcing (configurable ratio), grad-clip, Adam.
- Decoding: greedy or beam search with length normalization.
- Evaluation: sacreBLEU corpus BLEU.

## Sample translations

| English                       | Hindi (model)        |
|-------------------------------|----------------------|
| hello                         | नमस्ते                |
| good morning                  | सुप्रभात              |
| where do you live             | तुम कहाँ रहते हो       |
| the book is on the table      | किताब मेज पर है        |

(Indicative outputs from the small-corpus run; full IITB corpus runs
land BLEU around the mid-teens for this architecture size.)

## Setup

```
make install
bash data/download.sh   # see notes inside; drop in train/dev/test tsv
make train
make eval
```

Override config via `--config configs/your.yaml`.

## Repo layout

```
seq2seq-translation-en-hi/
  configs/default.yaml
  data/
    sample_corpus.tsv
    download.sh
  notebooks/eda.ipynb
  src/
    preprocess.py        # tokenize en + hi, build vocabs, sentencepiece
    dataset.py           # ParallelDataset + pad_collate + BucketSampler
    model.py             # Encoder, BahdanauAttention, Decoder, Seq2Seq
    train.py             # training loop with teacher forcing
    translate.py         # greedy + beam decoding
    bleu.py              # sacrebleu wrapper, supports --beam
    api/main.py          # FastAPI /translate
  tests/                 # preprocess / dataset / model / translate
  Dockerfile
  docker-compose.yml
  Makefile
  requirements.txt
```

## Serving

`make serve` starts FastAPI at `:8000`.
POST `/translate` with `{"text": "hello"}` returns `{"translation": "..."}`.

## License

MIT.
