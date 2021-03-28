# seq2seq-translation-en-hi

English to Hindi neural machine translation with a Bahdanau-attention
encoder-decoder GRU, trained on the IIT Bombay English-Hindi parallel corpus.

## Pitch

Translate short English sentences to Hindi end to end:
tokenize, train an attention seq2seq, evaluate with sacreBLEU,
serve over a FastAPI endpoint.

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
