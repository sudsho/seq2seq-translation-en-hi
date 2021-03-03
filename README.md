# seq2seq-translation-en-hi

English to Hindi neural machine translation with attention-based encoder-decoder.

## Goal

Translate short English sentences to Hindi using a Bahdanau-style attention seq2seq model
trained on a subset of the IIT Bombay English-Hindi parallel corpus.

## Approach

- Tokenize English with simple whitespace + punctuation splitting.
- Tokenize Hindi using the IndicNLP library (Devanagari aware).
- Build word-level vocabularies (or sentencepiece BPE for rare-word handling).
- Encoder: bidirectional GRU.
- Attention: additive (Bahdanau).
- Decoder: GRU with attention over encoder hidden states.
- Trained with teacher forcing, evaluated with sacreBLEU.

## Status

Work in progress.
