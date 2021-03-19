#!/usr/bin/env bash
# Download a small public en-hi parallel corpus.
#
# Primary source: IIT Bombay English-Hindi Parallel Corpus
# http://www.cfilt.iitb.ac.in/iitb_parallel/
#
# Optionally Samanantar (CC-BY): https://indicnlp.ai4bharat.org/samanantar/
#
# This script just sets up the directory and prints next steps; the actual file
# requires accepting the corpus terms on the source website.
set -e

DATA_DIR="$(dirname "$0")/iitb_en_hi"
mkdir -p "$DATA_DIR"

cat <<EOF
Place the corpus tsv files under: $DATA_DIR
Expected names:  train.tsv, dev.tsv, test.tsv
Each line: <english>\t<hindi>

For a quick smoke test, copy data/sample_corpus.tsv into the dir as train.tsv.
EOF
