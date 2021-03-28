"""FastAPI service exposing the trained model."""
import os

import torch
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..bleu import load_model
from ..translate import beam_translate, encode_src, greedy_translate

app = FastAPI(title="seq2seq-en-hi", version="0.1.0")

CONFIG_PATH = os.environ.get("CONFIG_PATH", "configs/default.yaml")
CKPT_PATH = os.environ.get("CKPT_PATH", "checkpoints/model_epoch14.pt")
VOCAB_PATH = os.environ.get("VOCAB_PATH", "checkpoints/vocab.pkl")

_state = {"model": None, "src_vocab": None, "tgt_vocab": None, "cfg": None}


def _load():
    if _state["model"] is not None:
        return
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab = load_model(CKPT_PATH, VOCAB_PATH, cfg, device=device)
    _state.update(model=model, src_vocab=src_vocab, tgt_vocab=tgt_vocab, cfg=cfg, device=device)


class TranslateRequest(BaseModel):
    text: str
    beam: bool = False


class TranslateResponse(BaseModel):
    translation: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="empty text")
    _load()
    ids = encode_src(req.text, _state["src_vocab"])
    if req.beam:
        toks = beam_translate(
            _state["model"], ids, _state["src_vocab"], _state["tgt_vocab"],
            beam_size=_state["cfg"]["eval"]["beam_size"],
            max_len=_state["cfg"]["eval"]["max_decode_len"],
            device=_state["device"],
        )
    else:
        toks = greedy_translate(
            _state["model"], ids, _state["src_vocab"], _state["tgt_vocab"],
            max_len=_state["cfg"]["eval"]["max_decode_len"],
            device=_state["device"],
        )
    return TranslateResponse(translation=" ".join(toks))
