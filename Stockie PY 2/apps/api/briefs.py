"""Local extractive brief. Only headline text goes into the classifier."""

import asyncio
import json
from functools import lru_cache
from threading import Lock

import numpy as np
from get_model import ROOT
from providers import cached, headlines
from pydantic import BaseModel


class Story(BaseModel):
    title: str
    publisher: str
    url: str
    date: str | None
    tone: str | None
    confidence: float | None


class Digest(BaseModel):
    status: str
    model: str | None
    items: list[Story]
    fetched: str


lock = Lock()


@lru_cache(maxsize=1)
def classifier():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    config = json.loads((ROOT / "config.json").read_text(encoding="utf8"))
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(
        str(ROOT / "model_quantized.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return model, tokenizer, config["id2label"]


def classify(titles):
    with lock:
        model, tokenizer, labels = classifier()
        batch = tokenizer.encode_batch(titles)
        args = {
            field: np.array([getattr(t, attr) for t in batch], dtype=np.int64)
            for field, attr in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        logits = model.run(None, args)[0]
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        return [
            (labels[str(p.argmax())], round(float(p.max()), 3))
            for p in weights / weights.sum(axis=1, keepdims=True)
        ]


async def digest(symbol):
    feed = await headlines("Yahoo Finance", symbol)
    items = feed["items"][:10]
    if not items:
        return Digest(
            status=feed["status"], items=[], model=None, fetched=feed["fetched"]
        )

    async def load():
        try:
            return await asyncio.to_thread(classify, [i["title"] for i in items])
        except (ImportError, OSError, RuntimeError, ValueError, KeyError):
            return None

    results = (
        await cached(("finbert", symbol, feed["fetched"]), 600, load)
        if (ROOT / "model_quantized.onnx").is_file()
        else None
    )
    return Digest(
        status=feed["status"],
        model="FinBERT" if results else None,
        fetched=feed["fetched"],
        items=[
            Story(
                **item,
                tone=results[i][0] if results else None,
                confidence=results[i][1] if results else None,
            )
            for i, item in enumerate(items)
        ],
    )
