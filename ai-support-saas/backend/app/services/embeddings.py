"""
Embedding provider.

- If OPENAI_API_KEY is set -> calls OpenAI's text-embedding-3-small
  (1536-dim), exactly like the production build.
- If not -> falls back to a deterministic local "hashing" embedding so
  you can build, run, and test the entire RAG pipeline for free before
  you ever add a paid API key. It is not as smart as a real embedding
  model (it's word-overlap based), but it proves the pipeline works.
"""
import hashlib
import re
from typing import List

import numpy as np

from app.core.config import settings, OFFLINE_MODE

EMBEDDING_DIM = 1536


def _fake_embed_one(text: str) -> List[float]:
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float64)
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    for word in words:
        h = int(hashlib.sha256(word.encode()).hexdigest(), 16)
        idx = h % EMBEDDING_DIM
        sign = 1.0 if (h // EMBEDDING_DIM) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def embed(texts: List[str]) -> List[List[float]]:
    """Return a 1536-dim embedding vector for each input text."""
    if OFFLINE_MODE:
        return [_fake_embed_one(t) for t in texts]

    from openai import OpenAI
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [r.embedding for r in response.data]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    denom = (np.linalg.norm(a_arr) * np.linalg.norm(b_arr))
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)
