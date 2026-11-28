"""Text as vectors, shared by the long-term memory (app/agent/long_term_memory.py)
and the itinerary draft cache (app/agent/draft_cache.py).

An embedding is a list of numbers standing for a text's meaning: texts that
mean similar things point in similar directions. Cosine similarity measures
that, from 1 (same direction) through 0 (unrelated) to -1 (opposite).
"""

import math
from typing import Protocol

import openai

from app.usage import record_embedding

# What text-embedding-3-small returns, and the size of the database columns
# (`vector(1536)`). Every text-embedding-3 model can be asked for this size.
EMBEDDING_DIMENSIONS = 1536


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in the same order."""
        ...


class OpenAIEmbedder:
    def __init__(self, client: openai.OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._model, input=texts, dimensions=EMBEDDING_DIMENSIONS
        )
        record_embedding(self._model, getattr(response, "usage", None))
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0


def vector_literal(embedding: list[float]) -> str:
    """pgvector's text form, '[0.1,-0.2,…]', for `CAST(:x AS vector)` in SQL.
    Sent as text so no extra Python package is needed to talk to the column."""
    return "[" + ",".join(str(float(x)) for x in embedding) + "]"
