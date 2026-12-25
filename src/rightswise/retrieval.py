"""Retrieval: keyword search (BM25), embedding search and a hybrid of both.

All retrievers share one method, ``search(query, k, doc_ids=None)``, which returns the k best
chunks. When ``doc_ids`` is given, only chunks of those documents can be returned (topic routing).
"""
from __future__ import annotations

import math
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Collection, Protocol, Sequence

import numpy as np

from .chunking import Chunk
from .text import content_tokens


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int = 4, doc_ids: Collection[str] | None = None) -> list[Hit]: ...


def _top_k(scores: np.ndarray, chunks: Sequence[Chunk], k: int,
           doc_ids: Collection[str] | None = None) -> list[Hit]:
    if doc_ids is not None:  # push chunks of other documents to the bottom
        scores = np.where([c.doc_id in doc_ids for c in chunks], scores, -1.0)
    order = np.argsort(-scores)[:k]
    return [Hit(chunks[i], float(scores[i])) for i in order if scores[i] > 0]


# ---------------------------------------------------------------- keyword search
class BM25Retriever:
    """Classic BM25 ranking. Fast, needs no model, and strong when the question
    shares exact words (or numbers) with the answer."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._tf = [Counter(content_tokens(c.index_text)) for c in self.chunks]
        self._length = np.array([sum(tf.values()) for tf in self._tf], dtype=float)
        self._avg_length = float(self._length.mean())
        doc_freq: Counter[str] = Counter()
        for tf in self._tf:
            doc_freq.update(tf.keys())
        n = len(self.chunks)
        # +1 inside the log keeps idf positive even for very common terms
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in doc_freq.items()}

    def scores(self, query: str) -> np.ndarray:
        terms = content_tokens(query)
        out = np.zeros(len(self.chunks))
        for i, tf in enumerate(self._tf):
            norm = self.k1 * (1 - self.b + self.b * self._length[i] / self._avg_length)
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    out[i] += self._idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return out

    def search(self, query: str, k: int = 4, doc_ids: Collection[str] | None = None) -> list[Hit]:
        return _top_k(self.scores(query), self.chunks, k, doc_ids)


# ---------------------------------------------------------------- embedding search
class HashingEmbedder:
    """Tiny offline 'embedder' (hashed bag of words). It is NOT semantic; it exists so
    tests and CI can run without downloading a model."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in content_tokens(text):
            h = zlib.crc32(token.encode())
            vec[h % self.dim] += 1.0 if (h >> 16) % 2 == 0 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class FastEmbedder:
    """Sentence embeddings through fastembed (ONNX, no PyTorch needed).
    Install with: pip install -e ".[dense]"."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # imported lazily: it is an optional dependency

        self.model = TextEmbedding(model_name=model_name)

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._normalise(np.array(list(self.model.embed(list(texts)))))

    def embed_query(self, text: str) -> np.ndarray:
        return self._normalise(np.array(list(self.model.query_embed(text))))[0]


class DenseRetriever:
    """Finds chunks whose embedding is closest (cosine similarity) to the question's."""

    def __init__(self, chunks: Sequence[Chunk], embedder, use_faiss: bool = True) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.vectors = embedder.embed_documents([c.index_text for c in self.chunks]).astype("float32")
        self._index = None
        if use_faiss:
            try:
                import faiss  # optional: numpy is enough for a corpus this small

                self._index = faiss.IndexFlatIP(self.vectors.shape[1])
                self._index.add(self.vectors)
            except ImportError:
                self._index = None

    def search(self, query: str, k: int = 4, doc_ids: Collection[str] | None = None) -> list[Hit]:
        q = np.asarray(self.embedder.embed_query(query), dtype="float32").reshape(1, -1)
        if doc_ids is None and self._index is not None:
            scores, ids = self._index.search(q, min(k, len(self.chunks)))
            return [Hit(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
        scores = (self.vectors @ q.T).ravel()  # only 474-ish chunks: scoring all of them is cheap
        order = [i for i in np.argsort(-scores) if doc_ids is None or self.chunks[i].doc_id in doc_ids][:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


# ---------------------------------------------------------------- hybrid
class HybridRetriever:
    """Combines several retrievers with Reciprocal Rank Fusion (RRF).

    A chunk's fused score is the sum of 1 / (rrf_k + rank) over the rankings it appears in,
    so chunks that several retrievers rank highly rise to the top."""

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, pool: int = 20) -> None:
        self.retrievers = list(retrievers)
        self.rrf_k, self.pool = rrf_k, pool

    def search(self, query: str, k: int = 4, doc_ids: Collection[str] | None = None) -> list[Hit]:
        fused: dict[str, float] = defaultdict(float)
        chunks: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, self.pool, doc_ids), start=1):
                fused[hit.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)
                chunks[hit.chunk.chunk_id] = hit.chunk
        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
        return [Hit(chunks[cid], score) for cid, score in ranked]
