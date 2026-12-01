"""The fact-check index for claim matching: one SQLite file, embeddings stored with the rows.

A few thousand French fact-checks fit in memory, so search is a cosine scan in NumPy. The
`FactCheckIndex` protocol is what a pgvector store would implement later.
"""

import sqlite3
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel

from .embed import Embedder
from .errors import VerifierError


class FactCheckItem(BaseModel):
    url: str
    title: str
    summary: str = ""
    claim_reviewed: str | None = None
    rating: str | None = None
    publisher: str | None = None
    published: str | None = None
    language: str | None = None
    origin: Literal["rss", "factcheck_api"] = "rss"

    def match_text(self) -> str:
        """The text that is embedded and that quotes are checked against."""
        parts = [self.title, self.claim_reviewed or "", self.summary]
        return " ".join(p.strip() for p in parts if p and p.strip())


class FactCheckIndex(Protocol):
    def add(self, items: list[FactCheckItem], embedder: Embedder) -> int: ...

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[FactCheckItem, float]]: ...

    def __len__(self) -> int: ...


_FIELDS = ("url", "title", "summary", "claim_reviewed", "rating", "publisher", "published",
           "language", "origin")


class LocalIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS items (url TEXT PRIMARY KEY, title TEXT, summary TEXT, "
            "claim_reviewed TEXT, rating TEXT, publisher TEXT, published TEXT, language TEXT, "
            "origin TEXT, embedding BLOB)"
        )
        self._db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        self._db.commit()
        self._cache: tuple[list[FactCheckItem], np.ndarray] | None = None

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM items").fetchone()[0]

    @property
    def embed_model(self) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
        return row[0] if row else None

    def _check_model(self, embedder: Embedder) -> None:
        stored = self.embed_model
        if stored is None:
            self._db.execute("INSERT INTO meta VALUES ('embed_model', ?)", (embedder.name,))
        elif stored != embedder.name:
            raise VerifierError(
                "index_model_mismatch",
                f"The index at {self.path} was built with {stored}, not {embedder.name}. "
                "Delete it and run `vigie-verify index ingest` again, or set VERIFIER_EMBED_MODEL.",
            )

    def add(self, items: list[FactCheckItem], embedder: Embedder) -> int:
        """Insert new items or update changed ones. Returns how many were written."""
        self._check_model(embedder)
        known = {
            row[0]: row[1:]
            for row in self._db.execute("SELECT url, title, summary, claim_reviewed, rating FROM items")
        }
        fresh = {}
        for item in items:  # last one wins when a URL appears twice
            if known.get(item.url) != (item.title, item.summary, item.claim_reviewed, item.rating):
                fresh[item.url] = item
        fresh = list(fresh.values())
        if not fresh:
            return 0
        vectors = embedder.embed_passages([i.match_text() for i in fresh])
        rows = [
            (*(getattr(i, f) for f in _FIELDS), np.asarray(v, dtype=np.float32).tobytes())
            for i, v in zip(fresh, vectors)
        ]
        self._db.executemany(
            f"INSERT OR REPLACE INTO items ({', '.join(_FIELDS)}, embedding) "
            f"VALUES ({', '.join('?' * (len(_FIELDS) + 1))})",
            rows,
        )
        self._db.commit()
        self._cache = None
        return len(rows)

    def _load(self) -> tuple[list[FactCheckItem], np.ndarray]:
        if self._cache is None:
            items, vectors = [], []
            for row in self._db.execute(f"SELECT {', '.join(_FIELDS)}, embedding FROM items"):
                items.append(FactCheckItem(**dict(zip(_FIELDS, row[:-1]))))
                vectors.append(np.frombuffer(row[-1], dtype=np.float32))
            matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
            self._cache = (items, matrix)
        return self._cache

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[FactCheckItem, float]]:
        items, matrix = self._load()
        if not items:
            return []
        scores = matrix @ np.asarray(query, dtype=np.float32)
        top = np.argsort(-scores)[:k]
        return [(items[i], float(scores[i])) for i in top]
