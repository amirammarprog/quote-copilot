"""Local vector retrieval over material datasheets and past quotes. No paid service.

- Embeddings run locally: `FastEmbedEmbedder` (sentence-transformers/all-MiniLM-L6-v2 through
  ONNX, ~90 MB, CPU only; install the `embeddings` extra) or `HashingEmbedder`, a deterministic
  hashed bag of words and character trigrams with no model download, used in tests and CI.
- Vectors live in a `knowledge_chunks` table in any SQLAlchemy database (SQLite file by
  default, the compose Postgres in docker). Cosine similarity runs in Python, which is fine
  for the few hundred documents a quoting desk has. pgvector or FAISS would take over the
  search step for large collections; the store interface would stay the same.

    python -m quote_agent.retrieval index            # (re)index data/knowledge/*.jsonl
    python -m quote_agent.retrieval search "PTFE rod tolerance" --material PTFE
    python -m quote_agent.retrieval delete quote:Q-2025-0001
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from sqlalchemy import JSON, Column, DateTime, MetaData, String, Table, Text, create_engine, delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parents[3] / "data" / "knowledge"
DEFAULT_KNOWLEDGE_DB = "sqlite:///./knowledge.db"
METADATA_FIELDS = ("kind", "material_code", "customer_email")


def load_documents(knowledge_dir: Path | None = None) -> list[dict]:
    d = Path(knowledge_dir or os.environ.get("KNOWLEDGE_DIR", DEFAULT_KNOWLEDGE_DIR))
    docs: list[dict] = []
    for f in sorted(d.glob("*.jsonl")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                docs.append({**json.loads(line), "source": f"{f.name}:{n}"})
    return docs


# ---------------------------------------------------------------- embedders


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _normalise(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


class HashingEmbedder:
    """Deterministic, dependency-free embedding: words and character trigrams hashed into a
    fixed-size vector. It captures shared vocabulary, not meaning; use it for tests and CI."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> Iterable[str]:
        words = re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())
        yield from (f"w:{w}" for w in words)
        for w in words:
            padded = f"#{w}#"
            yield from (f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for feat in self._features(t):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
            out.append(_normalise(v))
        return out


class FastEmbedEmbedder:
    """all-MiniLM-L6-v2 (384 dims) run locally with fastembed/ONNX. The model is downloaded
    once from Hugging Face and cached."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from fastembed import TextEmbedding  # optional dependency: pip install ".[embeddings]"

        self.model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_normalise([float(x) for x in v]) for v in self.model.embed(list(texts))]


def embedder_from_env() -> Embedder:
    """EMBEDDER=hashing | fastembed. Default: fastembed when installed, else hashing."""
    choice = os.environ.get("EMBEDDER", "").lower()
    if choice == "hashing":
        return HashingEmbedder()
    try:
        return FastEmbedEmbedder(os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    except ImportError as e:
        if choice == "fastembed":
            raise
        logging.getLogger("quote_agent.retrieval").warning(
            "fastembed unavailable (%s); using hashing embedder", e
        )
        return HashingEmbedder()


# ---------------------------------------------------------------- store

metadata = MetaData()
knowledge_chunks = Table(
    "knowledge_chunks",
    metadata,
    Column("id", String(200), primary_key=True),
    Column("kind", String(40), index=True),
    Column("material_code", String(40), index=True),
    Column("customer_email", String(200), index=True),
    Column("source", String(200)),
    Column("text", Text, nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("embedder", String(120), nullable=False),
    Column("embedding", JSON, nullable=False),
    Column("updated_at", DateTime(timezone=True)),
)


def _engine(url: str) -> Engine:
    if url in ("sqlite://", "sqlite:///:memory:"):
        return create_engine(url, poolclass=StaticPool, connect_args={"check_same_thread": False})
    return create_engine(url)


class VectorStore:
    def __init__(self, engine: Engine | str, embedder: Embedder):
        self.engine = _engine(engine) if isinstance(engine, str) else engine
        self.embedder = embedder
        metadata.create_all(self.engine, tables=[knowledge_chunks])

    @staticmethod
    def _hash(doc: dict) -> str:
        return hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()

    def upsert(self, docs: Sequence[dict]) -> dict[str, int]:
        """Insert new documents, re-embed changed ones, skip unchanged ones."""
        ids = [d["id"] for d in docs]
        with self.engine.connect() as conn:
            existing = {
                r.id: (r.content_hash, r.embedder)
                for r in conn.execute(
                    select(
                        knowledge_chunks.c.id, knowledge_chunks.c.content_hash, knowledge_chunks.c.embedder
                    ).where(knowledge_chunks.c.id.in_(ids))
                )
            }
        todo = [d for d in docs if existing.get(d["id"]) != (self._hash(d), self.embedder.name)]
        vectors = self.embedder.embed([d["text"] for d in todo]) if todo else []
        now = datetime.now(UTC)
        with self.engine.begin() as conn:
            for d, vec in zip(todo, vectors, strict=True):
                row = {
                    "id": d["id"],
                    **{f: d.get(f) for f in METADATA_FIELDS},
                    "source": d.get("source"),
                    "text": d["text"],
                    "content_hash": self._hash(d),
                    "embedder": self.embedder.name,
                    "embedding": vec,
                    "updated_at": now,
                }
                conn.execute(delete(knowledge_chunks).where(knowledge_chunks.c.id == d["id"]))
                conn.execute(knowledge_chunks.insert().values(**row))
        added = sum(1 for d in todo if d["id"] not in existing)
        return {"added": added, "updated": len(todo) - added, "unchanged": len(docs) - len(todo)}

    def delete(self, ids: Sequence[str]) -> int:
        with self.engine.begin() as conn:
            return conn.execute(delete(knowledge_chunks).where(knowledge_chunks.c.id.in_(list(ids)))).rowcount

    def count(self) -> int:
        with self.engine.connect() as conn:
            return len(conn.execute(select(knowledge_chunks.c.id)).all())

    def search(
        self, query: str, *, k: int = 4, filters: dict | None = None, min_score: float = 0.0
    ) -> list[dict]:
        """Top-k documents by cosine similarity, after exact-match metadata filters."""
        if k <= 0 or not query.strip():
            return []
        stmt = select(knowledge_chunks).where(knowledge_chunks.c.embedder == self.embedder.name)
        for field_name, value in (filters or {}).items():
            if field_name not in METADATA_FIELDS:
                raise ValueError(f"cannot filter on {field_name!r}; allowed: {', '.join(METADATA_FIELDS)}")
            if value is not None:
                stmt = stmt.where(knowledge_chunks.c[field_name] == value)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        if not rows:
            return []
        (qv,) = self.embedder.embed([query])
        scored = [(sum(a * b for a, b in zip(qv, r["embedding"], strict=True)), r) for r in rows]
        scored = [p for p in scored if p[0] > min_score]
        scored.sort(key=lambda p: p[0], reverse=True)
        return [
            {
                "id": r["id"],
                "kind": r["kind"],
                "material_code": r["material_code"],
                "source": r["source"],
                "text": r["text"],
                "score": round(score, 4),
            }
            for score, r in scored[:k]
        ]


# ---------------------------------------------------------------- retriever used by the graph


class Retriever(Protocol):
    name: str

    async def search(self, query: str, *, material_code: str | None = None, k: int = 4) -> list[dict]: ...


class VectorRetriever:
    """Datasheet of the material first, then the most similar past quotes of that material."""

    def __init__(self, store: VectorStore):
        self.store = store
        self.name = f"vector:{store.embedder.name}"

    @classmethod
    def from_documents(
        cls, docs: Sequence[dict], embedder: Embedder, url: str = "sqlite://"
    ) -> VectorRetriever:
        store = VectorStore(url, embedder)
        store.upsert(docs)
        return cls(store)

    async def search(self, query: str, *, material_code: str | None = None, k: int = 4) -> list[dict]:
        sheets = self.store.search(query, k=1, filters={"kind": "datasheet", "material_code": material_code})
        quotes = self.store.search(
            query, k=max(k - len(sheets), 0), filters={"kind": "past_quote", "material_code": material_code}
        )
        return sheets + quotes


def retriever_from_env() -> VectorRetriever:
    """Open the knowledge store (KNOWLEDGE_DATABASE_URL) and index the documents if needed."""
    store = VectorStore(os.environ.get("KNOWLEDGE_DATABASE_URL", DEFAULT_KNOWLEDGE_DB), embedder_from_env())
    store.upsert(load_documents())
    return VectorRetriever(store)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Manage the local knowledge index")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="index data/knowledge/*.jsonl (only new or changed documents)")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--material")
    s.add_argument("--kind", choices=["datasheet", "past_quote"])
    s.add_argument("-k", type=int, default=4)
    d = sub.add_parser("delete")
    d.add_argument("ids", nargs="+")
    args = parser.parse_args(argv)

    store = VectorStore(os.environ.get("KNOWLEDGE_DATABASE_URL", DEFAULT_KNOWLEDGE_DB), embedder_from_env())
    if args.cmd == "index":
        print(json.dumps({"embedder": store.embedder.name, **store.upsert(load_documents())}))
    elif args.cmd == "search":
        hits = store.search(args.query, k=args.k, filters={"material_code": args.material, "kind": args.kind})
        for h in hits:
            print(f"{h['score']:.3f}  {h['id']}  ({h['source']})  {h['text'][:90]}")
    else:
        print(json.dumps({"deleted": store.delete(args.ids)}))


if __name__ == "__main__":
    main()
