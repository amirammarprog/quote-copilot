"""Retrieval of material datasheets and past quotes.

- PineconeRetriever: OpenAI embeddings + Pinecone (needs OPENAI_API_KEY and PINECONE_API_KEY).
- LocalRetriever: keyword scoring over the same JSONL documents, for offline runs and CI.

Index the documents once with:  python -m quote_agent.retrieval --index
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parents[3] / "data" / "knowledge"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536


def load_documents(knowledge_dir: Path | None = None) -> list[dict]:
    d = Path(knowledge_dir or os.environ.get("KNOWLEDGE_DIR", DEFAULT_KNOWLEDGE_DIR))
    docs: list[dict] = []
    for f in sorted(d.glob("*.jsonl")):
        docs += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line]
    return docs


class Retriever(Protocol):
    name: str

    async def search(self, query: str, *, material_code: str | None = None, k: int = 4) -> list[dict]: ...


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


class LocalRetriever:
    """Tiny TF-IDF scorer. Documents of the requested material get a boost."""

    name = "local"

    def __init__(self, docs: list[dict] | None = None):
        self.docs = docs if docs is not None else load_documents()
        self.doc_tokens = [Counter(_tokens(d["text"])) for d in self.docs]
        n = len(self.docs) or 1
        df = Counter(t for toks in self.doc_tokens for t in toks)
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}

    async def search(self, query: str, *, material_code: str | None = None, k: int = 4) -> list[dict]:
        q = _tokens(query)
        scored = []
        for doc, toks in zip(self.docs, self.doc_tokens, strict=True):
            score = sum(self.idf.get(t, 0) * toks[t] for t in q)
            if material_code and doc.get("material_code") == material_code:
                score += 10
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [{**doc, "score": round(score, 3)} for score, doc in scored[:k]]


class PineconeRetriever:
    name = "pinecone"

    def __init__(self, index_name: str | None = None):
        from openai import AsyncOpenAI
        from pinecone import Pinecone

        self.openai = AsyncOpenAI()
        self.index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(
            index_name or os.environ.get("PINECONE_INDEX", "quote-copilot")
        )

    async def search(self, query: str, *, material_code: str | None = None, k: int = 4) -> list[dict]:
        emb = await self.openai.embeddings.create(model=EMBED_MODEL, input=query)
        flt = {"material_code": {"$eq": material_code}} if material_code else None
        res = self.index.query(vector=emb.data[0].embedding, top_k=k, include_metadata=True, filter=flt)
        return [{"id": m.id, "score": m.score, **(m.metadata or {})} for m in res.matches]


def index_documents(index_name: str | None = None) -> int:
    """Embed the knowledge documents and upsert them into Pinecone."""
    from openai import OpenAI
    from pinecone import Pinecone, ServerlessSpec

    name = index_name or os.environ.get("PINECONE_INDEX", "quote-copilot")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if name not in pc.list_indexes().names():
        pc.create_index(
            name=name,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=os.environ.get("PINECONE_REGION", "us-east-1")),
        )
    docs = load_documents()
    embeddings = OpenAI().embeddings.create(model=EMBED_MODEL, input=[d["text"] for d in docs])
    vectors = [
        {
            "id": d["id"],
            "values": e.embedding,
            "metadata": {k: v for k, v in d.items() if k != "id" and v is not None},
        }
        for d, e in zip(docs, embeddings.data, strict=True)
    ]
    pc.Index(name).upsert(vectors=vectors)
    return len(vectors)


def retriever_from_env() -> Retriever:
    if os.environ.get("PINECONE_API_KEY") and os.environ.get("OPENAI_API_KEY"):
        return PineconeRetriever()
    return LocalRetriever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true", help="upsert data/knowledge into Pinecone")
    args = parser.parse_args()
    if args.index:
        print(f"Upserted {index_documents()} documents")
