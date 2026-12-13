"""Local vector retrieval. The hashing embedder runs everywhere; the MiniLM test runs when
fastembed is installed (CI job `retrieval-embeddings`, or `pip install ./agent[embeddings]`)."""

import pytest

from quote_agent.retrieval import (
    FastEmbedEmbedder,
    HashingEmbedder,
    VectorRetriever,
    VectorStore,
    load_documents,
)

DOCS = load_documents()


def store(docs=DOCS, embedder=None) -> VectorStore:
    s = VectorStore("sqlite://", embedder or HashingEmbedder())
    s.upsert(docs)
    return s


def test_knowledge_files_load_with_source_references():
    kinds = {d["kind"] for d in DOCS}
    assert kinds == {"datasheet", "past_quote"}
    assert len([d for d in DOCS if d["kind"] == "datasheet"]) == 10
    assert all(d["source"].split(":")[0].endswith(".jsonl") for d in DOCS)


def test_index_counts_and_is_idempotent():
    s = store()
    assert s.count() == len(DOCS)
    assert s.upsert(DOCS) == {"added": 0, "updated": 0, "unchanged": len(DOCS)}


def test_retrieves_the_datasheet_of_a_material():
    hits = store().search("PTFE datasheet density service temperature", k=1, filters={"kind": "datasheet"})
    assert hits[0]["id"] == "datasheet:PTFE"
    assert hits[0]["source"].startswith("datasheets.jsonl:")
    assert 0 < hits[0]["score"] <= 1


def test_retrieves_past_quotes_filtered_by_material():
    hits = store().search("rod quote", k=3, filters={"kind": "past_quote", "material_code": "PP-H"})
    assert hits and all(h["kind"] == "past_quote" and h["material_code"] == "PP-H" for h in hits)
    assert len(hits) <= 3
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)


def test_update_reembeds_only_changed_documents():
    s = store()
    changed = {**DOCS[0], "text": DOCS[0]["text"] + " Now also stocked in black."}
    assert s.upsert([changed]) == {"added": 0, "updated": 1, "unchanged": 0}
    hit = s.search(
        "stocked in black", k=1, filters={"material_code": DOCS[0]["material_code"], "kind": "datasheet"}
    )
    assert hit[0]["text"].endswith("stocked in black.")


def test_delete_removes_documents():
    s = store()
    assert s.delete(["datasheet:PTFE"]) == 1
    assert s.count() == len(DOCS) - 1
    assert s.search("PTFE", k=5, filters={"kind": "datasheet", "material_code": "PTFE"}) == []


def test_missing_documents_and_empty_results():
    empty = VectorStore("sqlite://", HashingEmbedder())
    assert empty.search("anything") == []
    s = store()
    assert s.search("PTFE", filters={"material_code": "UNOBTAINIUM"}) == []
    assert s.search("   ") == []
    assert s.search("PTFE", k=0) == []


def test_unknown_filter_field_is_rejected():
    with pytest.raises(ValueError, match="cannot filter"):
        store().search("x", filters={"price": 1})


def test_switching_embedder_does_not_mix_vectors():
    s = store()
    other = VectorStore(s.engine, HashingEmbedder(dim=64))
    assert other.search("PTFE") == []  # old vectors belong to another embedder
    assert other.upsert(DOCS)["updated"] == len(DOCS)


async def test_retriever_returns_datasheet_first_then_quotes():
    r = VectorRetriever(store())
    hits = await r.search("4 x POM-C rod 40 x 250", material_code="POM-C", k=4)
    assert hits[0]["id"] == "datasheet:POM-C"
    assert all(h["material_code"] == "POM-C" for h in hits)
    assert {h["kind"] for h in hits[1:]} <= {"past_quote"}


def test_minilm_embeddings_rank_by_meaning():
    try:
        embedder = FastEmbedEmbedder()
    except ImportError as e:  # not installed, or onnxruntime cannot load on this machine
        pytest.skip(f"fastembed unavailable: {e}")
    s = store(embedder=embedder)
    hits = s.search(
        "material that withstands high temperatures and harsh chemicals", k=3, filters={"kind": "datasheet"}
    )
    assert {"datasheet:PEEK", "datasheet:PTFE"} & {h["id"] for h in hits}
