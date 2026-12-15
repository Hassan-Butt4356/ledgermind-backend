"""Labelled-merchant vectors: LlamaIndex ChromaVectorStore over a persistent Chroma client.

One document per labelled example; the text is a cleaned merchant string and the
category sits in metadata. The collection name comes from `settings.chroma_collection`,
which embeds the embedding-model name, so vectors from different models never mix.
"""

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.config import get_settings
from app.services.llm import embed_texts


@dataclass(frozen=True)
class Neighbour:
    """A retrieved labelled example and its cosine similarity to the query."""

    text: str
    category: str
    similarity: float
    source: str


@dataclass(frozen=True)
class Example:
    """A labelled example to store."""

    text: str
    category: str
    source: str  # "seed" or "user"
    id: str
    user: str = ""  # owner's user id for corrections; "" = shared seed example


@lru_cache(maxsize=4)
def _client(path: str) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))


def get_collection() -> chromadb.Collection:
    """The persistent collection for the current EMBED_MODEL (cosine space)."""
    s = get_settings()
    return _client(s.chroma_dir).get_or_create_collection(
        name=s.chroma_collection, metadata={"hnsw:space": "cosine"}
    )


def get_vector_store() -> ChromaVectorStore:
    """LlamaIndex vector store over the current collection."""
    return ChromaVectorStore(chroma_collection=get_collection())


def reset_collection() -> None:
    """Delete the current collection (it is recreated empty on next use)."""
    s = get_settings()
    client = _client(s.chroma_dir)
    if s.chroma_collection in [c.name for c in client.list_collections()]:
        client.delete_collection(s.chroma_collection)


def count() -> int:
    """Number of stored examples."""
    return get_collection().count()


def _to_cosine(similarity: float) -> float:
    """ChromaVectorStore reports exp(-distance); in cosine space distance = 1 - cos."""
    return 1.0 + math.log(similarity) if similarity > 0 else -1.0


def _visible_to(user_id: int) -> MetadataFilters:
    """Shared seed examples plus this user's own corrections."""
    return MetadataFilters(condition=FilterCondition.OR, filters=[
        MetadataFilter(key="source", value="seed", operator=FilterOperator.EQ),
        MetadataFilter(key="user", value=str(user_id), operator=FilterOperator.EQ),
    ])


def query_many(texts: list[str], top_k: int, user_id: int | None = None) -> list[list[Neighbour]]:
    """Embed `texts` in one batch and return the top-k labelled neighbours of each.

    With a user, only seeds and that user's corrections are searched, and a correction
    hides seed examples with the same text (the user's label wins).
    """
    if not texts:
        return []
    store = get_vector_store()
    filters = _visible_to(user_id) if user_id is not None else None
    results: list[list[Neighbour]] = []
    for emb in embed_texts(texts):
        res = store.query(VectorStoreQuery(query_embedding=emb, similarity_top_k=top_k, filters=filters))
        sims = res.similarities or []
        found = [
            Neighbour(
                text=node.get_content(),
                category=str(node.metadata.get("category", "")),
                similarity=round(_to_cosine(sim), 4),
                source=str(node.metadata.get("source", "")),
            )
            for node, sim in zip(res.nodes or [], sims)
        ]
        corrected = {n.text for n in found if n.source == "user"}
        results.append([n for n in found if n.source == "user" or n.text not in corrected])
    return results


def add_examples(examples: list[Example]) -> int:
    """Insert or replace examples by id. Returns how many were written."""
    if not examples:
        return 0
    store = get_vector_store()
    store.delete_nodes(node_ids=[e.id for e in examples])
    embeddings = embed_texts([e.text for e in examples])
    nodes = [
        TextNode(
            id_=e.id, text=e.text, embedding=emb,
            metadata={"category": e.category, "merchant": e.text, "source": e.source, "user": e.user},
        )
        for e, emb in zip(examples, embeddings)
    ]
    store.add(nodes)
    return len(nodes)


def example_id(source: str, text: str, salt: str = "") -> str:
    """Deterministic id, so re-seeding replaces rather than duplicates."""
    return f"{source}:{hashlib.sha1(f'{text}|{salt}'.encode()).hexdigest()[:16]}"


def upsert_correction(merchant_clean: str, category: str, user_id: int) -> None:
    """Store a user's correction for this merchant string, replacing their earlier one.

    Seed examples are shared and stay; query_many lets the user's correction hide a seed
    with the same text, so for this user the next similar merchant votes the new way.
    """
    # ChromaVectorStore.delete_nodes rejects a filter without ids, so delete on the collection
    get_collection().delete(where={"$and": [{"merchant": merchant_clean}, {"user": str(user_id)}]})
    add_examples([Example(merchant_clean, category, "user", example_id("user", merchant_clean, str(user_id)),
                          user=str(user_id))])
