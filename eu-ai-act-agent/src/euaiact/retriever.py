"""Chroma-backed clause retriever (default embedding function)."""
import uuid

import chromadb

from euaiact.schemas import Clause


class Retriever:
    def __init__(self, clauses: list[Clause], persist_dir: str | None = None):
        self._by_ref = {c.ref: c for c in clauses}
        client = (
            chromadb.PersistentClient(path=persist_dir)
            if persist_dir
            else chromadb.EphemeralClient()
        )
        self._collection = client.get_or_create_collection(
            f"clauses_{uuid.uuid4().hex}" if persist_dir is None else "clauses"
        )
        if clauses:
            self._collection.upsert(
                ids=[c.ref for c in clauses],
                documents=[c.text for c in clauses],
            )

    def get(self, refs: list[str]) -> list[Clause]:
        """Look clauses up by exact ref; unknown refs are skipped, order preserved."""
        return [self._by_ref[r] for r in refs if r in self._by_ref]

    def search(self, query: str, k: int = 8) -> list[Clause]:
        if not query.strip() or self._collection.count() == 0:
            return []
        res = self._collection.query(
            query_texts=[query], n_results=min(k, self._collection.count())
        )
        return [self._by_ref[ref] for ref in res["ids"][0] if ref in self._by_ref]
