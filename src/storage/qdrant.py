"""Hybrid Vector Repository supporting Docker/Cloud Qdrant server (`url`) and embedded local disk/memory (`path`)."""

import logging
import uuid
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from domain import (
    ChildChunk,
    EmbeddedChildBatch,
    EncodedQuery,
    ParentChunk,
    ParsedDoc,
    SearchResult,
)

logger = logging.getLogger(__name__)

_UPSERT_BATCH_SIZE = 128


def _to_uuid(key: str) -> str:
    """Generate a deterministic UUID5 point ID for Qdrant from any string identifier."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))


class LocalHybridRepository:
    """Persists documents, parent chunks, and hybrid (dense + sparse) child vectors in Qdrant.

    Connects to a Qdrant server over HTTP/gRPC when `url` is provided, and falls back to
    embedded local disk or `:memory:` storage via `path` when `url` is `None`.
    """

    DOCS_COL = "documents"
    PARENTS_COL = "parent_chunks"
    CHILDREN_COL = "child_chunks"

    _SERVER_PAYLOAD_INDEXES: dict[str, tuple[str, ...]] = {
        DOCS_COL: ("document_id",),
        PARENTS_COL: ("document_id",),
        CHILDREN_COL: ("project", "building", "phase", "document_id"),
    }

    def __init__(
        self,
        path: str | Path | None = "./data/qdrant_poc",
        *,
        url: str | None = None,
        api_key: str | None = None,
        prefer_grpc: bool = True,
        timeout: float = 60.0,
    ) -> None:
        clean_url = url.strip() if isinstance(url, str) and url.strip() else None
        self.is_server_mode: bool = clean_url is not None
        self.url: str | None = clean_url
        self.path: str | None = None if self.is_server_mode else str(path or "./data/qdrant_poc")
        self.location: str = clean_url if clean_url is not None else (self.path or ":memory:")

        if self.is_server_mode:
            logger.debug(
                "Connecting to Qdrant server at %s (prefer_grpc=%s).", clean_url, prefer_grpc
            )
            self.client = QdrantClient(
                url=clean_url,
                api_key=api_key or None,
                prefer_grpc=prefer_grpc,
                timeout=timeout,
            )
        else:
            logger.debug("Opening embedded local Qdrant at '%s'.", self.path)
            self.client = QdrantClient(path=self.path)

        try:
            self._init_collections()
        except Exception as exc:
            if self.is_server_mode:
                raise ConnectionError(
                    f"Could not connect to Qdrant server at '{clean_url}'. "
                    "Ensure Docker Qdrant is running (`make qdrant-up`) or pass `--local` "
                    "to use embedded disk mode."
                ) from exc
            raise

    def close(self) -> None:
        """Close the Qdrant client cleanly."""
        self.client.close()

    def __enter__(self) -> "LocalHybridRepository":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _init_collections(self) -> None:
        if not self.client.collection_exists(self.DOCS_COL):
            self.client.create_collection(self.DOCS_COL, vectors_config={})
        if not self.client.collection_exists(self.PARENTS_COL):
            self.client.create_collection(self.PARENTS_COL, vectors_config={})
        if not self.client.collection_exists(self.CHILDREN_COL):
            self.client.create_collection(
                collection_name=self.CHILDREN_COL,
                vectors_config={
                    "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={"sparse": models.SparseVectorParams()},
            )
        if self.is_server_mode:
            self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        """Create idempotent keyword payload indexes for filtered HNSW search on Qdrant server."""
        for col, fields in self._SERVER_PAYLOAD_INDEXES.items():
            for field_name in fields:
                self.client.create_payload_index(
                    collection_name=col,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def reset_collections(self) -> None:
        """Drop and recreate all three collections (used by `make reset-db` in server mode)."""
        for col in (self.DOCS_COL, self.PARENTS_COL, self.CHILDREN_COL):
            if self.client.collection_exists(col):
                self.client.delete_collection(col)
        self._init_collections()

    def _upsert_batched(
        self,
        collection_name: str,
        points: Sequence[models.PointStruct],
        batch_size: int = _UPSERT_BATCH_SIZE,
    ) -> None:
        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name,
                points=list(points[start : start + batch_size]),
            )

    def collection_counts(self) -> dict[str, int]:
        """Return point counts across the three collections for observability."""
        return {
            col: self.client.count(col).count
            for col in (self.DOCS_COL, self.PARENTS_COL, self.CHILDREN_COL)
        }

    def needs_indexing(self, document_id: str, new_content_hash: str) -> bool:
        records = self.client.retrieve(self.DOCS_COL, ids=[_to_uuid(document_id)])
        if not records or not records[0].payload:
            return True
        return records[0].payload.get("content_hash") != new_content_hash

    def delete_document(self, document_id: str) -> None:
        doc_filter = models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ]
        )
        self.client.delete(self.DOCS_COL, points_selector=[_to_uuid(document_id)])
        self.client.delete(self.PARENTS_COL, points_selector=doc_filter)
        self.client.delete(self.CHILDREN_COL, points_selector=doc_filter)

    def upsert_document_bundle(
        self,
        document: ParsedDoc,
        parents: Sequence[ParentChunk],
        children: Sequence[ChildChunk],
        embedded_batch: EmbeddedChildBatch,
    ) -> None:
        if len(children) != len(embedded_batch):
            raise ValueError(
                f"Mismatch: {len(children)} children vs {len(embedded_batch)} embeddings."
            )

        self.delete_document(document.document_id)

        self.client.upsert(
            self.DOCS_COL,
            points=[
                models.PointStruct(
                    id=_to_uuid(document.document_id),
                    vector={},
                    payload={
                        "document_id": document.document_id,
                        "content_hash": document.content_hash,
                    },
                )
            ],
        )

        if parents:
            self._upsert_batched(
                self.PARENTS_COL,
                [
                    models.PointStruct(
                        id=_to_uuid(p.id),
                        vector={},
                        payload=p.model_dump(mode="json"),
                    )
                    for p in parents
                ],
            )

        if children:
            self._upsert_batched(
                self.CHILDREN_COL,
                [
                    models.PointStruct(
                        id=_to_uuid(c.id),
                        vector={
                            "dense": dense_vec.tolist(),
                            "sparse": models.SparseVector(
                                indices=list(sparse_w.keys()),
                                values=list(sparse_w.values()),
                            ),
                        },
                        payload={
                            "child_id": c.id,
                            "parent_id": c.parent_id,
                            "document_id": c.document_id,
                            "text": c.text,
                            "section_header": c.section_header,
                            "page_numbers": list(c.page_numbers),
                            "project": c.metadata.project,
                            "building": (
                                c.metadata.buildings
                                if c.metadata.buildings
                                else ([c.metadata.building] if c.metadata.building else None)
                            ),
                            "phase": c.metadata.phase,
                        },
                    )
                    for c, dense_vec, sparse_w in zip(
                        children, embedded_batch.dense_vecs, embedded_batch.sparse_weights
                    )
                ],
            )

    def search_parents(
        self,
        encoded_query: EncodedQuery,
        top_k_parents: int = 15,
        child_candidate_limit: int = 80,
        project: str | None = None,
        building: str | None = None,
        phase: str | None = None,
    ) -> list[SearchResult]:
        results, _ = self.search_parents_with_stats(
            encoded_query=encoded_query,
            top_k_parents=top_k_parents,
            child_candidate_limit=child_candidate_limit,
            project=project,
            building=building,
            phase=phase,
        )
        return results

    def search_parents_with_stats(
        self,
        encoded_query: EncodedQuery,
        top_k_parents: int = 15,
        child_candidate_limit: int = 80,
        project: str | None = None,
        building: str | None = None,
        phase: str | None = None,
    ) -> tuple[list[SearchResult], int]:
        """Run hybrid search and return `(deduplicated_parent_results, raw_child_hit_count)`."""
        query_filter = self._build_filter(project=project, building=building, phase=phase)
        hits = self._query_hybrid_children(encoded_query, query_filter, child_candidate_limit)
        best_by_parent = self._dedupe_by_parent(hits, top_k_parents)
        if not best_by_parent:
            return [], len(hits)

        parent_map = self._fetch_parents(best_by_parent.keys())
        results = [
            SearchResult(
                parent_chunk=parent_map[pid],
                matched_child_id=child_id,
                matched_child_text=child_text,
                retrieval_score=score,
                score=score,
            )
            for pid, (child_id, score, child_text) in best_by_parent.items()
            if pid in parent_map
        ]
        return results, len(hits)

    def iter_documents(self, batch_size: int = 256) -> Iterator[dict[str, Any]]:
        """Yield document registry payloads (`document_id`, `content_hash`) from `documents`."""
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                self.DOCS_COL,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                if pt.payload:
                    yield dict(pt.payload)
            if offset is None:
                break

    def iter_parents(
        self,
        document_id: str | None = None,
        batch_size: int = 256,
    ) -> Iterator[ParentChunk]:
        """Yield `ParentChunk`s from `parent_chunks`, optionally filtered to one `document_id`."""
        scroll_filter = self._build_filter(document_id=document_id)
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                self.PARENTS_COL,
                scroll_filter=scroll_filter,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                if pt.payload:
                    yield ParentChunk.model_validate(pt.payload)
            if offset is None:
                break

    def iter_children(
        self,
        document_id: str | None = None,
        batch_size: int = 256,
    ) -> Iterator[dict[str, Any]]:
        """Yield child chunk payload dicts from `child_chunks` (without dense/sparse vectors)."""
        scroll_filter = self._build_filter(document_id=document_id)
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                self.CHILDREN_COL,
                scroll_filter=scroll_filter,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                if pt.payload:
                    yield dict(pt.payload)
            if offset is None:
                break

    def get_document_chunks(
        self, document_id: str
    ) -> tuple[list[ParentChunk], list[dict[str, Any]]]:
        """Return ordered `(parents, children)` for a single `document_id`."""
        parents = sorted(self.iter_parents(document_id=document_id), key=lambda p: p.parent_index)
        children = sorted(
            self.iter_children(document_id=document_id),
            key=lambda c: str(c.get("child_id", "")),
        )
        return parents, children

    def known_buildings(self) -> list[str]:
        """Return sorted distinct building labels currently indexed in `parent_chunks`."""
        seen: set[str] = set()
        for parent in self.iter_parents():
            seen.update(parent.metadata.buildings)
        return sorted(seen)

    @staticmethod
    def _build_filter(**kwargs: str | None) -> models.Filter | None:
        conditions: list[models.Condition] = [
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in kwargs.items()
            if v is not None
        ]
        return models.Filter(must=conditions) if conditions else None

    def _query_hybrid_children(
        self,
        query: EncodedQuery,
        query_filter: models.Filter | None,
        limit: int,
    ) -> list[models.ScoredPoint]:
        sparse_vec = models.SparseVector(
            indices=list(query.sparse_weights.keys()),
            values=list(query.sparse_weights.values()),
        )
        return self.client.query_points(
            collection_name=self.CHILDREN_COL,
            prefetch=[
                models.Prefetch(
                    query=query.dense_vec.tolist(),
                    using="dense",
                    filter=query_filter,
                    limit=limit,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    filter=query_filter,
                    limit=limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        ).points

    @staticmethod
    def _dedupe_by_parent(
        hits: Sequence[models.ScoredPoint],
        top_k_parents: int,
    ) -> dict[str, tuple[str, float, str | None]]:
        best_by_parent: dict[str, tuple[str, float, str | None]] = {}
        for hit in hits:
            if not hit.payload:
                continue
            p_id = hit.payload["parent_id"]
            if p_id not in best_by_parent:
                raw_text = hit.payload.get("text")
                best_by_parent[p_id] = (
                    hit.payload["child_id"],
                    float(hit.score),
                    str(raw_text) if raw_text is not None else None,
                )
            if len(best_by_parent) >= top_k_parents:
                break
        return best_by_parent

    def _fetch_parents(self, parent_ids: Iterable[str]) -> dict[str, ParentChunk]:
        points = self.client.retrieve(
            self.PARENTS_COL,
            ids=[_to_uuid(pid) for pid in parent_ids],
        )
        return {
            pt.payload["id"]: ParentChunk.model_validate(pt.payload) for pt in points if pt.payload
        }
