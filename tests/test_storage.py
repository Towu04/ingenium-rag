"""Behavioral unit tests for Stage 4 (`storage.LocalHybridRepository`) using in-memory Qdrant."""

import numpy as np
import pytest

from domain import (
    ChildChunk,
    DocumentMetadata,
    EmbeddedChildBatch,
    EncodedQuery,
    ParentChunk,
    ParsedDoc,
)
from storage import LocalHybridRepository


def make_dense_vec(dominant_index: int = 0) -> np.ndarray:
    vec = np.zeros(1024, dtype=np.float32)
    vec[dominant_index] = 1.0
    return vec


def make_bundle(
    doc_id: str = "doc-1",
    content_hash: str = "hash-v1",
    project: str = "Project-A",
    building: str = "Building-1",
    phase: str = "Phase-1",
    num_parents: int = 1,
    children_per_parent: int = 2,
    dominant_dim_offset: int = 0,
) -> tuple[ParsedDoc, list[ParentChunk], list[ChildChunk], EmbeddedChildBatch]:
    meta = DocumentMetadata(
        source_path=f"/docs/{doc_id}.pdf",
        sharepoint_url=f"https://sp.local/{doc_id}",
        project=project,
        building=building,
        phase=phase,
        extra={},
    )
    doc = ParsedDoc(
        document_id=doc_id, content_hash=content_hash, markdown="# Sample", metadata=meta
    )

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    dense_list: list[np.ndarray] = []
    sparse_list: list[dict[int, float]] = []

    for p_idx in range(num_parents):
        parent_id = f"{doc_id}:p{p_idx}"
        c_ids: list[str] = []
        for c_idx in range(children_per_parent):
            child_id = f"{parent_id}:c{c_idx}"
            c_ids.append(child_id)
            children.append(
                ChildChunk(
                    id=child_id,
                    parent_id=parent_id,
                    document_id=doc_id,
                    child_index=c_idx,
                    text=f"Child text {c_idx} of parent {p_idx}",
                    embedding_text=f"Child text {c_idx} of parent {p_idx}",
                    page_numbers=[1],
                    section_header="Intro",
                    metadata=meta,
                )
            )
            dim = dominant_dim_offset + p_idx
            dense_list.append(make_dense_vec(dim))
            sparse_list.append({100 + dim: 1.0})
        parents.append(
            ParentChunk(
                id=parent_id,
                document_id=doc_id,
                parent_index=p_idx,
                text=f"Full parent context {p_idx} for {doc_id}",
                page_numbers=[1],
                section_header="Intro",
                child_ids=c_ids,
                metadata=meta,
            )
        )

    batch = EmbeddedChildBatch(
        dense_vecs=np.vstack(dense_list) if dense_list else np.empty((0, 1024), dtype=np.float32),
        sparse_weights=sparse_list,
    )
    return doc, parents, children, batch


@pytest.fixture
def repo() -> LocalHybridRepository:
    with LocalHybridRepository(path=":memory:") as r:
        yield r


class TestDocumentSyncLifecycle:
    def test_needs_indexing_and_collection_counts(self, repo: LocalHybridRepository) -> None:
        doc, parents, children, batch = make_bundle(doc_id="doc-sync", content_hash="v1")
        assert repo.needs_indexing("doc-sync", "v1") is True
        repo.upsert_document_bundle(doc, parents, children, batch)
        assert repo.needs_indexing("doc-sync", "v1") is False
        assert repo.needs_indexing("doc-sync", "v2") is True
        assert repo.collection_counts() == {"documents": 1, "parent_chunks": 1, "child_chunks": 2}

    def test_upsert_replaces_stale_chunks_on_update(self, repo: LocalHybridRepository) -> None:
        repo.upsert_document_bundle(*make_bundle(doc_id="doc-u", content_hash="v1", num_parents=2))
        repo.upsert_document_bundle(*make_bundle(doc_id="doc-u", content_hash="v2", num_parents=1))
        results = repo.search_parents(
            EncodedQuery(dense_vec=make_dense_vec(1), sparse_weights={101: 1.0})
        )
        ids = {r.parent_chunk.id for r in results}
        assert "doc-u:p1" not in ids
        assert "doc-u:p0" in ids

    def test_delete_document_removes_all_content(self, repo: LocalHybridRepository) -> None:
        doc, parents, children, batch = make_bundle(doc_id="doc-del")
        repo.upsert_document_bundle(doc, parents, children, batch)
        repo.delete_document("doc-del")
        assert repo.needs_indexing("doc-del", doc.content_hash) is True
        assert (
            repo.search_parents(
                EncodedQuery(dense_vec=make_dense_vec(0), sparse_weights={100: 1.0})
            )
            == []
        )

    def test_upsert_raises_on_mismatched_counts(self, repo: LocalHybridRepository) -> None:
        doc, parents, children, batch = make_bundle(children_per_parent=2)
        short = EmbeddedChildBatch(
            dense_vecs=batch.dense_vecs[:1], sparse_weights=batch.sparse_weights[:1]
        )
        with pytest.raises(ValueError, match="Mismatch"):
            repo.upsert_document_bundle(doc, parents, children, short)


class TestHybridSearchAndFiltering:
    def test_deduplicates_children_to_single_parent(self, repo: LocalHybridRepository) -> None:
        doc, parents, children, batch = make_bundle(
            doc_id="doc-d", num_parents=1, children_per_parent=3, dominant_dim_offset=5
        )
        repo.upsert_document_bundle(doc, parents, children, batch)
        results = repo.search_parents(
            EncodedQuery(dense_vec=make_dense_vec(5), sparse_weights={105: 1.0})
        )
        assert len(results) == 1
        assert results[0].parent_chunk.id == "doc-d:p0"

    def test_respects_scalar_and_multi_building_filters(self, repo: LocalHybridRepository) -> None:
        repo.upsert_document_bundle(
            *make_bundle(doc_id="doc-a", project="Alpha", building="B1", dominant_dim_offset=0)
        )
        repo.upsert_document_bundle(
            *make_bundle(
                doc_id="doc-multi",
                project="12345.001",
                building="Blok A - Blok C - West Wing",
                phase="Uitvoering",
                dominant_dim_offset=0,
            )
        )
        q = EncodedQuery(dense_vec=make_dense_vec(0), sparse_weights={100: 1.0})
        assert [r.parent_chunk.document_id for r in repo.search_parents(q, project="Alpha")] == [
            "doc-a"
        ]
        assert [r.parent_chunk.document_id for r in repo.search_parents(q, building="Blok C")] == [
            "doc-multi"
        ]
        assert [
            r.parent_chunk.document_id for r in repo.search_parents(q, building="West Wing")
        ] == ["doc-multi"]
        assert repo.search_parents(q, project="Alpha", building="Blok C") == []

    def test_stores_child_text_and_supports_inspection_iterators(
        self, repo: LocalHybridRepository
    ) -> None:
        doc, parents, children, batch = make_bundle(
            doc_id="doc-insp", num_parents=1, children_per_parent=2, dominant_dim_offset=3
        )
        repo.upsert_document_bundle(doc, parents, children, batch)

        q = EncodedQuery(dense_vec=make_dense_vec(3), sparse_weights={103: 1.0})
        results, child_hits = repo.search_parents_with_stats(q)
        assert child_hits == 2
        assert len(results) == 1
        assert results[0].matched_child_text is not None
        assert results[0].matched_child_text.startswith("Child text ")
        assert results[0].retrieval_score == results[0].score

        doc_parents, doc_children = repo.get_document_chunks("doc-insp")
        assert len(doc_parents) == 1
        assert len(doc_children) == 2
        assert all("text" in ch for ch in doc_children)
        assert len(list(repo.iter_documents())) == 1


class TestQdrantServerModeAndMigration:
    def test_server_url_mode_uses_grpc_and_creates_payload_indexes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        init_kwargs: dict[str, object] = {}
        indexed_fields: list[tuple[str, str]] = []

        class _FakeServerClient:
            def __init__(self, **kwargs: object) -> None:
                init_kwargs.update(kwargs)

            def collection_exists(self, name: str) -> bool:
                return False

            def create_collection(self, *args: object, **kwargs: object) -> None:
                pass

            def create_payload_index(
                self, collection_name: str, field_name: str, field_schema: object
            ) -> None:
                indexed_fields.append((collection_name, field_name))

            def close(self) -> None:
                pass

        monkeypatch.setattr("storage.qdrant.QdrantClient", _FakeServerClient)

        with LocalHybridRepository(url="http://localhost:6333", api_key="secret-key") as repo:
            assert repo.is_server_mode is True
            assert repo.url == "http://localhost:6333"
            assert repo.path is None

        assert init_kwargs["url"] == "http://localhost:6333"
        assert init_kwargs["api_key"] == "secret-key"
        assert init_kwargs["prefer_grpc"] is True
        assert set(indexed_fields) == {
            ("documents", "document_id"),
            ("parent_chunks", "document_id"),
            ("child_chunks", "project"),
            ("child_chunks", "building"),
            ("child_chunks", "phase"),
            ("child_chunks", "document_id"),
        }

    def test_server_mode_unreachable_raises_clear_connection_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _BrokenClient:
            def __init__(self, **kwargs: object) -> None:
                pass

            def collection_exists(self, name: str) -> bool:
                raise RuntimeError("Connection refused")

        monkeypatch.setattr("storage.qdrant.QdrantClient", _BrokenClient)
        with pytest.raises(ConnectionError, match="make qdrant-up"):
            LocalHybridRepository(url="http://localhost:6333")

    def test_settings_qdrant_url_and_cli_local_override(self) -> None:
        import argparse
        from pathlib import Path

        from config import Settings
        from scripts._cli import resolve_qdrant_target

        s_server = Settings(qdrant_url="http://localhost:6333", qdrant_api_key="tok")
        assert s_server.qdrant_url == "http://localhost:6333"
        assert s_server.qdrant_api_key == "tok"

        s_empty = Settings(qdrant_url="", qdrant_api_key="   ")
        assert s_empty.qdrant_url is None
        assert s_empty.qdrant_api_key is None

        args_default = argparse.Namespace(
            qdrant_url=None,
            qdrant_api_key=None,
            qdrant_path=Path("data/qdrant_poc"),
            local_qdrant=False,
        )
        url, key, path = resolve_qdrant_target(args_default, s_server)
        assert (url, key, path) == ("http://localhost:6333", "tok", Path("data/qdrant_poc"))

        args_local = argparse.Namespace(
            qdrant_url=None,
            qdrant_api_key=None,
            qdrant_path=Path("data/qdrant_poc"),
            local_qdrant=True,
        )
        url_l, key_l, path_l = resolve_qdrant_target(args_local, s_server)
        assert (url_l, key_l, path_l) == (None, None, Path("data/qdrant_poc"))

    def test_migrate_qdrant_round_trip_preserves_dense_sparse_and_vectorless_points(self) -> None:
        from qdrant_client import models

        from scripts.migrate_qdrant import migrate_qdrant_clients

        with (
            LocalHybridRepository(path=":memory:") as src_repo,
            LocalHybridRepository(path=":memory:") as dst_repo,
        ):
            doc, parents, children, batch = make_bundle(
                doc_id="doc-mig",
                num_parents=2,
                children_per_parent=2,
                project="06038.003",
                building="Blok A - Blok H",
                phase="Uitvoering",
                dominant_dim_offset=7,
            )
            src_repo.upsert_document_bundle(doc, parents, children, batch)

            summary = migrate_qdrant_clients(
                src_repo.client,
                dst_repo,
                batch_size=2,
                recreate=True,
            )
            assert summary["documents"] == {"source_count": 1, "migrated": 1, "target_count": 1}
            assert summary["parent_chunks"] == {"source_count": 2, "migrated": 2, "target_count": 2}
            assert summary["child_chunks"] == {"source_count": 4, "migrated": 4, "target_count": 4}

            # Verify vectorless collections (`documents` & `parent_chunks`) payloads match exactly
            assert list(dst_repo.iter_documents()) == list(src_repo.iter_documents())
            src_parents = sorted(src_repo.iter_parents(), key=lambda p: p.id)
            dst_parents = sorted(dst_repo.iter_parents(), key=lambda p: p.id)
            assert dst_parents == src_parents

            # Verify dense vectors + SparseVectors on `child_chunks` round-trip bit-for-bit
            src_pts, _ = src_repo.client.scroll(
                LocalHybridRepository.CHILDREN_COL,
                limit=10,
                with_payload=True,
                with_vectors=True,
            )
            dst_pts, _ = dst_repo.client.scroll(
                LocalHybridRepository.CHILDREN_COL,
                limit=10,
                with_payload=True,
                with_vectors=True,
            )
            src_by_id = {pt.id: pt for pt in src_pts}
            dst_by_id = {pt.id: pt for pt in dst_pts}
            assert set(src_by_id.keys()) == set(dst_by_id.keys())

            for pid, s_pt in src_by_id.items():
                d_pt = dst_by_id[pid]
                assert d_pt.payload == s_pt.payload
                assert isinstance(s_pt.vector, dict) and isinstance(d_pt.vector, dict)
                np.testing.assert_allclose(d_pt.vector["dense"], s_pt.vector["dense"], rtol=1e-6)
                s_sparse = s_pt.vector["sparse"]
                d_sparse = d_pt.vector["sparse"]
                assert isinstance(s_sparse, models.SparseVector)
                assert isinstance(d_sparse, models.SparseVector)
                assert d_sparse.indices == s_sparse.indices
                np.testing.assert_allclose(d_sparse.values, s_sparse.values, rtol=1e-6)

            # Verify filtered hybrid search works identically on the migrated target
            q = EncodedQuery(dense_vec=make_dense_vec(7), sparse_weights={107: 1.0})
            hits = dst_repo.search_parents(q, project="06038.003", building="Blok H")
            assert len(hits) >= 1
            assert hits[0].parent_chunk.document_id == "doc-mig"

            # Verify reset_collections wipes and recreates all 3 collections cleanly
            dst_repo.reset_collections()
            assert dst_repo.collection_counts() == {
                "documents": 0,
                "parent_chunks": 0,
                "child_chunks": 0,
            }
