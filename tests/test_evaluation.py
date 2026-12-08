"""Unit tests for evaluation dataset loading and RAGAS-ready output formatting."""

import json
from pathlib import Path

import pytest

from domain import Answer, Citation, DocumentMetadata, ParentChunk, SearchResult
from evaluation import load_eval_rows, run_evaluation


class _StubAnswerRunner:
    def run(
        self,
        query: str,
        *,
        top_k: int | None = None,
        project: str | None = None,
        building: str | None = None,
        phase: str | None = None,
    ) -> Answer:
        meta = DocumentMetadata(
            source_path="General/05_Uitvoering/Brandpreventie.pdf",
            project=project or "12345.001",
            buildings=[building] if building else ["Blok A"],
            phase=phase or "Uitvoering",
        )
        parent = ParentChunk(
            id="doc1:p0",
            document_id="doc1",
            parent_index=0,
            text="Brandwerende deuren moeten EI1 30 halen.",
            page_numbers=[5],
            section_header="4.2 Deuren",
            metadata=meta,
        )
        hit = SearchResult(
            parent_chunk=parent,
            score=0.91234,
            matched_child_id="doc1:p0:c0",
            matched_child_text="EI1 30 halen.",
        )
        cit = Citation(
            document_id="doc1",
            source_path=meta.source_path,
            page_numbers=[5],
            section_header="4.2 Deuren",
        )
        return Answer(
            text=f"Antwoord op: {query} [1]",
            citations=[cit],
            retrieved_results=[hit],
        )


def test_load_eval_rows_supports_json_objects_strings_csv_and_txt(tmp_path: Path) -> None:
    json_objs = tmp_path / "objs.json"
    json_objs.write_text(
        json.dumps([{"question": "Q1?", "project": "12345.001"}, {"question": "  "}]),
        encoding="utf-8",
    )
    assert load_eval_rows(json_objs) == [{"question": "Q1?", "project": "12345.001"}]

    json_strs = tmp_path / "strs.json"
    json_strs.write_text(json.dumps(["First question?", "", "Second question?"]), encoding="utf-8")
    assert load_eval_rows(json_strs) == [
        {"question": "First question?"},
        {"question": "Second question?"},
    ]

    csv_file = tmp_path / "q.csv"
    csv_file.write_text("question,project\nWat is RWA?,12345.001\n,\n", encoding="utf-8")
    assert load_eval_rows(csv_file) == [{"question": "Wat is RWA?", "project": "12345.001"}]

    txt_file = tmp_path / "q.txt"
    txt_file.write_text("# comment\n\nQuestion A?\nQuestion B?\n", encoding="utf-8")
    assert load_eval_rows(txt_file) == [
        {"question": "Question A?"},
        {"question": "Question B?"},
    ]

    bad_ext = tmp_path / "q.yaml"
    bad_ext.write_text("question: test", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported evaluation dataset format"):
        load_eval_rows(bad_ext)


def test_run_evaluation_exports_answer_and_retrieved_chunks() -> None:
    rows = [{"question": "Welke brandweerstand hebben de deuren?", "building": "Blok B"}]
    outputs = run_evaluation(_StubAnswerRunner(), rows, top_k=3)

    assert len(outputs) == 1
    out = outputs[0]
    assert out["question"] == "Welke brandweerstand hebben de deuren?"
    assert "Antwoord op:" in out["answer"]
    assert out["retrieved_contexts"] == ["Brandwerende deuren moeten EI1 30 halen."]
    assert len(out["retrieved_chunks"]) == 1
    chunk = out["retrieved_chunks"][0]
    assert chunk["parent_id"] == "doc1:p0"
    assert chunk["source_path"] == "General/05_Uitvoering/Brandpreventie.pdf"
    assert chunk["buildings"] == ["Blok B"]
    assert chunk["page_numbers"] == [5]
    assert chunk["score"] == 0.9123
    assert chunk["text"] == "Brandwerende deuren moeten EI1 30 halen."
    assert out["retrieved_parent_ids"] == ["doc1:p0"]
    assert out["citation_precision"] is None
    assert out["source_recall"] is None
