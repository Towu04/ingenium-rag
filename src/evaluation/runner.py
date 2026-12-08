"""Dataset evaluation runner (depends on `domain` only — decoupled from API & concrete pipeline)."""

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from domain import Answer
from evaluation.metrics import citation_precision, source_recall

ProgressCallback = Callable[[str, int, int, str], None]


class AnswerRunner(Protocol):
    """Minimal protocol satisfied by `RAGPipeline` and test doubles."""

    def run(
        self,
        query: str,
        *,
        top_k: int | None = None,
        project: str | None = None,
        building: str | None = None,
        phase: str | None = None,
    ) -> Answer: ...


def load_eval_rows(dataset_path: Path | str) -> list[dict[str, Any]]:
    """Load evaluation questions from `.json` (dicts or strings), `.csv`, or `.txt`."""
    path = Path(dataset_path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("Evaluation JSON must contain a list of question strings or objects.")
        rows: list[dict[str, Any]] = []
        for item in data:
            if isinstance(item, str) and item.strip():
                rows.append({"question": item.strip()})
            elif isinstance(item, dict) and str(item.get("question") or "").strip():
                rows.append(item)
        return rows
    if suffix == ".csv":
        with path.open(encoding="utf-8") as fh:
            return [row for row in csv.DictReader(fh) if str(row.get("question") or "").strip()]
    if suffix == ".txt":
        return [
            {"question": line.strip()}
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    raise ValueError(f"Unsupported evaluation dataset format: {path.suffix}")


def run_evaluation(
    runner: AnswerRunner,
    rows: list[dict[str, Any]],
    *,
    top_k: int = 5,
    on_progress: ProgressCallback | None = None,
) -> list[dict[str, Any]]:
    """Run each evaluation question and compute citation precision and source recall."""
    outputs: list[dict[str, Any]] = []
    total = len(rows)
    if on_progress and total:
        on_progress("bar_start", 0, total, "Evaluating questions")
    for idx, row in enumerate(rows, start=1):
        question = str(row["question"])
        answer = runner.run(
            question,
            top_k=top_k,
            project=row.get("project") or None,
            building=row.get("building") or None,
            phase=row.get("phase") or None,
        )
        actual_sources = {c.source_path for c in answer.citations}
        expected_raw = row.get("expected_sources") or []
        if isinstance(expected_raw, str):
            expected_sources = {s.strip() for s in expected_raw.split(";") if s.strip()}
        else:
            expected_sources = {str(s) for s in expected_raw}

        outputs.append(
            {
                "question": question,
                "answer": answer.text,
                "retrieved_contexts": [r.parent_chunk.text for r in answer.retrieved_results],
                "retrieved_chunks": [
                    {
                        "parent_id": r.parent_chunk.id,
                        "document_id": r.parent_chunk.document_id,
                        "source_path": r.parent_chunk.metadata.source_path,
                        "project": r.parent_chunk.metadata.project,
                        "buildings": list(r.parent_chunk.metadata.buildings),
                        "phase": r.parent_chunk.metadata.phase,
                        "page_numbers": list(r.parent_chunk.page_numbers),
                        "section_header": r.parent_chunk.section_header,
                        "score": round(float(r.score), 4),
                        "matched_child_text": r.matched_child_text,
                        "text": r.parent_chunk.text,
                    }
                    for r in answer.retrieved_results
                ],
                "citations": [c.model_dump(mode="json") for c in answer.citations],
                "retrieved_parent_ids": [r.parent_chunk.id for r in answer.retrieved_results],
                "citation_precision": (
                    citation_precision(expected_sources, actual_sources)
                    if expected_sources
                    else None
                ),
                "source_recall": (
                    source_recall(expected_sources, actual_sources) if expected_sources else None
                ),
            }
        )
        if on_progress:
            on_progress("bar_advance", idx, total, question[:48])
    if on_progress and total:
        on_progress("bar_done", total, total, "Evaluating questions")
    return outputs
