"""Zero-re-embedding migration tool: embedded local Qdrant (`path`) -> Qdrant server (`url`)."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from rich.table import Table

from config import get_settings
from scripts._cli import (
    CLIError,
    PipelineProgress,
    add_common_args,
    build_parser,
    format_duration,
    out_console,
    run_cli,
    setup_cli_logging,
)
from storage import LocalHybridRepository

COLLECTIONS = (
    LocalHybridRepository.DOCS_COL,
    LocalHybridRepository.PARENTS_COL,
    LocalHybridRepository.CHILDREN_COL,
)


def _record_to_point(record: Any) -> models.PointStruct:
    """Convert a scrolled Qdrant `Record` (dense, sparse, or vectorless) into a `PointStruct`."""
    vector = record.vector if record.vector is not None else {}
    return models.PointStruct(
        id=record.id,
        vector=vector,
        payload=record.payload or {},
    )


def migrate_qdrant_clients(
    source: QdrantClient,
    target: LocalHybridRepository,
    *,
    batch_size: int = 128,
    recreate: bool = False,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, dict[str, int]]:
    """Copy all points (`documents`, `parent_chunks`, `child_chunks`) from `source` into `target`.

    Preserves exact point IDs, payloads, dense vectors, and `SparseVector`s with zero re-embedding.
    Returns per-collection `{source_count, migrated, target_count}` stats.
    """
    if recreate:
        target.reset_collections()

    summary: dict[str, dict[str, int]] = {}
    for col in COLLECTIONS:
        if not source.collection_exists(col):
            summary[col] = {
                "source_count": 0,
                "migrated": 0,
                "target_count": target.client.count(col).count,
            }
            continue

        src_count = source.count(col).count
        migrated = 0
        if on_progress and src_count:
            on_progress("bar_start", 0, src_count, f"Migrating {col}")

        offset: Any = None
        while True:
            records, offset = source.scroll(
                collection_name=col,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if records:
                points = [_record_to_point(rec) for rec in records]
                target.client.upsert(collection_name=col, points=points)
                migrated += len(points)
                if on_progress and src_count:
                    on_progress("bar_advance", migrated, src_count, f"{migrated:,}/{src_count:,}")
            if offset is None:
                break

        if on_progress and src_count:
            on_progress("bar_done", src_count, src_count, f"Migrating {col}")

        tgt_count = target.client.count(col).count
        summary[col] = {
            "source_count": src_count,
            "migrated": migrated,
            "target_count": tgt_count,
        }
    return summary


def _main() -> None:
    settings = get_settings()
    parser = build_parser(
        "Migrate existing embedded local Qdrant collections to a Docker/Cloud Qdrant server without re-embedding.",
        epilog=(
            "Examples:\n"
            "  make qdrant-migrate                                        # data/qdrant_poc -> http://localhost:6333\n"
            "  make qdrant-migrate QDRANT_PATH=data/qdrant_06038_003      # migrate 06038.003 index\n"
            "  python scripts/migrate_qdrant.py --source-path data/qdrant_poc --target-url http://localhost:6333 --recreate"
        ),
    )
    parser.add_argument(
        "--source-path",
        type=Path,
        default=settings.qdrant_path,
        help=f"Source embedded local Qdrant directory (default: {settings.qdrant_path}).",
    )
    parser.add_argument(
        "--target-url",
        type=str,
        default=settings.qdrant_url or "http://localhost:6333",
        help="Target Qdrant server URL (default: QDRANT_URL from .env or http://localhost:6333).",
    )
    parser.add_argument(
        "--target-api-key",
        type=str,
        default=settings.qdrant_api_key,
        help="Optional target Qdrant API key (defaults to QDRANT_API_KEY in .env).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Points per scroll/upsert batch (default: 128; safe for gRPC message limits).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate target collections before migrating.",
    )
    add_common_args(parser, include_qdrant=False)
    args = parser.parse_args()
    setup_cli_logging(verbose=args.verbose, quiet=args.quiet, json_mode=args.as_json)

    if not args.source_path.exists():
        raise CLIError(f"Source local Qdrant directory not found: '{args.source_path}'.")

    t0 = time.perf_counter()
    source_client = QdrantClient(path=str(args.source_path))
    try:
        with (
            LocalHybridRepository(
                url=args.target_url,
                api_key=args.target_api_key,
            ) as target_repo,
            PipelineProgress(quiet=args.quiet, json_mode=args.as_json) as prog,
        ):
            summary = migrate_qdrant_clients(
                source_client,
                target_repo,
                batch_size=max(1, args.batch_size),
                recreate=args.recreate,
                on_progress=prog,
            )
    finally:
        source_client.close()

    elapsed = time.perf_counter() - t0
    mismatches = [
        col
        for col, st in summary.items()
        if (
            st["target_count"] != st["source_count"]
            if args.recreate
            else st["migrated"] != st["source_count"]
        )
    ]

    if args.as_json:
        sys.stdout.write(
            json.dumps(
                {
                    "source_path": str(args.source_path),
                    "target_url": args.target_url,
                    "recreate": args.recreate,
                    "elapsed_seconds": round(elapsed, 2),
                    "collections": summary,
                    "ok": not mismatches,
                },
                indent=2,
            )
            + "\n"
        )
        if mismatches:
            raise SystemExit(1)
        return

    tbl = Table(
        title=f"Qdrant Migration Complete ({format_duration(elapsed)})",
        header_style="bold cyan",
    )
    tbl.add_column("Collection", style="cyan")
    tbl.add_column("Source", justify="right")
    tbl.add_column("Migrated", justify="right", style="green")
    tbl.add_column("Target Total", justify="right", style="bold green")
    tbl.add_column("Status", justify="center")
    for col, st in summary.items():
        ok = (
            st["target_count"] == st["source_count"]
            if args.recreate
            else st["migrated"] == st["source_count"]
        )
        tbl.add_row(
            col,
            f"{st['source_count']:,}",
            f"{st['migrated']:,}",
            f"{st['target_count']:,}",
            "[bold green]OK[/bold green]" if ok else "[bold red]MISMATCH[/bold red]",
        )
    out_console.print(tbl)
    out_console.print(f"[dim]Source: {args.source_path} -> Target: {args.target_url}[/dim]")
    if mismatches:
        raise CLIError(f"Point count mismatch in collection(s): {', '.join(mismatches)}")


def main() -> None:
    run_cli(_main)


if __name__ == "__main__":
    main()
