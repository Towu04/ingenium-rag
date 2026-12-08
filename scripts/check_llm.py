"""Verify OpenAI-compatible LLM connectivity (Ollama / vLLM / Hosted Agent APIs like Wonka)."""

import json
import sys
import time

from rich.panel import Panel
from rich.table import Table

from config import get_settings
from generation.generator import OpenAICompatibleLLM
from scripts._cli import (
    CLIError,
    add_common_args,
    build_parser,
    err_console,
    out_console,
    print_kv_table,
    run_cli,
    setup_cli_logging,
)


def _main() -> None:
    settings = get_settings()
    parser = build_parser(
        "Check OpenAI-compatible LLM connectivity, list available models/agents, and optionally ping.",
        epilog=(
            "Examples:\n"
            "  make check-llm                     # list models/agents from LLM_BASE_URL\n"
            "  make check-llm PING=1              # also send a 1-line test completion to LLM_MODEL\n"
            "  make check-llm JSON=1              # machine-readable JSON output"
        ),
    )
    parser.add_argument(
        "--ping",
        action="store_true",
        help="Send a short test completion to `LLM_MODEL` to verify end-to-end generation.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Reply with 'OK' and nothing else.",
        help="Prompt text used with --ping.",
    )
    add_common_args(parser, include_qdrant=False)
    args = parser.parse_args()
    setup_cli_logging(verbose=args.verbose, quiet=args.quiet, json_mode=args.as_json)

    if not settings.llm_base_url:
        if args.as_json:
            sys.stdout.write(
                json.dumps({"configured": False, "mode": "ExtractiveStubLLM"}, indent=2) + "\n"
            )
            return
        out_console.print(
            Panel(
                "No external LLM configured (`LLM_BASE_URL` is unset in `.env`).\n"
                "The pipeline is currently running in [bold cyan]ExtractiveStubLLM[/bold cyan] mode.\n\n"
                "To connect a hosted agent API (e.g. Wonka Chat) or local Ollama, set in `.env`:\n"
                "  [bold]LLM_BASE_URL[/bold]=https://your-host/api/agents/v1\n"
                "  [bold]LLM_MODEL[/bold]=<AGENT_ID_OR_MODEL>\n"
                "  [bold]LLM_API_KEY[/bold]=<YOUR_API_KEY>",
                title="LLM Configuration",
                border_style="yellow",
            )
        )
        return

    client = OpenAICompatibleLLM(
        base_url=settings.llm_base_url,
        model=settings.llm_model or "",
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout,
        send_system_prompt=settings.llm_send_system_prompt,
    )

    t0 = time.perf_counter()
    models = client.list_models()
    list_elapsed = time.perf_counter() - t0

    ping_reply: str | None = None
    ping_elapsed: float | None = None
    if args.ping:
        if not settings.llm_model:
            raise CLIError("Cannot run --ping because `LLM_MODEL` is not set in `.env`.")
        t1 = time.perf_counter()
        ping_reply = client.complete("You are a concise assistant.", args.prompt)
        ping_elapsed = time.perf_counter() - t1

    if args.as_json:
        sys.stdout.write(
            json.dumps(
                {
                    "configured": True,
                    "models_endpoint": client.models_endpoint,
                    "completions_endpoint": client.endpoint,
                    "configured_model": settings.llm_model,
                    "send_system_prompt": settings.llm_send_system_prompt,
                    "temperature": settings.llm_temperature,
                    "list_elapsed_seconds": round(list_elapsed, 2),
                    "models": models,
                    "ping_reply": ping_reply,
                    "ping_elapsed_seconds": (
                        round(ping_elapsed, 2) if ping_elapsed is not None else None
                    ),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        return

    print_kv_table(
        "LLM Connection",
        [
            ("Base URL", settings.llm_base_url),
            ("Configured model", settings.llm_model or "[dim](not set)[/dim]"),
            ("API key", "[green]configured[/green]" if settings.llm_api_key else "[dim]none[/dim]"),
            ("Send system role", str(settings.llm_send_system_prompt)),
            (
                "Temperature",
                str(settings.llm_temperature)
                if settings.llm_temperature is not None
                else "[dim](omitted / agent default)[/dim]",
            ),
            ("Models fetched", f"{len(models)} in {list_elapsed:.2f}s"),
        ],
    )

    if models:
        out_console.print()
        tbl = Table(title="Available Models / Agents", header_style="bold cyan")
        tbl.add_column("ID", style="cyan", no_wrap=True)
        tbl.add_column("Name / Owner", no_wrap=True, overflow="ellipsis", max_width=36)
        tbl.add_column("Active", justify="center", no_wrap=True)
        for item in models:
            mid = str(item.get("id") or item.get("model") or "-")
            desc = str(item.get("name") or item.get("owned_by") or item.get("object") or "-")
            active = "[bold green]✓[/bold green]" if settings.llm_model == mid else "[dim]-[/dim]"
            tbl.add_row(mid, desc, active)
        out_console.print(tbl)
    else:
        err_console.print("[yellow]No models returned by /models endpoint.[/yellow]")

    if ping_reply is not None and ping_elapsed is not None:
        out_console.print()
        out_console.print(
            Panel(
                ping_reply,
                title=f"Ping Response ({settings.llm_model} · {ping_elapsed:.2f}s)",
                border_style="green",
            )
        )


def main() -> None:
    run_cli(_main)


if __name__ == "__main__":
    main()
