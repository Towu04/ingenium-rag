.DEFAULT_GOAL := help

# =============================================================================
# Toolchain & Environment
# =============================================================================
VENV_BIN := $(if $(wildcard .venv/bin/python),.venv/bin,$(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts,))
PYTHON   := $(if $(VENV_BIN),$(VENV_BIN)/python,python3)
PIP      := $(PYTHON) -m pip
RUFF     := $(if $(wildcard $(VENV_BIN)/ruff*),$(VENV_BIN)/ruff,ruff)

# Default to online so fresh machines download HF models on first run;
# override with `HF_HUB_OFFLINE=1` for strict offline execution.
HF_HUB_OFFLINE      ?= 0
HF_HUB_ETAG_TIMEOUT ?= 2

PY_ENV := PYTHONPATH=src:. HF_HUB_OFFLINE=$(HF_HUB_OFFLINE) HF_HUB_ETAG_TIMEOUT=$(HF_HUB_ETAG_TIMEOUT)
PYTEST := PYTHONPATH=src:. HF_HUB_OFFLINE=1 $(PYTHON) -m pytest

# =============================================================================
# Runtime Overrides (ingest / query / eval)
# =============================================================================
MODE           ?= etl
RAW_DIR        ?= data/raw
ETL_DIR        ?= data/processed
QDRANT_URL     ?=
QDRANT_PATH    ?= data/qdrant_poc
LOCAL          ?=
RECREATE       ?=
PREFIX         ?=
SITE           ?=
SITES_FILE     ?=
WORKERS        ?=
LIMIT          ?=
FORCE          ?=
Q              ?=
PROJECT        ?=
BUILDING       ?=
PHASE          ?=
RETRIEVAL_ONLY ?=
NO_RERANK      ?=
DEBUG          ?=
JSON           ?=
VERBOSE        ?=
QUIET          ?=
MIN_SCORE      ?=
DOC_ID         ?=
OUT            ?= data/exports
QUESTIONS      ?=
DATASET        ?=
SCENARIOS      ?=
AUTO           ?=
LIVE           ?=
LOW_MEMORY     ?=
PING           ?=

CLI_FLAGS    := $(if $(VERBOSE),--verbose,) $(if $(QUIET),--quiet,) $(if $(JSON),--json,)
QDRANT_FLAGS := --qdrant-path "$(QDRANT_PATH)" $(if $(QDRANT_URL),--qdrant-url "$(QDRANT_URL)",) $(if $(LOCAL),--local,)

.PHONY: help install download-models qdrant-up qdrant-down qdrant-migrate \
        test test-cov lint format check \
        ingest ingest-dry-run report query inspect export-chunks batch-query \
        eval demo check-llm list-models api clean reset-db

# =============================================================================
# Help & Setup
# =============================================================================
help: ##@Setup Show available make targets and usage examples
	@printf "\033[1mIngenium Parent-Child Hybrid RAG — Developer Commands\033[0m\n"
	@awk 'BEGIN {FS = ":.*?##@"; section = ""} \
		/^[a-zA-Z_-]+:.*?##@/ { \
			split($$2, parts, " "); \
			grp = parts[1]; \
			desc = substr($$2, length(grp) + 2); \
			if (grp != section) { \
				section = grp; \
				gsub(/_/, " ", grp); \
				printf "\n\033[1;33m%s\033[0m\n", grp; \
			} \
			printf "  \033[36m%-18s\033[0m %s\n", $$1, desc; \
		}' $(MAKEFILE_LIST)
	@printf "\n\033[1;33mExamples\033[0m\n"
	@echo "  make install && make download-models                       # first-time setup"
	@echo "  make qdrant-up && make inspect                             # start Docker Qdrant & check stats"
	@echo "  make check                                                 # lint + offline tests"
	@echo "  make check-llm PING=1                                      # verify LLM / Wonka API key"
	@echo "  make ingest MODE=sharepoint SITES_FILE=data/sharepoint_sites.tsv"
	@echo "  make demo                                                  # live stakeholder walkthrough"
	@echo "  make query Q='Wat zijn de eisen voor brandwerende deuren?' BUILDING='Blok A' DEBUG=1"
	@echo "  make eval DATASET=data/eval_questions.json TOP_K=3"

install: ##@Setup Install editable package with all extras (etl, rag, api, dev)
	$(PIP) install -e ".[all]"

download-models: ##@Setup Pre-download BGE-M3 embedder and reranker into HF cache
	$(PYTHON) -c "from huggingface_hub import snapshot_download; \
		snapshot_download('BAAI/bge-m3'); \
		snapshot_download('BAAI/bge-reranker-v2-m3')"

qdrant-up: ##@Setup Start Docker Qdrant server (:6333 REST/UI, :6334 gRPC)
	docker compose up -d
	@echo "Waiting for Qdrant at http://localhost:6333/readyz ..."
	@$(PYTHON) -c "import time, urllib.request; \
		[None for _ in range(30) if not (time.sleep(0.5) if _ else None) and (lambda: (urllib.request.urlopen('http://localhost:6333/readyz', timeout=2).status == 200))()]" 2>/dev/null || true
	@echo "Qdrant server ready: http://localhost:6333/dashboard"

qdrant-down: ##@Setup Stop Docker Qdrant server (preserves ./data/qdrant_server)
	docker compose down

qdrant-migrate: ##@Setup Migrate local Qdrant dir -> Docker server without re-embedding
	@set -- --source-path "$(QDRANT_PATH)" --target-url "$(if $(QDRANT_URL),$(QDRANT_URL),http://localhost:6333)"; \
	if [ -n "$(RECREATE)" ]; then set -- "$$@" --recreate; fi; \
	$(PY_ENV) $(PYTHON) scripts/migrate_qdrant.py "$$@" $(CLI_FLAGS)

# =============================================================================
# Ingestion & Diagnostics
# =============================================================================
ingest: ##@Ingestion_&_Diagnostics Run ETL + chunking + BGE-M3 indexing (MODE=etl|raw|sharepoint)
	@set -- --processed-dir "$(ETL_DIR)" $(QDRANT_FLAGS); \
	case "$(MODE)" in \
		sharepoint) \
			set -- "$$@" --from-sharepoint; \
			if [ -n "$(SITE)" ]; then set -- "$$@" --site "$(SITE)"; fi; \
			if [ -n "$(SITES_FILE)" ]; then set -- "$$@" --sites-file "$(SITES_FILE)"; fi; \
			if [ -n "$(PREFIX)" ]; then set -- "$$@" --folder-prefix "$(PREFIX)"; fi; \
			if [ -n "$(LIMIT)" ]; then set -- "$$@" --max-files "$(LIMIT)"; fi ;; \
		raw) \
			set -- "$$@" --raw-dir "$(RAW_DIR)" ;; \
		etl) \
			set -- "$$@" --etl-dir "$(ETL_DIR)" ;; \
		*) \
			echo "Error: Invalid MODE='$(MODE)'. Expected: etl, raw, or sharepoint."; exit 1 ;; \
	esac; \
	if [ -n "$(WORKERS)" ]; then set -- "$$@" --workers "$(WORKERS)"; fi; \
	if [ -n "$(FORCE)" ]; then set -- "$$@" --force; fi; \
	$(PY_ENV) $(PYTHON) scripts/ingest.py "$$@" $(CLI_FLAGS)

ingest-dry-run: ##@Ingestion_&_Diagnostics Preview file inventory & metadata without downloading (MODE=raw|sharepoint)
	@set -- --dry-run; \
	case "$(MODE)" in \
		sharepoint) \
			set -- "$$@" --from-sharepoint; \
			if [ -n "$(SITE)" ]; then set -- "$$@" --site "$(SITE)"; fi; \
			if [ -n "$(SITES_FILE)" ]; then set -- "$$@" --sites-file "$(SITES_FILE)"; fi; \
			if [ -n "$(PREFIX)" ]; then set -- "$$@" --folder-prefix "$(PREFIX)"; fi ;; \
		raw) \
			set -- "$$@" --raw-dir "$(RAW_DIR)" ;; \
		*) \
			echo "Error: Invalid MODE='$(MODE)'. Expected: raw or sharepoint."; exit 1 ;; \
	esac; \
	if [ -n "$(LIMIT)" ]; then set -- "$$@" --limit "$(LIMIT)"; fi; \
	$(PY_ENV) $(PYTHON) scripts/ingest.py "$$@" $(CLI_FLAGS)

report: ##@Ingestion_&_Diagnostics Print ETL KPI summary & limitations audit (LIMIT=20, 0=all)
	@set -- --report --processed-dir "$(ETL_DIR)"; \
	if [ -n "$(LIMIT)" ]; then set -- "$$@" --limit "$(LIMIT)"; fi; \
	$(PY_ENV) $(PYTHON) scripts/ingest.py "$$@" $(CLI_FLAGS)

# =============================================================================
# Query, Inspection & Evaluation
# =============================================================================
query: ##@Query,_Inspection_&_Evaluation Run hybrid search + rerank (Q="...", DEBUG=1, JSON=1)
	@if [ -z "$(Q)" ]; then \
		echo "Usage: make query Q=\"Your question here\" [PROJECT=...] [BUILDING=...] [PHASE=...] [DEBUG=1] [JSON=1] [VERBOSE=1] [MIN_SCORE=0.05] [RETRIEVAL_ONLY=1] [NO_RERANK=1]"; \
		exit 1; \
	fi
	@set -- $(QDRANT_FLAGS); \
	if [ -n "$(PROJECT)" ]; then set -- "$$@" --project "$(PROJECT)"; fi; \
	if [ -n "$(BUILDING)" ]; then set -- "$$@" --building "$(BUILDING)"; fi; \
	if [ -n "$(PHASE)" ]; then set -- "$$@" --phase "$(PHASE)"; fi; \
	if [ -n "$(MIN_SCORE)" ]; then set -- "$$@" --min-score "$(MIN_SCORE)"; fi; \
	if [ -n "$(RETRIEVAL_ONLY)" ]; then set -- "$$@" --retrieval-only; fi; \
	if [ -n "$(NO_RERANK)" ]; then set -- "$$@" --no-rerank; fi; \
	if [ -n "$(DEBUG)" ]; then set -- "$$@" --debug; fi; \
	$(PY_ENV) $(PYTHON) scripts/query.py "$$@" $(CLI_FLAGS) "$(Q)"

inspect: ##@Query,_Inspection_&_Evaluation Print Qdrant stats & metadata breakdown (optional DOC_ID=..., LOCAL=1)
	@set -- $(QDRANT_FLAGS) $(CLI_FLAGS) stats; \
	if [ -n "$(DOC_ID)" ]; then set -- "$$@" --doc-id "$(DOC_ID)"; fi; \
	$(PY_ENV) $(PYTHON) scripts/inspect_rag.py "$$@"

export-chunks: ##@Query,_Inspection_&_Evaluation Export parent & child chunks to JSONL (OUT=data/exports)
	@set -- $(QDRANT_FLAGS) $(CLI_FLAGS) export --out "$(OUT)"; \
	if [ -n "$(DOC_ID)" ]; then set -- "$$@" --doc-id "$(DOC_ID)"; fi; \
	$(PY_ENV) $(PYTHON) scripts/inspect_rag.py "$$@"

batch-query: ##@Query,_Inspection_&_Evaluation Run batch questions (.txt/.json) -> Markdown/JSON report
	@if [ -z "$(QUESTIONS)" ]; then \
		echo "Usage: make batch-query QUESTIONS=path/to/questions.txt [OUT=data/exports/batch_report.md]"; \
		exit 1; \
	fi
	@REPORT_OUT="$(if $(filter data/exports,$(OUT)),data/exports/batch_query_report.md,$(OUT))"; \
	$(PY_ENV) $(PYTHON) scripts/inspect_rag.py $(QDRANT_FLAGS) $(CLI_FLAGS) batch-query \
		--questions "$(QUESTIONS)" --out "$$REPORT_OUT"

eval: ##@Query,_Inspection_&_Evaluation Run batch RAG eval -> answers + chunks (DATASET=..., OUT=..., TOP_K=...)
	@if [ -z "$(DATASET)" ]; then \
		echo "Usage: make eval DATASET=path/to/questions.json|csv|txt [OUT=data/eval_results.json] [TOP_K=3]"; \
		exit 1; \
	fi
	@EVAL_OUT="$(if $(filter data/exports,$(OUT)),data/eval_results.json,$(OUT))"; \
	set -- --dataset "$(DATASET)" --out "$$EVAL_OUT" $(QDRANT_FLAGS); \
	if [ -n "$(TOP_K)" ]; then set -- "$$@" --top-k "$(TOP_K)"; fi; \
	$(PY_ENV) $(PYTHON) scripts/eval.py "$$@" $(CLI_FLAGS)

demo: ##@Query,_Inspection_&_Evaluation Run stakeholder live demo (SCENARIOS=..., AUTO=1, LIVE=1)
	@set -- $(QDRANT_FLAGS); \
	if [ -n "$(SCENARIOS)" ]; then set -- "$$@" --scenarios "$(SCENARIOS)"; fi; \
	if [ -n "$(MIN_SCORE)" ]; then set -- "$$@" --min-score "$(MIN_SCORE)"; fi; \
	if [ -n "$(AUTO)" ]; then set -- "$$@" --auto; fi; \
	if [ -n "$(LIVE)" ]; then set -- "$$@" --live; fi; \
	if [ -n "$(LOW_MEMORY)" ]; then set -- "$$@" --low-memory; fi; \
	if [ -n "$(VERBOSE)" ]; then set -- "$$@" --verbose; fi; \
	$(PY_ENV) $(PYTHON) scripts/demo.py "$$@"

check-llm: ##@Query,_Inspection_&_Evaluation Verify LLM API key, list models/agents, and test ping (PING=1)
	@set --; \
	if [ -n "$(PING)" ]; then set -- "$$@" --ping; fi; \
	$(PY_ENV) $(PYTHON) scripts/check_llm.py "$$@" $(CLI_FLAGS)

list-models: check-llm ##@Query,_Inspection_&_Evaluation List available models/agents from LLM_BASE_URL (/models)

api: ##@Query,_Inspection_&_Evaluation Start FastAPI server on http://127.0.0.1:8000 (/docs)
	$(PY_ENV) $(PYTHON) -m uvicorn api.app:app --reload --port 8000

# =============================================================================
# Quality & Maintenance
# =============================================================================
check: lint test ##@Quality_&_Maintenance Run ruff linter and offline pytest suite (pre-PR gate)

test: ##@Quality_&_Maintenance Run offline pytest suite (incl. AST architecture checks)
	$(PYTEST) tests/ -v --tb=short

test-cov: ##@Quality_&_Maintenance Run pytest with terminal coverage report
	$(PYTEST) tests/ -v --cov=src --cov-report=term-missing

lint: ##@Quality_&_Maintenance Run ruff linter across src/, scripts/, and tests/
	$(RUFF) check src/ scripts/ tests/

format: ##@Quality_&_Maintenance Auto-format and fix imports with ruff
	$(RUFF) format src/ scripts/ tests/
	$(RUFF) check --fix src/ scripts/ tests/

clean: ##@Quality_&_Maintenance Clear Python/pytest/ruff caches (preserves data/)
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist
	find . -maxdepth 4 -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	find . -maxdepth 3 -type d -name "*.egg-info" -not -path "./.venv/*" -exec rm -rf {} +

reset-db: ##@Quality_&_Maintenance Wipe Qdrant collections (server) or local storage after confirm
	@$(PY_ENV) $(PYTHON) -c '\
import shutil; from pathlib import Path; \
from config import get_settings; from storage import LocalHybridRepository; \
s = get_settings(); \
url = None if "$(LOCAL)" else ("$(QDRANT_URL)".strip() or s.qdrant_url); \
path = Path("$(QDRANT_PATH)") if "$(QDRANT_PATH)" else s.qdrant_path; \
target = f"Qdrant server collections at {url}" if url else f"local Qdrant directory {path}"; \
ans = input(f"Wipe {target}? [y/N] ").strip().lower(); \
exec("if ans != \"y\":\n    print(\"Aborted.\")\nelif url:\n    with LocalHybridRepository(url=url, api_key=s.qdrant_api_key) as r:\n        r.reset_collections()\n    print(f\"Reset collections on {url}.\")\nelse:\n    shutil.rmtree(path, ignore_errors=True)\n    print(f\"Removed {path}.\")")'