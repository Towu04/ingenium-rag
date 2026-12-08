# Final Testing & Batch Generation Guide

Step-by-step runbook for feeding a batch of test questions into the RAG pipeline and exporting **generated text answers + retrieved chunks** (ready for RAGAS or custom evaluation scripts).

---

## 1. One-Time Environment & Index Setup

Run these commands from the repository root:

```bash
# 1. Create & activate virtual environment (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 2. Install dependencies & pre-download BGE-M3 retrieval/reranker models (~2.2 GB cached once)
make install
make download-models

# 3. Copy .env template
cp .env.example .env
```

### Connect to the Vector Index (No SharePoint Login Required)
**Recommended (Docker Qdrant Server):** Start the local Docker Qdrant server, set `QDRANT_URL=http://localhost:6333` in `.env`, and (if starting from a shared local `data/qdrant_poc/` folder) migrate it once with zero re-embedding:

```bash
make qdrant-up
make qdrant-migrate             # optional: copies data/qdrant_poc -> http://localhost:6333
make inspect
```

*(Embedded fallback: if you don't use Docker, unzip the shared `data/qdrant_poc/` folder, leave `QDRANT_URL` unset in `.env` — or pass `LOCAL=1` — and run `make inspect`.)*

You should see the indexed document, parent chunk, and child chunk counts printed in < 1 second.

---

## 2. Configure Your LLM Backend (Hosted Agent API or Local Ollama)

During evaluation, the RAG pipeline keeps `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` warm in memory (~1.7 GB RSS).

### Option A — Hosted Chat / Agent API (Ingenium Wonka Chat) — *Recommended on Laptops*
Running generation via Ingenium's Wonka Chat API uses **zero local GPU/RAM** for the LLM:

1. Sign in to `https://ingenium.wonka.chat`, create a dedicated RAG agent (disable built-in web search/connectors so it answers strictly from our retrieved chunks), and generate your personal API key in the UI.
2. Add the endpoint and key to `.env` (gitignored):
   ```dotenv
   LLM_BASE_URL=https://ingenium.wonka.chat/api/agents/v1
   LLM_API_KEY=your-api-key-here
   LLM_SEND_SYSTEM_PROMPT=false
   LLM_TEMPERATURE=
   ```
3. List your available agents to find the `AGENT_ID`:
   ```bash
   make check-llm
   ```
4. Set `LLM_MODEL=<AGENT_ID>` in `.env` and verify end-to-end auth + response:
   ```bash
   make check-llm PING=1
   ```

### Option B — Local Ollama (Laptop-Safe 3B–4B Model)
Running an **8B** local LLM alongside BGE-M3 + Reranker pushes total memory past 8–10 GB and can crash laptops. Use a 3B–4B quantized model (~2.0–2.6 GB RAM):

```bash
ollama pull qwen2.5:3b
# or: ollama pull qwen3:4b
```

Edit `.env` and set:

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:3b
```

Verify with `make check-llm PING=1`. *(If you leave `LLM_BASE_URL` and `LLM_MODEL` unset, the pipeline still runs end-to-end using the deterministic `ExtractiveStubLLM`.)*

---

## 3. Smoke-Test a Single Question First

Before running your full question list, verify retrieval + local LLM generation on one query:

```bash
make query Q="Wat zijn de eisen voor brandwerende deuren?"
```

---

## 4. Run Your Batch of Questions (Answers + Retrieved Chunks)

### Accepted Input Formats (`DATASET=...`)
`make eval` accepts **`.json`**, **`.csv`**, or **`.txt`**. Only the question text is required (`project`, `building`, `phase`, and `expected_sources` are all optional):

**Option A — Plain `.txt` (`data/questions.txt`, one question per line):**
```text
Wat zijn de brandveiligheidseisen voor industriële gebouwen volgens bijlage 6?
What are the thermal comfort simulation results with and without solar screens?
```

**Option B — `.json` (`data/questions.json`, list of objects or list of strings):**
```json
[
  {
    "question": "Wat zijn de brandveiligheidseisen voor industriële gebouwen volgens bijlage 6?",
    "project": "12345.001"
  },
  {
    "question": "What are the thermal comfort simulation results with and without solar screens?"
  }
]
```

**Option C — `.csv` (`data/questions.csv`, must have a `question` header column):**
```csv
question,project,building,phase
"Wat zijn de eisen voor brandwerende deuren?",,,
```

### Run the Batch Command

```bash
# Default (top 5 chunks per question -> saves to data/eval_results.json)
make eval DATASET=data/questions.json

# Laptop-friendly tip: TOP_K=3 sends 3 parent chunks (~3k tokens instead of ~5k) to your 4B LLM,
# cutting LLM prompt memory & generation time roughly in half:
make eval DATASET=data/questions.json OUT=data/my_rag_outputs.json TOP_K=3
```

---

## 5. Output Format (`data/eval_results.json`)

The output file is a JSON array with one entry per question containing the **question**, **generated text answer**, **`retrieved_contexts` (`list[str]`, directly compatible with RAGAS)**, and full chunk metadata (`retrieved_chunks` + `citations`):

```json
[
  {
    "question": "Wat zijn de eisen voor brandwerende deuren?",
    "answer": "Brandwerende deuren dienen te voldoen aan EI1 30 volgens sectie 4.2 [1].",
    "retrieved_contexts": [
      "### 4.2 Brandwerende deuren\nOp iedere bouwlaag wordt de verbinding verzekerd door een zelfsluitende brandwerende deur EI1 30..."
    ],
    "retrieved_chunks": [
      {
        "parent_id": "doc1:p0",
        "document_id": "doc1",
        "source_path": "General/05_Uitvoering/Brandpreventieverslag.pdf",
        "project": "12345.001",
        "buildings": ["Blok A"],
        "phase": "Uitvoering",
        "page_numbers": [5],
        "section_header": "4.2 Brandwerende deuren",
        "score": 0.9412,
        "matched_child_text": "zelfsluitende brandwerende deur EI1 30...",
        "text": "### 4.2 Brandwerende deuren\nOp iedere bouwlaag..."
      }
    ],
    "citations": [
      {
        "document_id": "doc1",
        "source_path": "General/05_Uitvoering/Brandpreventieverslag.pdf",
        "page_numbers": [5],
        "section_header": "4.2 Brandwerende deuren"
      }
    ],
    "retrieved_parent_ids": ["doc1:p0"],
    "citation_precision": null,
    "source_recall": null
  }
]
```

### Loading Directly into Python / RAGAS
```python
import json
from pathlib import Path

rows = json.loads(Path("data/eval_results.json").read_text(encoding="utf-8"))
# Ready for RAGAS Dataset.from_list(...)
ragas_records = [
    {
        "user_input": r["question"],
        "response": r["answer"],
        "retrieved_contexts": r["retrieved_contexts"],
    }
    for r in rows
]
```

---

## 6. Common Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| **Laptop runs out of RAM / crashes with local LLM** | Use a 3B–4B Q4 model (`qwen2.5:3b` or `qwen3:4b`), pass `TOP_K=3` to `make eval`, and close heavy browser tabs/apps while running. If running on CPU-only Windows/Linux without GPU, add `DEVICE=cpu` in `.env`. |
| **`Local Qdrant storage is locked by another process`** | Embedded Qdrant allows one process at a time. Stop any running `make api`, `make demo`, or other CLI terminal using `data/qdrant_poc` and retry. |
| **`Connection refused` on `localhost:11434`** | Start Ollama first (`ollama serve` or open the Ollama desktop app) and verify `ollama list` shows the exact `LLM_MODEL` name in `.env`. |
| **Only want retrieved chunks (no LLM call at all)** | Run `make batch-query QUESTIONS=data/questions.txt OUT=data/exports/chunks_only.json`. |
