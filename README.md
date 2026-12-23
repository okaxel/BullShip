# 🐂BullShip🚢 — The Generator

> **LangGraph Oriented Demo** — A slightly tongue-in-cheek AI service that generates plausible-sounding, buzzword-heavy excuses for IT helpdesk complaints.

## 1. Description of the Problem and the Selected Target

IT helpdesk teams frequently face repetitive, high-pressure user complaints where root-cause diagnostics are still ongoing—or where translating complex technical hiccups into stakeholder-friendly explanations takes valuable time.

**BullShip** addresses this problem with a humorous, production-patterned twist:
- **Primary Target — IT Helpdesk Excuse Generator:** Given an incoming user complaint, the service extracts key context (target audience, region, complaint summary, and follow-up edit intent), retrieves inspiration from a classic **BOFH (Bastard Operator From Hell)** excuse dataset stored in ChromaDB, combines it with simulated live telemetry, and runs an iterative draft-and-audit loop until the excuse meets a target buzzword/quality threshold.
- **Secondary Target — Random-Word Story Generator:** Alongside the excuse pipeline, the application includes a story-generation endpoint that composes short stories seeded from categorized random words (`STORY_CATEGORIES`) in the local dataset.
- **Practical Engineering Goal:** Demonstrate how to build a responsive, observable, and hardware-flexible LLM backend in Python that can run completely offline on CPU (via `llama.cpp` GGUF models or a dummy provider) as well as against cloud OpenAI-compatible APIs.

## 2. Architecture and Design Decisions

### System Architecture

```mermaid
flowchart TD
    UI["Static Frontend (static/)"] --> API["FastAPI App (prefix: /api)"]

    subgraph Routers["FastAPI Routers"]
        R_GEN["POST /api/generate (SSE)"]
        R_STATUS["GET /api/setup/status"]
        R_DL["POST /api/setup/download_model"]
        R_SET["POST /api/setup/set_model"]
        R_STORY["GET /api/story"]
        R_HEALTH["GET /api/health"]
    end

    API --> R_GEN
    API --> R_STATUS
    API --> R_DL
    API --> R_SET
    API --> R_STORY
    API --> R_HEALTH

    R_GEN --> EXEC["ThreadPoolExecutor (10 workers) + asyncio.Queue"]
    EXEC --> START_NODE(["START"])

    subgraph ParentGraph["LangGraph: BullShipState"]
        START_NODE --> CA["complaint_analyzer"]
        CA -->|"new complaint"| EV_SUB
        CA -->|"is_followup_edit"| REF["refiner"]

        subgraph EV_SUB["Subgraph: EvidenceSubgraphState"]
            ES(["START"]) --> RAG["bofh_rag"]
            ES --> GH["github_checker"]
            ES --> WX["weather_checker"]
            RAG --> CONS["consolidator"]
            GH --> CONS
            WX --> CONS
            CONS --> EE(["END"])
        end

        EV_SUB --> SYN["excuse_synthesizer"]
        SYN --> AUD["buzzword_auditor"]
        AUD -->|"feedback & revision_count < 2"| REF
        REF --> AUD
        AUD -->|"pass or revision_count >= 2"| FIN["finalize"]
        FIN --> END_NODE(["END"])
    end

    RAG --> CHROMA[("ChromaDB BOFH Store (./data/bofh)")]
    GH --> GH_API["GitHub Status API (fallback on error)"]
    WX --> WX_API["Open-Meteo API (fallback on error)"]
    R_STORY --> STORY_DATA[("Story Words JSON (./data/story)")]
    R_STATUS --> MM["ModelManager + ./data/BullShip.ini"]
    R_DL --> MM
    R_SET --> MM
    R_STORY --> MM
    CA -.-> MM
    SYN -.-> MM
    AUD -.-> MM
    REF -.-> MM
    MM --> CACHE[("GGUF & Embedding Cache (./model_cache)")]
```

### Component Summary

| Component | Source Module | Responsibility |
| :--- | :--- | :--- |
| **App Factory & Lifespan** | `app/bull_ship/app.py` | Configures CORS, mounts routers under `/api`, serves `static/` at `/`, and initializes `app.state.executor` (`ThreadPoolExecutor`, `max_workers=10`) and `app.state.graph` (`build_graph()`). |
| **Generate Router** | `app/bull_ship/routes/generate.py` | `POST /api/generate` streams custom LangGraph events (`stream_mode="custom"`) over SSE (`text/event-stream`). |
| **Setup Router** | `app/bull_ship/routes/setup.py` | `GET /api/setup/status`, `POST /api/setup/download_model`, and `POST /api/setup/set_model` for runtime diagnostics, cached GGUF downloads, and hot-swapping active providers. |
| **Story Router** | `app/bull_ship/routes/story.py` | `GET /api/story` samples one word per category (`adjective`, `noun`, `verb`) and invokes the active LLM via FastAPI `Depends(ModelManager.get_llm)`. |
| **Health Router** | `app/bull_ship/routes/health.py` | `GET /api/health` checks vector store count, story dataset completeness, and LLM provider readiness (returns `200` if any component is up, `503` otherwise). |
| **LangGraph Workflow** | `app/bull_ship/graph/provider.py`, `nodes.py`, `state.py`, `types.py` | Orchestrates `complaint_analyzer` (`IntentAnalysis`), parallel `evidence_subgraph` fan-out/fan-in (`bofh_rag`, `github_checker`, `weather_checker` → `consolidator`), `excuse_synthesizer`, `buzzword_auditor` (`AuditDecision` + `calculate_buzzword_density`), `refiner` (capped at `revision_count < 2`), and `finalize`. |
| **LLM Lifecycle** | `app/bull_ship/llm/manager.py`, `local.py` | Thread-safe `ModelManager` managing `dummy`, `online` (`ChatOpenAI` with `dummy` fallback), `local_smol`, and `local_qwen` (`ChatLlamaCpp`), persisted to `./data/BullShip.ini`. |
| **RAG & Embeddings** | `app/bull_ship/rag/store.py`, `embedding.py`, `endpoints.py`, `seed.py` | Seeds `./data/bofh/bofh.txt` into ChromaDB (`cosine` space) using cached CPU `sentence-transformers/all-MiniLM-L6-v2` embeddings. |
| **Telemetry & Scoring Tools** | `app/bull_ship/tools/` | `calculate_buzzword_density` (weighted index, target ≥ `5.0%`), `check_github_status` (5s timeout with fallback), and `check_local_weather_disruption` (5s timeout with fallback). |

### Key Design Decisions
- **Deterministic LangGraph nodes instead of model-bound LangChain tools (`bind_tools`):** The code never binds tools directly to the LLM at the LangChain level so the model cannot execute external calls without explicit orchestration control. All retrieval (BOFH vector search) and telemetry gathering steps are modeled as deterministic LangGraph nodes and subgraphs—preventing runaway tool loops, keeping execution auditable, and ensuring reliable behavior even with smaller local GGUF models (`local_smol`, `local_qwen`).
- **Streaming via `fetch()` SSE instead of `EventSource` (`POST /api/generate`):** Native browser `EventSource` only supports `GET` requests and cannot send custom JSON request bodies or headers. Using `fetch()` with a stream reader allows `/api/generate` to stay a standard `POST` endpoint accepting multi-turn `messages` while streaming real-time LangGraph progress events (`text/event-stream`).
- **Non-blocking execution (`ThreadPoolExecutor` + `asyncio.Queue`):** Blocking operations—such as synchronous `llama.cpp` inference, ChromaDB lookups, and Hugging Face Hub model downloads—are offloaded to `app.state.executor` (`max_workers=10`) so FastAPI's async event loop stays responsive for concurrent `/api/setup/status` checks and SSE streaming via `loop.call_soon_threadsafe`.
- **Hot-swappable LLM providers (`ModelManager`):** Supports switching at runtime between an offline `dummy` model, lightweight local GGUF models (`local_smol`, `local_qwen`), and cloud OpenAI-compatible endpoints (`online`, with automatic fallback to `dummy` on failure) without restarting the server. Loading a different local GGUF model frees the previous instance and invokes `gc.collect()` under a threading lock.
- **Explicit peer dependencies in `requirements.txt`:** `chromadb` and `sentence-transformers` are pinned explicitly alongside `fastapi`, `langgraph`, `llama_cpp_python`, and `pytest` for reproducible installation.

## 3. Functional Evaluation and Performance Test

### Functional Evaluation

#### Unit & Integration Tests (`pytest`)
Automated tests under `tests/` run completely offline—without downloading Hugging Face models, loading GGUF weights, modifying `data/BullShip.ini`, or calling external LLM APIs.

| Test Module | Coverage |
| :--- | :--- |
| `tests/conftest.py` | Adds repo root to `sys.path`; provides `mock_graph`, FastAPI `client` (with `build_graph` patched), `mock_config_set` (prevents writing to `data/BullShip.ini` and restores `ModelManager._active_provider`), and `mock_status_deps`. |
| `tests/test_setup_endpoints.py` | `GET /api/setup/status` (`200`, `timestamp`, `states`, `Active LLM model`, store/dataset/provider entries). `POST /api/setup/set_model` (`"dummy"` switch, `422` on invalid providers, `SetupResponse.error` on exception). `POST /api/setup/download_model` (cached skip, fresh download, error path). |
| `tests/test_generate_endpoint.py` | `POST /api/generate` mocks `app.state.graph.stream` to yield string and dict custom chunks, asserting `text/event-stream`, exact `data: ...\n\n` framing, `stream_mode="custom"` with `HumanMessage`, and `422` on empty/malformed payloads. |
| `tests/test_model_utils.py` | `get_model_path` verifies `ValueError` on unsupported models, `local_files_only=True` when cached in `FOLDER_MODEL_CACHE`, and `local_files_only=False` when missing. |

Verified run from the repo root (`pytest -v`): **15 passed in 0.17s** (≤ 0.01s per test).

#### 12-Item Mini Benchmark (`scripts/evaluate_and_load_test.py`)
Runs 12 diverse IT helpdesk scenarios (10 new complaints + 2 follow-up edit turns) through the real compiled LangGraph workflow, the real ChromaDB BOFH vector store (**483 excuses**, `all-MiniLM-L6-v2` CPU embeddings), and the real buzzword-density scorer (with offline telemetry mocks and a structured-output-capable dummy LLM adapter).

| Metric | Result |
| :--- | :--- |
| Total Cases | 12 (10 new complaints, 2 follow-up edits) |
| Success Rate | **100.0%** (12 / 12) |
| Avg Revision Loops | **0.33** (2 low-buzzword drafts + 2 follow-up edits triggered `refiner`) |
| Avg Buzzword Score | **100.0%** (formula `hits / words × 100 × 3.5` saturates rapidly on corporate prose) |
| Non-empty BOFH Retrieval | **100.0%** (10 / 10 new complaints) |
| Follow-up Route Accuracy | **100.0%** (2 / 2 skipped `evidence_subgraph` → `refiner` directly) |
| Single-Request Latency | `p50 = 17.8 ms`, `p95 = 20.0 ms`, `mean = 15.6 ms` (~`2.7 ms` for follow-ups) |

**Sample Input → Output:**

| Case | Input | Top BOFH Match | Output (Summary) |
| :--- | :--- | :--- | :--- |
| Boardroom Wi-Fi outage | "The boardroom Wi-Fi died 5 minutes before the Q4 executive briefing." | `Network failure -  call NBC` | "We are experiencing transient upstream infrastructure latency affecting pipeline propagation and service synchronization..." (`rev=0`, `buzz=100.0%`) |
| Printer jam | "The 3rd-floor printer keeps jamming and dropping payroll print jobs." | `the router thinks its a printer.` | "Thank you for your patience. We are actively resolving an upstream infrastructure synchronization and pipeline latency anomaly..." (`rev=1`, `buzz=100.0%`) |
| Follow-up: shorter/polite | "Make the previous excuse shorter and more polite for our VP." | *(skipped — follow-up edit)* | "Thank you for your patience. We are actively resolving an upstream infrastructure synchronization and pipeline latency anomaly..." (`rev=1`, `buzz=100.0%`) |

> **Runtime bugs surfaced during live evaluation** (worked around in `scripts/evaluate_and_load_test.py` without modifying production code):
> - `app/bull_ship/graph/nodes.py:49` invokes `@tool`-decorated `calculate_buzzword_density(draft)` directly instead of `.invoke({"text": draft})` (`TypeError: 'StructuredTool' object is not callable`).
> - `dummy` (`FakeListChatModel`) and `online` (`RunnableWithFallbacks` returned by `ModelManager._get_online_llm`) raise `NotImplementedError: with_structured_output is not implemented for this model.` inside `complaint_analyzer` and `buzzword_auditor`.
> - `app/bull_ship/routes/story.py:34` calls `write_prompt(random_words).from_messages()` instead of `.format_messages()` (`TypeError`).

### Performance & Latency Characteristics

#### 100-Request Async Load Test (`POST /api/generate`, Dummy Mode)
Executed via `httpx.AsyncClient` + `ASGITransport` against the real FastAPI app and lifespan (`ThreadPoolExecutor(max_workers=10)`), real ChromaDB BOFH vector search, and SSE streaming (1 warmup request discarded, telemetry HTTP calls mocked):

| Metric | Value |
| :--- | :--- |
| Total Requests | 100 |
| Concurrency | 10 |
| Success / Error Rate | 100 / 0 (**100.0% OK**) |
| Min Latency | 79.2 ms |
| Mean Latency | 194.8 ms |
| Median (p50) | **175.2 ms** |
| p95 Latency | **358.9 ms** |
| p99 Latency | 364.8 ms |
| Total Wall Time | 1.98 s |
| Throughput | **50.58 req/s** |
| Avg SSE Events / Request | 6.0 |

#### Real Local LLM Sample (`local_smol`, 5 Sequential Calls)
Measured single-completion latency on cached `SmolLM2-360M-Instruct-GGUF` (`q8_0`, CPU, `n_ctx=2048`, `n_threads=cpu_count - 1`) using `write_prompt(...).format_messages()`:

- Cold model load: **0.20 s**
- Single-call latency: `min = 1168 ms`, `mean = 5330 ms`, `p50 = 6501 ms`, `p95 = 7523 ms` (5/5 succeeded; output lengths 156–1186 chars).

#### Provider Trade-Offs

| Provider | Backend / Artifact | Approx. Size | Cold Start / Caching | Typical Latency & Trade-offs |
| :--- | :--- | :--- | :--- | :--- |
| `dummy` | `FakeListChatModel` | 0 MB | Instant (no disk/network I/O) | Sub-millisecond orchestration baseline; zero CPU/RAM overhead. |
| `local_smol` | `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` (`q8_0`) | ~386 MB | One-time download into `./model_cache`; `local_files_only=True` afterward | ~5.3 s mean per single CPU call; low RAM, weaker structured-output adherence. |
| `local_qwen` | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`q4_k_m`) | ~1120 MB | One-time download into `./model_cache`; `local_files_only=True` afterward | Higher RAM and slower CPU tokens than `local_smol`, stronger tone and instruction following. |
| `online` | OpenAI-compatible API (`ChatOpenAI`, `max_retries=1`, `timeout=15s`) | 0 MB local | Reuses client until `temperature` changes | Lowest host compute load; bounded by 15 s timeout and network latency. |

#### Main Bottleneck Identification
1. **Synchronous CPU-bound LLM inference saturates the shared `ThreadPoolExecutor(max_workers=10)`:** FastAPI + LangGraph + ChromaDB RAG + SSE streaming handles **50.58 req/s** (`175.2 ms` p50) in dummy mode, whereas a single `local_smol` CPU completion averages **5.33 s** (**~30× slower** than the entire dummy-mode graph). Because a single `POST /api/generate` call invokes 3–7 LLM steps (`complaint_analyzer`, `excuse_synthesizer`, `buzzword_auditor`, and up to 2 `refiner`/re-audit loops), real CPU-mode latency reaches tens of seconds per request—and 10 concurrent requests contend on the same CPU cores because each `ChatLlamaCpp` instance sets `n_threads = max(1, cpu_count - 1)`.
2. **RAG embedding contention under concurrency:** Single-request dummy-mode latency is `17.8 ms` (`p50`), rising ~10× to `175.2 ms` (`p50`) / `358.9 ms` (`p95`) at concurrency `10` due to CPU contention in synchronous `all-MiniLM-L6-v2` encoding inside worker threads.

#### Optimization Proposals
1. **Semantic / Prompt Caching for Repeated Complaints:** Cache normalized complaint intents and approved excuses (e.g., TTL cache keyed by query hash or ChromaDB cosine similarity `≥ 0.92`) so common outage spikes (VPN, Wi-Fi, SSO) bypass LLM synthesis and the audit loop entirely, dropping repeat latency from seconds to `< 20 ms`.
2. **Dedicated Inference Pool & Adaptive Audit Threshold:** Split blocking LLM inference out of the general I/O `ThreadPoolExecutor` into a bounded pool (1–2 concurrent local GGUF calls to eliminate `n_threads` CPU oversubscription), and adapt the revision budget under load (e.g., `revision_count < 1` when queue depth exceeds a threshold, plus calling `.with_structured_output()` before `.with_fallbacks()` on `online`) to reduce average LLM calls per request from 3–7 to 2–3.

To re-run the benchmark from the repository root:
```bash
python scripts/evaluate_and_load_test.py
```
*(Pass `--skip-real-llm` to skip the 5-request `local_smol` CPU sample.)*

## 4. Installation and Running Guide

### Prerequisites
- **Python >= 3.12**
- Internet access for initial `pip install` (and optional `online` provider / first-time GGUF or embedding download).

### 1. Create a Virtual Environment & Install Dependencies

**Linux / macOS:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables (`.env`)

Copy `.env.example` to `.env` if you plan to use the `online` provider (defaults already work without keys for `dummy` and local GGUF models):

**Linux / macOS:**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

Variables in [`.env.example`](.env.example):
- `ONLINE_API_BASE` — OpenAI-compatible base URL (default: `https://gen.pollinations.ai`)
- `ONLINE_API_KEY` — API key (default: `not-needed`)
- `ONLINE_MODEL_NAME` — Model identifier (default: `openai`)

### 3. Start the Server

**Recommended (seeds ChromaDB BOFH store & loads persisted provider from `./data/BullShip.ini`):**
```bash
python -m app.main
```

Once running:
- Web UI: `http://localhost:8000/`
- Interactive OpenAPI docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/health`

### 4. API Usage Examples (`curl`)

**Check status (`GET /api/setup/status`):**
```bash
curl -s http://localhost:8000/api/setup/status | python -m json.tool
```

**Download a local GGUF model (`POST /api/setup/download_model` — `model`: `"local_qwen"` | `"local_smol"`):**
```bash
curl -s -X POST http://localhost:8000/api/setup/download_model \
  -H "Content-Type: application/json" \
  -d '{"model": "local_smol"}'
```

**Switch the active LLM provider (`POST /api/setup/set_model` — `model`: `"online"` | `"dummy"` | `"local_qwen"` | `"local_smol"`):**
```bash
curl -s -X POST http://localhost:8000/api/setup/set_model \
  -H "Content-Type: application/json" \
  -d '{"model": "dummy"}'
```

**Generate an excuse via SSE (`POST /api/generate` — `messages`: non-empty `list[str]`):**
```bash
curl -N -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{"messages": ["The CI/CD pipeline timed out before the client demo."]}'
```

**Generate a random-word story (`GET /api/story`):**
```bash
curl -s http://localhost:8000/api/story | python -m json.tool
```

*(On Windows PowerShell, call `curl.exe` instead of the `curl` alias.)*

### 5. Run the Automated Test Suite

From the repository root (with `.venv` activated):
```bash
pytest -v
```

### 6. Docker (Optional)

```bash
docker compose up -d --build
```
The container exposes port `8000`, runs `python -m app.main`, and configures a Docker `HEALTHCHECK` against `http://localhost:8000/api/health`. Smoke-test scripts are provided in the repo:
- **Linux / macOS:** `./test_docker.sh`
- **Windows:** `.\test_docker.bat`

### Data Sources
- **BOFH Dataset:** https://gist.github.com/chuckwagoncomputing/ff980f81482b5894c824#file-excuses-txt
- **Random Words (`./data/story/`):** generated locally with an LLM.
