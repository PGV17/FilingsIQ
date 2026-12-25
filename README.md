# FilingsIQ

FilingsIQ is an NSE corporate-announcements research system with event-driven ingestion, selective Gemini extraction, annual-report hybrid RAG, grounded chat, and watch-list alerts.

It is designed around free/local-friendly tools:

- **Kafka** for decoupled event processing, retries around slow workers, and dead-letter replay.
- **Redis** for shared Gemini/NSE rate limits, extraction locks, delayed retry scheduling, live status counters, and recent alerts.
- **SQLite + FTS5** as the source of truth for all NSE announcements, full-text search, orders, reports, watchlists, and alerts.
- **Gemini** only for selective/on-demand analysis, never as the database or calculator.
- **Local FastEmbed `BAAI/bge-small-en-v1.5` + ChromaDB + SQLite FTS5 + RRF** for annual-report retrieval.

> **Disclaimer:** FilingsIQ reports facts and clearly attributed analysis. It is informational only and is **not investment advice**. Always verify numbers against the original filing or annual report.

---

## Architecture

```text
NSE announcements (all types)
        │
        ▼
  watcher / ingest / backfill          (NSE client + local tags)
        │
        ▼
  Kafka: filings.discovered
        │
   ┌────┴──────────────────────────────┐
   ▼                                   ▼
 store worker                    pdf worker
 (SQLite metadata/FTS)          (download + extract text)
                                           │
                                           ▼
                              Kafka: filings.pdf.ready
                                           │
                                  ┌────────┴─────────┐
                                  ▼                  ▼
                            store worker       extract worker
                            (SQLite/FTS)       (only order candidates;
                                                Gemini structured extract)
                                                       │
                                                       ▼
                                             Kafka: filings.extracted
                                                       │
                                                       ▼
                                                store worker
                                                (orders + duplicate check)
                                                       │
                                                       ▼
                                              Kafka: orders.committed
                                                       │
                                                       ▼
                                                 alert worker
                                                 (watchlists + Redis)

Failures: retry worker drains Redis delayed retries back to Kafka;
exhausted events go to filings.dlq and can be replayed with `replay --dlq`.

Annual reports: your PDF/URL → local chunks → BGE embeddings → ChromaDB
                 + SQLite FTS5 → RRF hybrid search → grounded chat tools.
```

### Important properties

- **All NSE announcements are ingested.** Local category/keyword rules no longer discard announcements. They only add tags and set `is_order_candidate` for routing to automatic Gemini extraction. Obvious regulatory/legal notices using phrases like "orders passed" are not treated as commercial order candidates.
- **Daily announcements stay in SQLite/FTS5 only.** No embeddings or ChromaDB are used for daily filings.
- **Only `filingsiq/llm.py` talks to the Gemini SDK.** Other modules call `extract_json(...)` or `generate_answer(...)`.
- **Python performs retrieval and calculations.** Chat tools read SQLite/Chroma; the model chooses tools and explains results, but Python computes totals, averages, and citations.
- **The storage worker is the sole pipeline writer** for the event-driven pipeline. Other workers publish events rather than writing pipeline tables.
- **Every user-facing answer includes a not-investment-advice disclaimer.**

---

## Requirements

- Python **3.12** with [`uv`](https://docs.astral.sh/uv/)
- Docker Desktop/Engine with Docker Compose (for Kafka and Redis)
- Optional: a Gemini API key for automatic order extraction, on-demand filing analysis, and chat

---

## Quick start (local development)

```powershell
uv sync
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY (and any other desired options).

# Start Kafka on localhost:29092 and Redis on localhost:6379.
docker compose up -d
```

The SQLite schema is created/migrated automatically on first use (`data/filingsiq.sqlite3`).

### 1. Run one local event-driven pipeline

Keep these running in separate terminals (or use the Docker app profile below):

```powershell
# Terminal 1: continuously poll today's NSE announcements
uv run python -m filingsiq watch

# Terminal 2: SQLite/FTS writer
uv run python -m filingsiq worker store

# Terminal 3: PDF download and text extraction
uv run python -m filingsiq worker pdf

# Terminal 4: selective Gemini order extraction (order candidates only)
uv run python -m filingsiq worker extract

# Terminal 5: watchlist alerts
uv run python -m filingsiq worker alerts

# Terminal 6: delayed retry queue
uv run python -m filingsiq worker retry
```

Or publish a single day/historical range without the watcher:

```powershell
uv run python -m filingsiq ingest --date 24-12-2026 --limit 5
uv run python -m filingsiq backfill --from-date 01-12-2026 --to-date 24-12-2026 --dry-run
```

Useful checks:

```powershell
uv run python -m filingsiq status
uv run python -m filingsiq status --json
uv run python -m filingsiq qa --date 24-12-2026
uv run python -m filingsiq qa --date 24-12-2026 --json
uv run python -m filingsiq replay --dlq
```

`qa` reads SQLite facts only and does **not** call Gemini. Failed/skipped filings are reported neutrally.

### 2. Run the API and chat

```powershell
uv run python -m filingsiq api --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive OpenAPI page. Chat from the CLI too:

```powershell
uv run python -m filingsiq ask "Which companies announced orders this month and what is the total stated value?" --scope filings
uv run python -m filingsiq ask "What does the latest annual report say about margins?" --scope reports
```

Search and on-demand analysis:

```powershell
uv run python -m filingsiq search "highway tolling equipment" --limit 10
uv run python -m filingsiq analyze --seq-id 106885375
```

### 3. Annual-report hybrid RAG

The default local embedding model is `BAAI/bge-small-en-v1.5`. It is downloaded on first use by FastEmbed.

```powershell
# Local PDF
uv run python -m filingsiq report ingest `
  --symbol ACME --year FY2026 --pdf "C:\reports\ACME_FY2026.pdf" --title "Annual Report 2026"

# Or directly from a public URL
uv run python -m filingsiq report ingest --symbol ACME --year FY2026 --url "https://example.com/report.pdf"

uv run python -m filingsiq report list
uv run python -m filingsiq report search "export demand revenue" --symbol ACME --year FY2026
```

Reports are stored under `data/reports/`, indexed in SQLite FTS5 and persisted in ChromaDB at `data/chroma/`.

---

## Docker full-stack profile

Docker Compose can run Kafka, Redis, the API, watcher, and every worker together:

```powershell
Copy-Item .env.example .env   # once, add GEMINI_API_KEY
docker compose --profile app up -d --build
```

Observed local ports are bound to `127.0.0.1`:

- API: `http://127.0.0.1:8000`
- Kafka: `127.0.0.1:29092` (clients inside Compose use `kafka:9092`)
- Redis: `127.0.0.1:6379` (clients inside Compose use `redis://redis:6379/0`)

Infrastructure-only local development still works with:

```powershell
docker compose up -d
```

The app services persist data in the `app_data` Docker volume and override Kafka/Redis addresses for the container network. The first report embedding call also downloads the BGE model into the container’s cache.

---

## CLI reference

| Command | Purpose |
|---|---|
| `ingest --date DD-MM-YYYY [--limit N] [--symbol SYM] [--force] [--dry-run]` | Publish one day's announcements to Kafka |
| `backfill --from-date ... --to-date ... [--limit N] [--symbol SYM] [--force] [--dry-run]` | Publish a historical NSE date range |
| `watch [--interval SECONDS] [--iterations N]` | Continuously poll today's NSE announcements and publish unseen filings |
| `worker pdf` | Consume `filings.discovered`, download/extract PDFs, publish `filings.pdf.ready` |
| `worker extract` | Consume `filings.pdf.ready` for order candidates and call Gemini extraction |
| `worker store` | Single SQLite/FTS writer; consumes discovered/ready/extracted/failed events and emits `orders.committed` |
| `worker alerts` | Consume `orders.committed`, evaluate watchlists, write alerts |
| `worker retry` | Drain due Redis retry entries back to Kafka |
| `status [--json]` | Show DB counts, Kafka configuration, Redis status and alerts |
| `replay --dlq [--limit N]` | Republish dead-letter events to their original topics |
| `qa --date DD-MM-YYYY [--json]` | Daily QA facts over all announcements (no Gemini) |
| `api [--host ...] [--port ...]` | Run FastAPI |
| `ask "question" --scope filings\|reports\|combined` | Grounded CLI chat with citations |
| `search "query" [--symbol] [--from-date] [--to-date]` | SQLite FTS5 search over all filings |
| `analyze --seq-id SEQ` | On-demand general analysis of one filing |
| `report ingest --symbol ... --year ... (--pdf PATH \| --url URL)` | Download/parse/chunk/embed an annual report |
| `report search "query" [--symbol] [--year] [--top-k N]` | Hybrid Chroma + FTS5 + RRF report search |
| `report list` | List indexed annual reports |
| `watchlist list\|add\|delete` | Manage watchlists from CLI |
| `legacy-day ...` | Run the old sequential order-only pipeline (kept for comparison) |

The old invocation `uv run python -m filingsiq --date 11-12-2026` still runs the legacy sequential pipeline.

---

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` and `/health` | Service and database health |
| `GET` | `/pipeline/status` | SQLite counts plus Redis live status/retry count |
| `GET` | `/filings/search?q=...&symbol=...&from_date=...&to_date=...&limit=...` | FTS5 search across all announcements |
| `GET` | `/filings/{seq_id}` | Filing detail, extracted order, and analysis |
| `POST` | `/filings/{seq_id}/analyze` | On-demand filing analysis through Gemini |
| `GET` | `/orders?symbol=...&from_date=...&to_date=...&min_value_inr_cr=...` | Stored order candidates/orders |
| `POST` | `/orders/summary` | Python-calculated order summary (`symbol`, dates, `min_value_inr_cr`) |
| `POST` | `/chat` | `{ "question": "...", "scope": "filings" \| "reports" \| "combined" }` |
| `GET` | `/reports` | List indexed annual reports |
| `POST` | `/reports/search` | Hybrid report search (`query`, optional `symbol`, `fiscal_year`, `top_k`) |
| `POST` | `/reports/ingest` | Ingest a report from `pdf_path` or `url` |
| `GET`/`POST` | `/watchlists` | List/create watchlists |
| `POST` | `/watchlists/{id}/items` | Add a symbol/value/keyword item |
| `DELETE` | `/watchlists/{id}` | Delete a watchlist |
| `GET` | `/alerts` | Recent alerts |
| `GET` | `/alerts/stream` | Server-Sent Events stream of new alerts |

Chat tool names include `search_filings`, `get_filing`, `order_summary`, `list_orders`, and `search_reports`. Tools are restricted by the selected scope; citations are returned as structured data.

---

## Event and storage reference

Kafka topics:

- `filings.discovered`
- `filings.pdf.ready`
- `filings.extracted`
- `filings.failed`
- `orders.committed`
- `filings.retry` (topic helper; due retries are scheduled in Redis and drained back to original topics)
- `filings.dlq`

Filing statuses: `new` (legacy/default), `discovered`, `downloaded`, terminal `indexed`/`done`/`skipped`, and retryable `failed`.

Local data layout:

```text
data/
  filingsiq.sqlite3     SQLite + FTS5 source of truth
  filings/<SYMBOL>/     downloaded announcement PDFs and extracted text
  reports/              annual-report PDFs/text
  chroma/               persistent ChromaDB collection
  fastembed_cache/      downloaded local BGE model files
  llm_cache/            Gemini JSON extraction cache
```

Redis keys use `REDIS_KEY_PREFIX` (default `filingsiq`) and cover shared rate limits, extraction locks, retry sorted set, live counters/status, and recent alerts.

---

## Tests

```powershell
uv run pytest -q
```

The suite covers:

- schema migration from the old Stage 4 schema;
- all-announcement SQLite/FTS storage, duplicate detection, watchlists/alerts;
- Redis-compatible rate limits, Lua scripts (via `fakeredis[lua]`), locks, retry scheduling, counters;
- worker handlers and Kafka/Redis event flow with fake brokers;
- ingestion publishing every announcement, tags, limits, terminal skipping;
- annual-report chunking, PDF extraction, ingestion, RRF retrieval, and real Chroma persistence;
- chat tool loop, Python-calculated summaries, scope restrictions, disclaimers, and API endpoints.

---

## Free deployment notes

A practical free-tier deployment has been verified conceptually around an Oracle Cloud **Always Free** ARM VM (`Ampere A1`, Ubuntu 24.04) using Docker Compose. Availability and resources can change, so check Oracle's current free-tier terms before relying on it.

1. Create the VM and allow only inbound `22`, `80`, and `443` in the cloud firewall/security list. Do **not** expose Kafka (`29092`), Redis (`6379`), or the API port directly to the internet; the Compose ports bind to loopback by default.
2. Install Docker Engine + Compose plugin, copy the repository, create `.env` with your Gemini key, and run:

   ```bash
   docker compose --profile app up -d --build
   ```

3. Put Caddy or another reverse proxy in front of `127.0.0.1:8000` for HTTPS. The API currently has no authentication layer, so add Caddy `basic_auth`, Cloudflare Access, or keep it behind a VPN before making it public.
4. Schedule backups of `app_data` (or at minimum a consistent SQLite backup via `sqlite3 ... ".backup ..."`, plus `data/reports` and `data/chroma`) to Cloudflare R2 using `rclone` or `restic`. Keep secrets out of backups where practical.
5. Watch disk/RAM for Kafka and Chroma; start with a single broker (as in `docker-compose.yml`) and one worker per role. Scale workers only after checking Kafka partitions and SQLite write contention.

The first Docker build/download and the first FastEmbed run are the slowest steps; later restarts are much faster.

---

## Configuration

See `.env.example` for all supported variables. Key groups:

- **Gemini:** `GEMINI_API_KEY`, `EXTRACTION_MODEL`, `QA_MODEL`, `LLM_REQUESTS_PER_MINUTE`, `LLM_MAX_TOOL_ITERATIONS`, retries/backoff/timeout.
- **Kafka/Redis:** `KAFKA_BOOTSTRAP_SERVERS`, `KAFKA_CLIENT_ID`, `KAFKA_PARTITIONS`, `REDIS_URL`, `REDIS_KEY_PREFIX`.
- **Pipeline:** `WATCH_INTERVAL_SECONDS`, `NSE_REQUESTS_PER_MINUTE`, `EXTRACTION_LOCK_TTL_SECONDS`, `RETRY_MAX_ATTEMPTS`, `RETRY_BASE_SECONDS`.
- **Reports:** `EMBEDDING_MODEL`, retrieval candidate counts, `RETRIEVAL_TOP_K`, `RRF_K`, `REPORT_CHUNK_SIZE`, `REPORT_CHUNK_OVERLAP`.
- **Order routing:** pipe-separated `ORDER_DESC_CATEGORIES` and `ORDER_KEYWORDS`.

**Secrets:** `.env` is ignored by git and must never be committed. Copy `.env.example` to `.env` locally or on the server.

**Free-tier privacy:** Gemini's free tier may use submitted inputs to improve Google's products. Only public filings/reports should be sent to the model. Do not send private or personal data.

---

## Limitations / operational notes

- NSE endpoints are undocumented and can change or throttle requests; the client handles browser headers, cookie refresh, pacing, and retries, but outages still surface clearly.
- Order candidate routing is local and intentionally recall-oriented; Gemini decides whether a candidate is a real commercial order, and `needs_review` flags are retained for inspection.
- Scanned filings use direct PDF input for Gemini extraction; local report PDFs rely on PyMuPDF/pdfplumber text extraction.
- No order value is estimated or fabricated. Missing fields remain `null`/`<not stated>`.
- The legacy sequential order-only pipeline can be removed after the event-driven path has been in use for a while.
