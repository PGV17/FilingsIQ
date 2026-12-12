# FilingsIQ

Turn NSE India corporate filings into structured, evidence-linked data and grounded financial analysis. The project is being built in ten verified stages using free tools: Gemini's free tier, local embeddings, SQLite, and a local vector store.

> **Status:** Stage 3 of 10 complete. The repository now contains NSE ingestion, filtering, PDF caching, Gemini order extraction, and SQLite storage. The API and annual-report RAG stages are not implemented yet.

## Implemented so far

- Python 3.12 project managed with `uv`.
- Central configuration loaded from `.env`.
- NSE corporate-announcements client with:
  - browser `User-Agent` and cookie refresh on `401`/`403`;
  - strict `DD-MM-YYYY` date validation;
  - sequential requests, pacing, retries, and exponential backoff;
  - detection of NSE's unexpected JSON-object/no-data response;
  - IST timestamp parsing;
  - clear errors when the undocumented endpoint shape changes.
- Configurable order-related filtering by NSE `desc` category or `attchmntText` keyword.
- A diagnostic command that prints the day's distinct `desc` values and retained filings.
- Streamed, cached NSE attachment downloads under `data/filings/`.
- PDF validation by extension, `Content-Type`, size, and `%PDF` signature.
- PyMuPDF text extraction with pdfplumber fallback.
- Raw extracted text saved beside each PDF and scanned-PDF detection using a configurable minimum character count.
- Gemini structured extraction through `filingsiq/llm.py`:
  - JSON response schema validated with Pydantic;
  - one retry after invalid JSON;
  - configurable model, RPM limiter, timeout, and exponential backoff;
  - disk cache keyed by model, prompt, schema, and input;
  - approximate token logging and daily-quota detection;
  - direct PDF-byte input for scanned filings.
- SQLite source of truth for filings, raw filing text, FTS5 search, orders, and report placeholders.
- Deterministic literal-number validation, INR-crore conversion, review flags, and likely-duplicate detection.

## Setup

```powershell
uv venv --python 3.12
uv sync
Copy-Item .env.example .env
```

Stage 1 does not require a Gemini key. Add `GEMINI_API_KEY` to `.env` when the LLM stages are implemented.

## Verify Stage 1

```powershell
uv run python -m scripts.check_stage1 --date 11-12-2026
```

The output includes:

- number of announcements fetched;
- distinct `desc` values for the day;
- order-related filings retained after filtering;
- the matching category or keyword for each retained filing;
- a final `fetched / filtered / excluded` summary.

## Verify Stage 2

```powershell
uv run python -m scripts.check_stage2 --date 11-12-2026
```

The command fetches and filters the day's announcements, then downloads and extracts each retained attachment. It reports downloaded, cached, and failed PDFs plus extracted, scanned, and failed text results. Run it twice to verify that cached PDFs are not downloaded again.

## Verify Stage 3

Add your Gemini key to `.env`, then run:

```powershell
uv run python -m scripts.check_stage3 --date 11-12-2026 --limit 5
```

This fetches and filters announcements, processes PDFs, extracts structured orders, and stores them in `data/filingsiq.sqlite3`. It reports `is_order`, review flags, validation reasons, duplicate links, token counts, and SQLite/FTS5 counts. Running it again skips filings already marked `done`.

## Order-filter configuration

`ORDER_DESC_CATEGORIES` and `ORDER_KEYWORDS` in `.env` are pipe-separated. Pipe separators allow category names to contain commas.

The default keyword set intentionally follows the project specification. NSE text containing general phrases such as `in order to`, or regulatory/tribunal `order` notices, may be retained until the filtering rules are refined.

## TLS-inspection troubleshooting

If Python, curl, and Windows all report a self-signed certificate in NSE's chain, the network may be using a corporate TLS-inspection appliance. Do not disable certificate verification. Ask the network administrator for the trusted root certificate and point Python at it:

```powershell
$env:REQUESTS_CA_BUNDLE = 'C:\path\to\corporate-root.pem'
```

## Current limitations

- NSE endpoints are undocumented and may change without notice.
- Filtering is keyword/category-based and may retain false positives.
- Extraction quality varies by filing; `needs_review` and confidence flags are retained for inspection.
- The API, tests, and annual-report ingestion are not implemented yet.
- The default keyword `order` can retain regulatory/tribunal orders and generic phrases such as `in order to`.
- This project reports facts and analysis, not investment advice.

## Free-tier privacy notice

Gemini's free tier may use submitted inputs to improve Google's products. Only public filings should be sent to the model. Never send private or personal data.

## Roadmap

1. Configuration, NSE client, filtering — complete
2. PDF storage and text extraction — complete
3. Gemini extraction and SQLite storage — complete
4. Pipeline CLI
5. Daily filing QA without RAG
6. FastAPI and unified chatbot API
7. Annual-report download, parsing, and chunking
8. Hybrid annual-report retrieval
9. Report QA and cross-source analysis
10. Tests, evaluations, and full documentation
