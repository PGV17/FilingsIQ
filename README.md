# FilingsIQ

Turn NSE India corporate filings into structured, evidence-linked data and grounded financial analysis. The project is being built in ten verified stages using free tools: Gemini's free tier, local embeddings, SQLite, and a local vector store.

> **Status:** Stage 2 of 10 complete. The repository currently contains the NSE ingestion, filtering, PDF cache, and text-extraction foundation. The API, LLM extraction, database, and annual-report RAG stages are not implemented yet.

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

## Order-filter configuration

`ORDER_DESC_CATEGORIES` and `ORDER_KEYWORDS` in `.env` are pipe-separated. Pipe separators allow category names to contain commas.

The default keyword set intentionally follows the project specification. NSE text containing general phrases such as `in order to`, or regulatory/tribunal `order` notices, may be retained until the filtering rules are refined.

## Current limitations

- NSE endpoints are undocumented and may change without notice.
- Filtering is keyword/category-based; LLM extraction comes in a later stage.
- No database, API, tests, or annual-report ingestion are present yet.
- The default keyword `order` can retain regulatory/tribunal orders and generic phrases such as `in order to`.
- This project reports facts and analysis, not investment advice.

## Free-tier privacy notice

Gemini's free tier may use submitted inputs to improve Google's products. Only public filings should be sent to the model. Never send private or personal data.

## Roadmap

1. Configuration, NSE client, filtering — complete
2. PDF storage and text extraction — complete
3. Gemini extraction and SQLite storage
4. Pipeline CLI
5. Daily filing QA without RAG
6. FastAPI and unified chatbot API
7. Annual-report download, parsing, and chunking
8. Hybrid annual-report retrieval
9. Report QA and cross-source analysis
10. Tests, evaluations, and full documentation
