# Financial Insights Dashboard

An AI-powered business strategy analyst that reads dense financial PDFs (10-K filings, earnings reports) and answers plain-English questions with **page-cited, grounded answers** — built on a table-aware hybrid RAG (Retrieval-Augmented Generation) pipeline.

> Upload a 10-K. Ask "What's revenue of Tesla in 2024 ? " Get an answer that reads like a CFO wrote it — with the exact page number for every claim.

## Why this project exists

Finance teams spend hours manually digging through 30–100 page filings to answer questions like *"Why did operating costs spike in Q3?"* Most RAG tutorials skip the hardest part of financial documents entirely: **tables**. Naive PDF-to-text extraction interleaves table cells with surrounding paragraphs and scrambles multi-column data into unusable noise. This project solves that specifically, and enforces a strict rule end-to-end: **every claim must be traceable to an exact source page**, or the system says it doesn't know — it never fabricates figures.

## How it works

```
PDF upload
   │
   ▼
Table-aware parser (pdfplumber)      — extracts text & tables separately, per page
   │
   ▼
Page-aware chunker (LangChain)       — splits into ~1000-char chunks, tags each with its real page number
   │
   ▼
Hybrid index (ChromaDB + BM25)       — dense (semantic) + sparse (keyword) search, fused via Reciprocal Rank Fusion
   │
   ▼
FastAPI /query endpoint              — retrieves top-k relevant chunks for a question
   │
   ▼
Gemini 3.6 Flash                     — synthesizes a cited answer under a "CFO advisor" system prompt
   │
   ▼
Structured JSON response             — answer + source chunks with page numbers
```

### Why hybrid search, specifically

Vector (semantic) search alone is unreliable for exact financial figures — in embedding space, `$1.2B` and `$1.5B` sit close together, so a query for *Q3 2024 net profit* can easily surface Q2 2024 or full-year numbers instead. Keyword (BM25) search alone is unreliable for natural language — it nails the literal string `"Q3 2024"` but misses synonyms like *"earnings"* vs *"net income"*. This project runs both in parallel and merges the results with **Reciprocal Rank Fusion**, so a chunk has to rank well on *both* semantic relevance and exact keyword match to reach the top.

## Tech Stack

| Layer | Technology |
|---|---|
| PDF parsing | `pdfplumber` (table-aware, bounding-box filtering) |
| Chunking | LangChain `RecursiveCharacterTextSplitter`, page-scoped |
| Sparse retrieval | `BM25Retriever` (`langchain-community`) |
| Dense retrieval | `ChromaDB` + `HuggingFace all-MiniLM-L6-v2` (local, free) |
| Fusion | `EnsembleRetriever` (`langchain-classic`), RRF |
| Backend API | `FastAPI` |
| LLM | Google Gemini 3.6 Flash |
| Config | `python-dotenv` |

No OpenAI dependency anywhere in the stack — embeddings run locally, and Gemini's free tier handles generation.

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/upload` | `POST` | Upload a PDF + company metadata (name, ticker, year, quarter, doc type). Parses, chunks, and indexes it. |
| `/query` | `POST` | Ask a question. Returns a cited answer plus the source chunks (with page numbers) it was grounded in. |
| `/health` | `GET` | Service status and current indexed document count. |

## Getting Started

```bash
# 1. Install dependencies
pip install fastapi uvicorn pdfplumber langchain langchain-community \
    langchain-classic langchain-chroma langchain-huggingface \
    python-multipart python-dotenv google-genai

# 2. Add your API key
echo "GEMINI_API_KEY=your_key_here" > .env
# get a free key: https://aistudio.google.com/apikey

# 3. Run the server
uvicorn main:app --reload --port 8000

# 4. Open the interactive docs and test it
# http://localhost:8000/docs
```

**Example query:**
```json
POST /query
{
  "question": "What was Tesla's total revenue and operating income?",
  "top_k": 5
}
```
**Example response:**
```json
{
  "answer": "Total revenues were $97,690M (Page 53), with operating income of $7,076M (Page 53)...",
  "sources": [
    { "page_number": 53, "source_file": "tsla-20241231-gen.pdf", "content_preview": "..." }
  ]
}
```

## Project Status

**Built:**
- ✅ Table-aware PDF ingestion with accurate per-page metadata
- ✅ Hybrid search (BM25 + dense + RRF), persisted to disk across restarts
- ✅ FastAPI backend (`/upload`, `/query`, `/health`)
- ✅ Cited LLM answer generation via Gemini

**Not yet built:**
- ⬜ Streamlit frontend (currently API-only, tested via Swagger `/docs`)
- ⬜ Dockerization
- ⬜ Formal edge-case / hallucination-refusal test suite

## Notable engineering challenges solved

- **LangChain 1.0 restructuring** — `EnsembleRetriever` moved into a new `langchain-classic` package; resolved by tracing the import path rather than downgrading the stack.
- **Protobuf/ChromaDB version conflict** (`MessageFactory.GetPrototype` error) — resolved via a compatible `chromadb`/`protobuf` pairing.
- **Silent citation bug** — early chunking ran on the whole document at once, so a page marker could land in a *different* chunk than its data, making citations impossible. Fixed by restructuring ingestion to chunk **per page**.
- **Retrieval verification discipline** — before assuming a ranking bug, built a standalone diagnostic script to confirm the target data actually existed intact in the index, separating a data-loss hypothesis from a ranking hypothesis.
- **Provider-agnostic LLM layer** — swapped from Anthropic Claude to Google Gemini with a single-function change, keeping the rest of the architecture untouched.

## Roadmap

- Streamlit dashboard: file upload sidebar, chat-style query UI, expandable source citations, preset "Quick Audit" buttons
- Cross-encoder re-ranking on top of RRF fusion
- Docker Compose for one-command local deployment
- Formal hallucination-refusal test suite

---

*Built as a personal portfolio project to explore production-grade RAG system design for financial documents.*
