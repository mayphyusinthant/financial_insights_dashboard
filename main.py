"""
main.py — Phase 4: FastAPI backend for the Financial Insights Dashboard.

Endpoints:
  POST /upload  -> accepts a PDF, parses + chunks it, indexes into Chroma + BM25
  POST /query   -> accepts a question, retrieves context, asks Gemini to answer
                   with citations, returns a structured JSON response.

Requires:
  pip install fastapi uvicorn python-multipart python-dotenv google-genai

Environment:
  Create a .env file with:
    GEMINI_API_KEY=AIza...
"""

import os
import shutil
import tempfile
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

from ingestion import process_and_chunk_pdf, save_chunks_to_json
from hybrid_search import HybridSearchEngine

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL = "gemini-3.6-flash"  # swap other LLM models here


app = FastAPI(title="Financial Insights Dashboard API")

# Single shared search engine instance across requests
search_engine = HybridSearchEngine()

SYSTEM_PROMPT = """You are an expert CFO/Business Strategy Advisor. Analyze the \
retrieved context to identify revenue drivers, margin bottlenecks, and rising \
costs. For every claim, cite the page number in this exact format: (Page N). \
Only use facts present in the provided context — if the context does not \
contain the answer, say so explicitly rather than guessing. Do not invent \
figures, page numbers, or company names that are not in the context."""


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class SourceChunk(BaseModel):
    page_number: Optional[int] = None
    source_file: Optional[str] = None
    content_preview: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    company_name: str = Form(...),
    ticker: str = Form(""),
    year: int = Form(...),
    quarter: str = Form("FY"),
    document_type: str = Form("10-K"),
):
    """Accepts a PDF, parses it (page-aware chunking), and indexes it."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save upload to a temp file since pdfplumber needs a path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        metadata = {
            "company_name": company_name,
            "ticker": ticker,
            "year": year,
            "quarter": quarter,
            "document_type": document_type,
            "source_file": file.filename,
        }

        # from ingestion file 
        chunks = process_and_chunk_pdf(tmp_path, metadata)
        search_engine.index_documents(chunks)

        return {
            "status": "success",
            "filename": file.filename,
            "chunks_indexed": len(chunks),
        }
    finally:
        os.remove(tmp_path)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Retrieves relevant chunks and asks the LLM to synthesize a cited answer."""
    if search_engine.bm25_retriever is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload a PDF via /upload first.",
        )

    retrieved = search_engine.search(request.question, top_k=request.top_k)

    if not retrieved:
        return QueryResponse(
            answer="No relevant information was found in the indexed documents.",
            sources=[],
        )

    context_blocks = []
    sources = []
    for i, doc in enumerate(retrieved, start=1):
        page = doc.metadata.get("page_number", "unknown")
        src = doc.metadata.get("source_file", "unknown")
        context_blocks.append(f"[Chunk {i} | Page {page} | {src}]\n{doc.page_content}")
        sources.append(
            SourceChunk(
                page_number=doc.metadata.get("page_number"),
                source_file=src,
                content_preview=doc.page_content[:300],
            )
        )

    context_text = "\n\n---\n\n".join(context_blocks)

    answer_text = call_llm(request.question, context_text)

    return QueryResponse(answer=answer_text, sources=sources)


def call_llm(question: str, context: str) -> str:
    """Calls Gemini with the retrieved context and returns the synthesized answer."""
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY not set. Add it to your .env file.",
        )

    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)

    user_message = f"""Context from financial filing:

{context}

---

Question: {question}"""

    response = client.models.generate_content(
        model=LLM_MODEL,
        config={"system_instruction": SYSTEM_PROMPT},
        contents=user_message,
    )
    return response.text


@app.get("/health")
async def health():
    return {"status": "ok", "documents_indexed": len(search_engine.all_documents)}


# =====================================================================
# NOTE — swapping to a local LLM (Ollama) instead of Gemini:
# Replace call_llm() body with something like:
#
#   import requests
#   resp = requests.post("http://localhost:11434/api/generate", json={
#       "model": "llama3",
#       "prompt": f"{SYSTEM_PROMPT}\n\n{user_message}",
#       "stream": False,
#   })
#   return resp.json()["response"]
#
# Run with: uvicorn main:app --reload --port 8000
# =====================================================================