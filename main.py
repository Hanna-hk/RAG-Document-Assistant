"""
FastAPI backend for the RAG Document Assistant.

Exposes endpoints for PDF ingestion, document listing, and grounded Q&A.
Core services are wired via dependency injection at startup so providers
(embedder, vector store, LLM) can be swapped or mocked without altering routes.
"""

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from embedders import SentenceTransformerEmbedder
from ingest import DocumentIngestor
from llm import create_llm_client
from rag import RagService
from stores import SupabaseVectorStore

load_dotenv()
logger = logging.getLogger(__name__)

# --- Configuration ---
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"application/pdf", "application/x-pdf"}
TOP_K = int(os.getenv("TOP_K", "5"))
# Minimum cosine similarity for a chunk to be used.
# Check changes with: python -m eval.run_eval_metrics
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.7"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

# --- Dependency Injection Setup ---
embedder = SentenceTransformerEmbedder()
store = SupabaseVectorStore(
    url=os.environ["SUPABASE_URL"],
    key=os.environ["SUPABASE_KEY"],
)
llm = create_llm_client()

ingestor = DocumentIngestor(
    embedder=embedder,
    store=store,
    chunk_size=150,
    overlap=30,
)
rag_service = RagService(
    embedder=embedder,
    store=store,
    llm=llm,
    top_k=TOP_K,
    threshold=SIMILARITY_THRESHOLD,
)

# --- FastAPI Application ---
app = FastAPI(
    title="RAG Document Assistant",
    description="Upload PDFs and ask grounded questions with page-level citations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / Response Schemas ---
class AskRequest(BaseModel):
    """Payload for submitting a grounded question against indexed documents."""

    question: str = Field(..., min_length=1, description="Natural language query.")
    source: Optional[str] = Field(
        default=None,
        description="Optional filename filter to restrict retrieval to one document.",
    )


class SourceItem(BaseModel):
    """Citation metadata for a single retrieved document chunk."""

    source: str
    page: int
    similarity: float


class AskResponse(BaseModel):
    """Generated answer paired with the supporting source chunks."""

    answer: str
    sources: list[SourceItem]


class UploadResponse(BaseModel):
    """Ingestion summary returned after indexing a PDF."""

    filename: str
    chunks: int


# --- API Endpoints ---
@app.get("/documents", response_model=list[str])
def list_documents() -> list[str]:
    """Return all unique document filenames currently indexed in pgvector."""
    try:
        return store.list_sources()
    except Exception as exc:
        logger.exception("Failed to fetch documents")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch documents. See the server log.",
        ) from exc


@app.post("/documents", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Validate, parse, chunk, embed, and store an uploaded PDF document."""
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are supported.",
        )

    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported media type: {file.content_type}. Expected application/pdf.",
        )

    # Read one byte past the limit to detect oversized uploads without loading unbounded data.
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )

    try:
        # Embedding is CPU-bound and blocking: keep it off the async event loop.
        num_chunks = await run_in_threadpool(ingestor.ingest_bytes, content, filename)
    except ValueError as exc:
        # Raised when pypdf finds no extractable text (e.g., scanned PDF).
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed. See the server log.",
        ) from exc

    return UploadResponse(filename=filename, chunks=num_chunks)


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    """Retrieve relevant chunks and generate a grounded answer with citations."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be empty.",
        )

    try:
        answer, matches = rag_service.answer(question, source=payload.source)
        sources = [
            SourceItem(
                source=m["metadata"]["source"],
                page=m["metadata"].get("page", 0),
                similarity=m["similarity"],
            )
            for m in matches
        ]
        return AskResponse(answer=answer, sources=sources)
    except Exception as exc:
        logger.exception("Failed to generate answer")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate answer. See the server log.",
        ) from exc