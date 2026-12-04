import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from embedders import SentenceTransformerEmbedder
from ingest import DocumentIngestor
from llm import GroqLLMClient
from rag import RagService
from stores import SupabaseVectorStore

load_dotenv()

app = FastAPI(title="RAG Document Assistant")

# Allow the React dev server (different port = different origin) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Built once at startup, same idea as @st.cache_resource
embedder = SentenceTransformerEmbedder()
store = SupabaseVectorStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
llm = GroqLLMClient(os.environ["GROQ_API_KEY"], os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
ingestor = DocumentIngestor(embedder, store, chunk_size=150, overlap=30)
rag = RagService(embedder, store, llm)


class AskRequest(BaseModel):
    question: str
    source: str | None = None


@app.post("/documents")
def upload_document(file: UploadFile = File(...)):
    try:
        count = ingestor.ingest(file.file, filename=file.filename)
    except ValueError as e:  # e.g. scanned PDF with no text
        raise HTTPException(status_code=400, detail=str(e))
    return {"filename": file.filename, "chunks": count}

@app.post("/ask")
def ask(request: AskRequest):
    answer, sources = rag.answer(request.question, source=request.source)
    return {"answer": answer, "sources": sources}

@app.get("/documents")
def list_documents():
    return {"documents": store.list_sources()}