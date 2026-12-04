# RAG Document Assistant

A full-stack web application that lets you upload PDF documents and ask natural-language questions about their content. Answers are generated using **Retrieval-Augmented Generation (RAG)**: relevant chunks are retrieved via semantic search over vector embeddings, then passed as grounded context to an LLM, which answers strictly based on the retrieved content and cites its sources.

The project provides two interfaces backed by the same core RAG pipeline:
- **React + FastAPI web app** - modern dark-themed SPA supporting multi-document uploads, per-document or cross-document filtering, and Markdown answers with expandable source citations.
- **Streamlit app** - lightweight single-script UI for quick local prototyping.

## Features

- **Multi-PDF ingestion** - upload multiple PDFs through the UI; text is extracted page by page, cleaned, and split into overlapping word chunks to preserve context across boundaries.
- **Document switching & cross-document search** - filter questions to a specific uploaded PDF or query across all stored documents simultaneously. Previously ingested documents persist in Supabase and are automatically loaded on startup.
- **Semantic search** - chunks are embedded using `sentence-transformers` (`intfloat/multilingual-e5-small` with `query:` / `passage:` prefixes) and stored in Supabase (`pgvector`), enabling similarity-based retrieval instead of keyword matching.
- **Grounded answer generation** - retrieved chunks are passed to a Groq-hosted LLM (`openai/gpt-oss-120b` by default), instructed to answer strictly from the provided context, cite sources inline `(filename, p. N)`, and indicate when no answer is found.
- **Source attribution** - every response includes collapsible source chips showing the document name, page number, and cosine similarity score.
- **Re-ingestion safe** - re-uploading a PDF with an existing filename atomically replaces its previous chunks in Supabase without duplicating data or affecting other documents.

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, `react-markdown` |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Alternative UI | Streamlit |
| PDF Parsing | `pypdf` |
| Embeddings | `sentence-transformers` (`intfloat/multilingual-e5-small`) |
| Vector Store | Supabase (`pgvector`) |
| LLM | Groq API (`openai/gpt-oss-120b`) |
| Testing | `pytest`, `pytest-mock` |

## Project Structure

```text
.
├── main.py                 # FastAPI backend (/documents, /ask)
├── app.py                  # Streamlit UI (alternative interface)
├── ingest.py               # PDF parsing, chunking, embedding, and storage
├── rag.py                  # Retrieval + grounded LLM answer generation
├── embedders.py            # SentenceTransformer embedding wrapper (E5 prefixes)
├── stores.py               # Supabase pgvector storage, RPC search, and retries
├── llm.py                  # Groq chat completions client
├── utils.py                # Overlapping word-based text chunker
├── frontend/               # React + Vite SPA
│   └── src/
│       ├── App.jsx         # Document state, active source filter, layout
│       ├── UploadForm.jsx  # PDF file uploader with status feedback
│       ├── Chat.jsx        # Conversational Q&A interface
│       ├── Sources.jsx     # Collapsible source & similarity chips
│       ├── api.js          # Fetch client for FastAPI endpoints
│       ├── App.css         # Component styles
│       └── index.css       # Theme variables and base styles
├── tests/
│   ├── __init__.py
│   ├── test_ingest.py      # Unit tests for ingestion pipeline
│   ├── test_rag.py         # Unit tests for retrieval and answer generation
│   └── test_utils.py       # Unit tests for text chunking
├── requirements.txt
└── .env                    # Environment variables (not committed)
```

## How It Works

1. **Ingestion (`ingest.py`)**: A PDF is parsed page by page (`pypdf`), null bytes are stripped, and text is split into overlapping chunks (`utils.py`, default `chunk_size=150`, `overlap=30`). Each chunk is embedded (`embedders.py`) and inserted into Supabase (`stores.py`), replacing any older chunks with the same filename.
2. **Retrieval (`rag.py`)**: The user's question is embedded with a `query:` prefix and matched against stored vectors via the Supabase `match_documents` RPC function, optionally filtered by `source` filename.
3. **Generation (`rag.py`, `llm.py`)**: Top matching chunks are formatted with `[Source: filename, page N]` headers and sent to the Groq LLM with a strict grounding system prompt.

## Setup

### Prerequisites

- **Python 3.10+** and **Node.js 18+**
- A [Supabase](https://supabase.com/) project with:
  - The `pgvector` extension enabled
  - A `documents` table (`id`, `content`, `metadata` JSONB, `embedding` vector)
  - A `match_documents(query_embedding, match_threshold, match_count, filter_source)` RPC function
- A [Groq API](https://groq.com/) key

### 1. Backend Installation

```bash
git clone https://github.com/Hanna-hk/RAG-Document-Assistant.git
cd RAG-Document-Assistant
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
SUPABASE_URL=your-supabase-project-url
SUPABASE_KEY=your-supabase-service-or-anon-key
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-120b
```

### 2. Frontend Installation

```bash
cd frontend
npm install
```

## Running the Application

### Option A: React + FastAPI (Recommended)

Start the FastAPI backend on port `8000`:

```bash
uvicorn main:app --reload
```

In a second terminal, start the Vite dev server on port `5173`:

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser, upload one or more PDFs, and ask questions.

### Option B: Streamlit UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/documents` | Returns a sorted list of distinct ingested PDF filenames. |
| `POST` | `/documents` | Accepts `multipart/form-data` (`file`), ingests the PDF, and returns `{ "filename", "chunks" }`. |
| `POST` | `/ask` | Accepts `{ "question": str, "source": str \| null }` and returns `{ "answer", "sources" }`. |

## Testing

Core backend modules (chunking, ingestion, retrieval, and answer generation) are covered by unit tests with external services mocked:

```bash
pytest
```

## Author

Hanna Krechyk