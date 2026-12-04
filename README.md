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
│       ├── App.jsx         # Single-file UI: upload, document filter, chat & sources
│       ├── App.css         # Component styles
│       ├── index.css       # Theme variables and base styles
│       └── main.jsx        # React entry point
├── tests/
│   ├── __init__.py
│   ├── test_ingest.py      # Unit tests for ingestion pipeline
│   ├── test_rag.py         # Unit tests for retrieval and answer generation
│   └── test_utils.py       # Unit tests for text chunking
├── requirements.txt
└── .env                    # Environment variables (not committed)