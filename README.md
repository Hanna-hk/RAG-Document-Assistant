# RAG Document Assistant

Upload PDF documents and ask questions about them in natural language. The app uses **Retrieval-Augmented Generation (RAG)**: it finds the most relevant passages with vector search, passes them to an LLM as context, and returns an answer with inline source citations (file name and page).

The same RAG pipeline powers two interfaces:

- **React + FastAPI web app** (main): multi-document upload, per-document or all-documents search, Markdown answers, expandable sources with similarity scores.
- **Streamlit app**: a minimal single-file UI for quick local experiments.

<!-- Add a screenshot or GIF here: docs/demo.gif -->

## How it works

```text
PDF ──► pypdf (page by page) ──► word chunks (150 words, 30 overlap)
                                      │
                      multilingual-e5-small ("passage: ...")
                                      │
                                      ▼
                         Supabase / pgvector  (documents table)
                                      ▲
question ──► embedding ("query: ...") ┘  similarity search (top 5, threshold 0.3,
                                         optional filter by source file)
                                      │
                                      ▼
                  Groq LLM (default: openai/gpt-oss-120b)
        strict prompt: answer only from the context, cite (file, p. N)
                                      │
                                      ▼
                       answer + sources (file, page, similarity)
```

If the search returns no chunks above the threshold, the LLM is not called and the app answers that there is no information in the documents.

## Features

- **Multi-PDF ingestion.** Text is extracted page by page and split into overlapping word chunks; each chunk keeps its source file and page number as metadata.
- **Per-document or cross-document search.** The UI lists all stored documents (loaded from Supabase on startup); select one to restrict the search, or search across all of them.
- **Multilingual semantic search.** Embeddings come from `intfloat/multilingual-e5-small` (384 dimensions) with the `query:` / `passage:` prefixes the model expects, normalised so cosine similarity can be used directly.
- **Grounded answers.** The prompt tells the model to answer strictly from the retrieved context, cite every fact as `(file name, p. N)`, and say so when the answer is not in the context.
- **Source transparency.** Each answer shows its sources: document, page and similarity score.
- **Re-upload handling.** Uploading a PDF with an existing file name replaces its old chunks. The replacement is not a single database transaction: old chunks are deleted, new ones are inserted in batches with retries, and if inserting fails the partial data is cleaned up so a document is never left half-indexed.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, `react-markdown` |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Alternative UI | Streamlit |
| PDF parsing | `pypdf` |
| Embeddings | `sentence-transformers` (`intfloat/multilingual-e5-small`) |
| Vector store | Supabase (`pgvector`) |
| LLM | Groq API (`openai/gpt-oss-120b` by default) |
| Testing | `pytest`, `pytest-mock` |

## Project structure

```text
.
├── main.py            # FastAPI backend: POST /documents, POST /ask, GET /documents
├── app.py             # Streamlit UI (alternative interface)
├── ingest.py          # PDF parsing, chunking, embedding, storage
├── rag.py             # Retrieval + grounded answer generation (system prompt)
├── embedders.py       # SentenceTransformer wrapper (E5 prefixes, normalisation)
├── stores.py          # Supabase pgvector store: RPC search, retries, replace_document
├── llm.py             # Groq chat-completions client
├── utils.py           # Overlapping word-based text chunker
├── frontend/          # React + Vite single-page app
│   └── src/
│       ├── App.jsx    # Upload, document filter, chat and sources
│       ├── App.css
│       ├── index.css  # Theme variables
│       └── main.jsx
├── tests/             # pytest unit tests (ingest, rag, utils)
├── requirements.txt
└── .env               # Local secrets (not committed)
```

The core services (`SentenceTransformerEmbedder`, `SupabaseVectorStore`, `GroqLLMClient`) are passed into `DocumentIngestor` and `RagService` through their constructors. This keeps the pipeline testable with fake objects and lets you swap the embedder, vector store or LLM provider without touching the business logic.

## Getting started

### Prerequisites

- Python 3.10+ and Node.js 18+
- A [Supabase](https://supabase.com) project with the `pgvector` extension enabled
- A [Groq](https://console.groq.com) API key

### 1. Database setup

Run this in the Supabase SQL editor. It creates the `documents` table and the `match_documents` function the app calls through RPC (the vector size 384 matches `multilingual-e5-small`).

```sql
create extension if not exists vector;

create table if not exists documents (
  id bigserial primary key,
  content text not null,
  metadata jsonb not null default '{}'::jsonb,
  embedding vector(384) not null
);

create or replace function match_documents(
  query_embedding vector(384),
  match_threshold float,
  match_count int,
  filter_source text default null
)
returns table (id bigint, content text, metadata jsonb, similarity float)
language sql stable
as $$
  select d.id, d.content, d.metadata,
         1 - (d.embedding <=> query_embedding) as similarity
  from documents d
  where (filter_source is null or d.metadata->>'source' = filter_source)
    and 1 - (d.embedding <=> query_embedding) > match_threshold
  order by d.embedding <=> query_embedding
  limit match_count;
$$;
```

### 2. Environment variables

Create a `.env` file in the project root:

```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-supabase-key
GROQ_API_KEY=your-groq-api-key
# Optional, defaults to openai/gpt-oss-120b
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit `.env`. Keep API keys on the backend only.

### 3. Run the backend

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The first start downloads the embedding model, so it can take a moment. Interactive API docs are available at `http://localhost:8000/docs`.

### 4. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend expects the API at `http://localhost:8000` (set in `App.jsx`), and the backend allows CORS requests from `http://localhost:5173`.

### Streamlit alternative

```bash
streamlit run app.py
```

### Tests

```bash
pytest
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents` | Upload a PDF (`multipart/form-data`, field `file`). Returns `{"filename", "chunks"}`. Returns `400` if the PDF has no extractable text (for example a scan). |
| `POST` | `/ask` | Body: `{"question": "...", "source": "file.pdf" \| null}`. Returns `{"answer", "sources"}`. `source` limits the search to one document. |
| `GET` | `/documents` | Lists the file names stored in the database. |

Example:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?", "source": null}'
```

## Known limitations and next steps

- **Chunking** splits by words and ignores sentence and paragraph boundaries. A recursive splitter would keep ideas together.
- **Parameters are untuned.** Chunk size (150 words, 30 overlap) and the similarity threshold (0.3) were chosen empirically. E5 similarity scores sit in a narrow high range, so the threshold should be calibrated on questions with and without answers in the documents.
- **No evaluation set yet.** Recall@K and answer faithfulness are not measured; a small golden dataset is the next step.
- **Retrieval is vector-only.** Exact terms such as IDs or codes would benefit from hybrid search (BM25 + vectors) and a re-ranker.
- **Generation settings.** `temperature` is not set explicitly; a low value (0.0 to 0.2) would make answers more deterministic.
- **No conversation memory.** Every question is answered independently, without chat history.
- **Scanned PDFs** are rejected; OCR is not implemented.
- **Re-upload is not transactional.** A SQL function called via RPC would replace a document in a single transaction.
- **No authentication or file validation.** Upload type and size are not checked, and there is no access control, so this is a demo and not ready for sensitive data. A private LLM deployment and document-level permissions would be needed for corporate use.
- **Frontend.** The API URL is hard-coded, errors from `/ask` are not handled by status code, and messages use the list index as React key.

## License

Add a license of your choice (for example MIT).
