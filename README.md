# RAG Document Assistant

Upload PDF files and ask questions about them in plain language. The app finds the most relevant parts of your documents, gives them to a language model, and returns an answer with **sources** (file name and page number).

This technique is called **Retrieval-Augmented Generation (RAG)**. The model answers only from your documents, so every answer is easy to check.

https://github.com/user-attachments/assets/0f3118b9-dc03-4a6d-88f6-95ca5b3947da

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Choose an LLM provider](#choose-an-llm-provider)
- [API](#api)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Troubleshooting](#troubleshooting)
- [Limitations and next steps](#limitations-and-next-steps)
- [Author](#author)

## Features

- **Many PDFs.** Upload several files. Every piece of text keeps its file name and page number.
- **One document or all documents.** Search a single file, or search everything.
- **Many languages.** The embedding model (`multilingual-e5-small`) understands questions and documents in different languages.
- **Answers with sources.** Each answer cites `(file name, p. N)`. The UI also shows the sources with similarity scores.
- **No guessing.** If no passage is similar enough, the app says there is no information. In that case it does not call the language model at all.
- **Safe re-upload.** Uploading a file with the same name replaces the old version in one database transaction. If the upload fails, the old version stays.
- **Swappable parts.** The embedder, the vector database and the LLM are separate classes. You can replace any of them without changing the rest of the code.
- **Any LLM.** Works with a local model (Ollama) or any OpenAI-compatible API (Groq, OpenRouter, OpenAI, and others).

## How it works

There are two flows: adding a document, and asking a question.

```text
ADD A DOCUMENT
PDF ──► read text page by page ──► split into chunks (150 words, 30 overlap)
    ──► embed each chunk ("passage: ...") ──► store in Supabase (pgvector)

ASK A QUESTION
question ──► embed ("query: ...") ──► find the top 5 similar chunks
         ──► build a prompt: context + question
         ──► LLM answers using only the context and cites (file, p. N)
         ──► answer + sources (file, page, similarity)
```

If the search finds nothing above the similarity threshold, the app returns "There is no information in documents" and skips the LLM.

## Tech stack

| Part | Technology |
|---|---|
| Frontend | React 19, Vite, `react-markdown` |
| Backend API | FastAPI, Uvicorn, Pydantic |
| PDF reading | `pypdf` |
| Embeddings | `sentence-transformers` with `intfloat/multilingual-e5-small` (384 dimensions) |
| Vector database | Supabase with `pgvector` |
| LLM | OpenAI-compatible client (local Ollama by default) |
| Tests | `pytest`, `pytest-mock` |

## Project structure

```text
.
├── main.py               # FastAPI backend: GET /documents, POST /documents, POST /ask
├── ingest.py             # Read PDF, chunk, embed, store
├── rag.py                # Search, build prompt, generate the answer
├── embedders.py          # Embedding model wrapper (E5 prefixes, normalized vectors)
├── stores.py             # Supabase vector store: search, retries, replace document
├── llm.py                # OpenAI-compatible LLM client and factory
├── utils.py              # Text chunker (overlapping word windows)
├── frontend/             # React + Vite web app
│   └── src/App.jsx       # Upload, document filter, chat, sources
├── sql/schema.sql        # Database table and pgvector SQL functions
├── eval/                 # Question set, sample PDF, evaluation script, last results
├── tests/                # Automated unit tests
├── requirements.txt      # Python dependencies
└── .env.example          # Example environment variables
```

The embedder, the store and the LLM client are passed into `DocumentIngestor` and `RagService` through their constructors (dependency injection). This makes the code easy to test with fake objects and easy to change.

## Quick start

### Requirements

- Python 3.10 to 3.12 (newer versions may not work with all dependencies yet)
- Node.js 18 or newer
- A [Supabase](https://supabase.com) project
- An LLM: a local [Ollama](https://ollama.com) server (default, no API key) or any hosted OpenAI-compatible provider such as [Groq](https://console.groq.com) (see [Choose an LLM provider](#choose-an-llm-provider))

### 1. Get the code

```bash
git clone https://github.com/Hanna-hk/RAG-Document-Assistant.git
cd RAG-Document-Assistant
```

### 2. Set up the database

Open the Supabase SQL Editor and run `sql/schema.sql` once. It enables `pgvector`, creates the `documents` table, and adds three SQL functions:

- `match_documents` finds the most similar chunks above a similarity threshold (optional filter by file name).
- `replace_document` replaces all chunks of one file in a single transaction. It uses an advisory lock, so two uploads of the same file cannot conflict.
- `list_sources` returns the sorted list of indexed file names.

### 3. Create the `.env` file

Copy `.env.example` to `.env` in the project root and fill in your values:

```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-supabase-key

# Optional. Leave these out to use local Ollama.
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your-api-key
LLM_MODEL=openai/gpt-oss-120b
```

All other settings are optional. See [Configuration](#configuration).

### 4. Start the backend

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The first start downloads the embedding model and can take a few minutes. The server is ready when you see `Application startup complete`. Open `http://localhost:8000/docs` to try the API in your browser.

### 5. Start the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 6. Use the app

1. Upload a PDF.
2. Choose one document, or leave the filter on "all documents".
3. Ask a question. Read the answer and open the sources to check the pages.

## Configuration

Set these in `.env`. Only the first two are required.

| Variable | Default                     | Description |
|---|-----------------------------|---|
| `SUPABASE_URL` | none                        | Your Supabase project URL. |
| `SUPABASE_KEY` | none                        | Your Supabase key. Keep it on the backend only. |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Base URL of an OpenAI-compatible API. |
| `LLM_API_KEY` | `ollama`                    | API key (local Ollama accepts any non-empty value). |
| `LLM_MODEL` | `qwen2.5:7b`                | Model name on the chosen endpoint. |
| `TOP_K` | `5`                         | How many chunks to retrieve. |
| `SIMILARITY_THRESHOLD` | `0.7`                       | Minimum similarity for a chunk to be used. |
| `MAX_UPLOAD_MB` | `20`                        | Largest PDF accepted. |
| `CORS_ORIGINS` | `http://localhost:5173`     | Allowed frontend addresses, separated by commas. |

Frontend: set `VITE_API_URL` (default `http://localhost:8000`) if the API runs somewhere else.

Chunk size (150 words) and overlap (30 words) are set in `main.py`.

**About the threshold.** Scores from E5 models are often high, even for loosely related text. A value that is too low lets weak matches through. A value that is too high rejects good questions. Tune it on your own questions with the script in [Evaluation](#evaluation).

## Choose an LLM provider

The app talks to the LLM through one class, `OpenAICompatibleLLMClient`. By default it connects to local Ollama. For any hosted provider, set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` in `.env`, then restart the backend.

**Local model with Ollama (default, no API key)**

1. Install [Ollama](https://ollama.com) and download a model: `ollama pull qwen2.5:7b` (use `qwen2.5:3b` on a weak computer).
2. Leave `LLM_*` out of `.env`, or set them explicitly:

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:7b
```

**Hosted API (example: Groq)**

```env
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your-groq-api-key
LLM_MODEL=openai/gpt-oss-120b
```

Small local models are usually slower and less accurate than large hosted ones.

## API

Interactive documentation: `http://localhost:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/documents` | List stored file names. |
| `POST` | `/documents` | Upload a PDF (`multipart/form-data`, field `file`). |
| `POST` | `/ask` | Ask a question. |

**Upload a PDF**

```bash
curl -X POST http://localhost:8000/documents -F "file=@report.pdf;type=application/pdf"
```

```json
{ "filename": "report.pdf", "chunks": 42 }
```

**Ask a question**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?", "source": null}'
```

Use `"source": "report.pdf"` to search one document only.

```json
{
  "answer": "The study concludes that ... (report.pdf, p. 7)",
  "sources": [
    { "source": "report.pdf", "page": 7, "similarity": 0.84 }
  ]
}
```

**Status codes**

| Code | Meaning |
|---|---|
| `400` | The file is not a `.pdf`, is empty, has no readable text (for example a scan), or the question is empty. |
| `413` | The file is larger than `MAX_UPLOAD_MB`. |
| `415` | The content type is not a PDF. |
| `422` | The request body is not valid. |
| `500` | A server or provider error (database or LLM). See the backend log. |

## Testing

```bash
pytest
```

The tests run offline with fake services, so you do not need a database, a model download or an API key. They cover:

- the text chunker (`tests/test_utils.py`),
- PDF ingestion and the stored rows (`tests/test_ingest.py`),
- the RAG service: no matches, prompt content, and the settings passed to the store (`tests/test_rag.py`).

## Evaluation

The folder `eval/` has everything needed to measure answer quality:

- `dataset.json`: 14 labeled questions (10 with an answer in the document, 4 without),
- `library_guide.pdf`: a sample document,
- `run_eval_metrics.py`: the evaluation script,
- `results.json`: the latest saved results.

Upload `library_guide.pdf` to the app, then run this from the project root (it needs Supabase and an LLM):

```bash
python -m eval.run_eval_metrics
```

The script measures three things:

| Metric | What it checks |
|---|---|
| `retrieval_hit_at_5` | Is the page with the answer among the top 5 retrieved chunks? |
| `avg_fact_recall` | Does the answer contain the expected facts? |
| `negative_refusal_rate` | Does the app refuse to answer when the document has no answer? |

**Latest results** (`qwen2.5:7b` via local Ollama, `top_k=5`, `threshold=0.7`):

| Metric | Result |
|---|---:|
| `retrieval_hit_at_5` | 1.0 |
| `avg_fact_recall` | 1.0 |
| `negative_refusal_rate` | 1.0 |

**How to read these numbers.** The question set is small and uses one synthetic document, and the prompt and refusal check were tuned on the same questions. Treat the results as a smoke test that shows the pipeline works from start to end, not as a benchmark.

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `Not Found` at `http://localhost:8000/` | This is normal. The API has no home page. Open `/docs`. |
| The browser cannot reach the backend right after start | The embedding model is still loading. Wait for `Application startup complete`. |
| The model download fails | Check your internet connection and access to huggingface.co. You can also save the model on another computer with `SentenceTransformer("intfloat/multilingual-e5-small").save("e5-small-local")`, copy the folder, and pass its path to `SentenceTransformerEmbedder`. |
| `Error code: 403 ... Access denied` when answering | The hosted provider rejected the request from your network. Switch `LLM_BASE_URL` to local Ollama or another provider. |
| `KeyError: 'SUPABASE_URL'` at start | A value is missing in `.env`, or `.env` is not in the project root. |
| CORS error in the browser | Add the frontend address to `CORS_ORIGINS`, for example `http://localhost:5174` if Vite uses another port. |
| Answers are often "no information" | The threshold may be too high, or the PDF has no text layer. Lower `SIMILARITY_THRESHOLD` and test again. |
| Upload returns `400` about no text | The PDF is probably a scan. OCR is not supported yet. |
| `pip install` fails on `torch` | Use Python 3.10 to 3.12 in a fresh virtual environment. |

## Limitations and next steps

This is a prototype. Known limits and ideas for improvement:

- **Chunking** splits by words and ignores sentences, headings and page borders. A structure-aware splitter would keep ideas together.
- **Search** uses vectors only. Hybrid search (keywords and vectors) and a re-ranker would help with exact terms such as codes and names. An HNSW index would speed up search on large collections.
- **Evaluation** is small. Next steps: more questions, several different documents, answer faithfulness checks, and running the tests in CI.
- **No conversation memory.** Each question is answered on its own.
- **Scans, tables and images** are not supported. OCR and layout-aware parsing could be added.
- **No authentication.** Every user can search every document, so do not use this version with sensitive data.
- **Prompt injection.** Text inside a PDF is passed to the model as context and is not filtered.

## Author

Hanna Krechyk
