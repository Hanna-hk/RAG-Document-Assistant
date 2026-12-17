# RAG Document Assistant
 
Upload PDF files and ask questions about them in plain language. The app finds the most relevant parts of your documents, gives them to a language model, and returns an answer with **sources** (file name and page number).
 
This technique is called **Retrieval-Augmented Generation (RAG)**. The model answers only from your documents, so answers are easier to check and trust.
 
<!-- Add a screenshot or GIF here: docs/demo.gif -->
 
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
- [Deployment tips](#deployment-tips)
- [Limitations and next steps](#limitations-and-next-steps)
- [License](#license)
 
## Features
 
- **Many PDFs.** Upload several files. Every piece of text keeps its file name and page number.
- **One document or all documents.** Pick one file to search, or search everything.
- **Works in many languages.** The embedding model (`multilingual-e5-small`) understands questions and documents in different languages.
- **Answers with sources.** Each answer cites `(file name, p. N)`. The UI also shows the sources with similarity scores.
- **No guessing.** If no passage is similar enough, the app says there is no information. It does not call the language model in that case.
- **Safe re-upload.** Uploading a file with the same name replaces the old version. If saving fails, partial data is removed.
- **Two interfaces.** A React web app (main) and a small Streamlit app for quick tests.
- **Swappable parts.** The embedder, the vector database and the LLM are separate classes. You can replace any of them without changing the rest of the code.
 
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
| Alternative UI | Streamlit |
| PDF reading | `pypdf` |
| Embeddings | `sentence-transformers` with `intfloat/multilingual-e5-small` (384 dimensions) |
| Vector database | Supabase with `pgvector` |
| LLM | Groq (default), or any OpenAI-compatible API such as a local Ollama server |
| Tests | `pytest`, `pytest-mock` |
 
## Project structure
 
```text
.
├── main.py               # FastAPI backend: GET /documents, POST /documents, POST /ask
├── app.py                # Streamlit interface (alternative)
├── ingest.py             # Read PDF, chunk, embed, store
├── rag.py                # Search + build prompt + generate the answer
├── embedders.py          # Embedding model wrapper (E5 prefixes, normalized vectors)
├── stores.py             # Supabase vector store: search, retries, replace document
├── llm.py                # LLM clients (Groq, OpenAI-compatible) and provider selection
├── utils.py              # Text chunker (overlapping word windows)
├── frontend/             # React + Vite web app
│   └── src/App.jsx       # Upload, document filter, chat, sources
├── eval/                 # Evaluation data and scripts
├── tests/                # Automated tests
├── requirements.txt
└── .env                  # Your secrets (never commit this file)
```
 
The classes `SentenceTransformerEmbedder`, `SupabaseVectorStore` and the LLM client are passed into `DocumentIngestor` and `RagService` through their constructors (dependency injection). This makes the code easy to test with fake objects and easy to change.
 
## Quick start
 
### Requirements
 
- Python 3.10 to 3.12 recommended (very new Python versions may not be supported by all dependencies yet)
- Node.js 18 or newer
- A [Supabase](https://supabase.com) project
- An LLM: a [Groq](https://console.groq.com) API key, or a local model (see [Choose an LLM provider](#choose-an-llm-provider))
 
### 1. Get the code
 
```bash
git clone https://github.com/Hanna-hk/RAG-Document-Assistant.git
cd RAG-Document-Assistant
```
 
### 2. Set up the database
 
Open the Supabase SQL editor and run this once. It creates the `documents` table and the `match_documents` search function. The vector size `384` must match the embedding model.
 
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
 
Optional, when you have many documents: add a vector index to make search faster.
 
```sql
create index if not exists documents_embedding_idx
  on documents using hnsw (embedding vector_cosine_ops);
```
 
### 3. Create the `.env` file
 
Create a file named `.env` in the project root:
 
```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-supabase-key
GROQ_API_KEY=your-groq-api-key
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
2. Choose one document, or leave the filter on all documents.
3. Ask a question. Read the answer and open the sources to check the pages.
 
### Streamlit alternative
 
```bash
streamlit run app.py
```
 
## Configuration
 
Set these in `.env`. Only the first three are required with the default provider.
 
| Variable | Default | Description |
|---|---|---|
| `SUPABASE_URL` | none | Your Supabase project URL. |
| `SUPABASE_KEY` | none | Your Supabase key. Use it only on the backend. |
| `GROQ_API_KEY` | none | Groq key (needed when `LLM_PROVIDER=groq`). |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model name. |
| `LLM_PROVIDER` | `groq` | `groq`, or `openai_compatible` (also `ollama`). |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | API address for the OpenAI-compatible provider. |
| `LLM_API_KEY` | `ollama` | API key for that provider (local Ollama accepts any text). |
| `LLM_MODEL` | `qwen2.5:7b` | Model name for that provider. |
| `TOP_K` | `5` | How many chunks to retrieve. |
| `SIMILARITY_THRESHOLD` | `0.3` | Minimum similarity for a chunk to be used. See the note below. |
| `MAX_UPLOAD_MB` | `20` | Largest PDF accepted. |
| `CORS_ORIGINS` | `http://localhost:5173` | Allowed frontend addresses, separated by commas. |
 
Frontend: set `VITE_API_URL` (default `http://localhost:8000`) if the API runs elsewhere.
 
Chunk size (150 words) and overlap (30 words) are set in `main.py` and `app.py`.
 
**About the threshold.** Scores from E5 models are often high, even for loosely related text. A value that is too low lets weak matches through. A value that is too high refuses good questions. Choose it from data with the sweep in [Evaluation](#evaluation) instead of guessing.
 
## Choose an LLM provider
 
The app talks to the LLM through one method, `complete(system_prompt, user_message)`. You choose the provider with environment variables.
 
**Groq (default)**
 
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key
```
 
**Local model with Ollama (no external API)**
 
1. Install [Ollama](https://ollama.com) and download a model: `ollama pull qwen2.5:7b` (use `qwen2.5:3b` on a weak computer).
2. Add to `.env`:
 
```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
```
 
**Another OpenAI-compatible service**
 
```env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://your-provider.example/v1
LLM_API_KEY=your-key
LLM_MODEL=model-name
```
 
Restart the backend after changing `.env`. Small local models are usually slower and less accurate than large hosted ones.
 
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
 
Response:
 
```json
{ "filename": "report.pdf", "chunks": 42 }
```
 
**Ask a question**
 
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?", "source": null}'
```
 
Use `"source": "report.pdf"` to search one document only. Response:
 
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
| `422` | The request body is invalid. |
| `500` | A server or provider error (database or LLM). See the backend log. |
 
## Testing
 
```bash
pytest
```
 
The tests run offline. They use fake services, so no database, model download or API key is needed. They cover:
 
- the text chunker,
- PDF ingestion and the stored rows,
- the RAG service (no matches, prompt content, settings passed to the store),
- the API endpoints (upload rules, answers and sources, errors),
- the LLM provider selection and the retrieval evaluation functions.
 
## Evaluation
 
The folder `eval/` contains a labeled question set (`dataset.json`, 14 questions: 10 with an answer and 4 without) and a sample PDF (`library_guide_expanded.pdf`).
 
**Retrieval only** (no LLM and no database; needs only the embedding model):
 
```bash
python -m eval.run_retrieval_eval --chunk-sizes 100,150,250
```
 
It reports Hit@1, Hit@3, Hit@k and MRR, and tests thresholds from 0.30 to 0.95. For each threshold it shows how many answerable questions are kept and how many unanswerable questions are rejected, and it prints the best threshold by F1. Results are saved to `eval/retrieval_results.json`.
 
**Full pipeline** (needs Supabase with the sample PDF uploaded, and an LLM):
 
```bash
python -m eval.run_eval_metrics
```
 
It measures retrieval hits, fact recall, semantic similarity, citation page accuracy and the refusal rate on unanswerable questions. Results are saved to `eval/results.json` together with the threshold and top-k used.
 
<!-- Add your measured results here, for example a table with Hit@5, MRR and the chosen threshold. -->
 
The question set is small and uses one synthetic document. Treat the numbers as a smoke test, not as a benchmark.
 
## Troubleshooting
 
| Problem | Likely cause and fix |
|---|---|
| `Not Found` at `http://localhost:8000/` | Normal. The API has no home page. Open `/docs`. |
| Browser cannot reach the backend right after start | The embedding model is still loading. Wait for `Application startup complete`. |
| Model download fails | Check your internet connection and access to huggingface.co. You can download the model on another computer, save it with `SentenceTransformer("intfloat/multilingual-e5-small").save("e5-small-local")`, copy the folder, and pass its path to `SentenceTransformerEmbedder`. |
| `Error code: 403 ... Access denied` when answering | The LLM provider rejected the request from your network. Switch to another provider or a local model (see [Choose an LLM provider](#choose-an-llm-provider)). |
| `KeyError: 'SUPABASE_URL'` or similar at start | A value is missing in `.env`, or `.env` is not in the project root. |
| The browser shows a CORS error | Add the frontend address to `CORS_ORIGINS`, for example `http://localhost:5174` if Vite uses another port. |
| Answers are often "no information" | The threshold may be too high, or the document has no text layer. Run the threshold sweep and lower `SIMILARITY_THRESHOLD`. |
| Upload returns `400` about no text | The PDF is probably a scan. OCR is not supported yet. |
| `pip install` fails on `torch` | Use Python 3.10 to 3.12 in a fresh virtual environment. |
 
## Deployment tips
 
This project is a prototype. Before real use:
 
- Run the API in a container or on a platform such as Cloud Run, Fly.io, Render or a VM. Keep enough memory for the embedding model, and download the model when you build the image so starts are fast.
- Host the built frontend (`npm run build`) on a static host. Set `VITE_API_URL` at build time and set `CORS_ORIGINS` to the exact frontend address.
- Store secrets in the platform's secret manager. Do not commit `.env`.
- Add authentication and per-user access to documents. The current app lets every user search every document.
- Run `pytest` and the retrieval evaluation in CI before each deploy.
- Monitor errors, latency, token usage and how often the app answers "no information".
 
## Limitations and next steps
 
- **Chunking** splits by words and ignores sentences and headings. A recursive or structure-aware splitter would keep ideas together.
- **Search** uses vectors only. Hybrid search (keywords and vectors) and a re-ranker would help with exact terms such as codes and names.
- **Evaluation** is small. Next steps: a larger and more varied question set, answer faithfulness checks, and a quality gate in CI.
- **No conversation memory.** Each question is answered on its own.
- **Scanned PDFs, tables and images** are not supported. OCR and layout-aware parsing are possible additions.
- **Re-upload is not one database transaction.** A SQL function called through RPC would make it atomic.
- **The documents list** reads one value per stored chunk and may be cut by the default Supabase row limit on large tables.
- **No authentication.** Do not use this version with sensitive data.
 
## Author
Hanna Krechyk